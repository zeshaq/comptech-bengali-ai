#!/usr/bin/env python3
"""One-worker CPU preparation with optional single-batch lookahead for the frozen greedy-p1 decoder."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import get_ident
from time import perf_counter

import bench_ocr as bench
import bench_ocr_greedy as greedy
from bench_ocr_greedy import digest, require

P1 = "941619460df9ab472798b0f02fc1f25ade5ff8c5593d6e549cc7eb1bb1602b4c"
STAGES = ("seconds", "prepare", "ready_wait", "hash", "submit", "h2d", "generate", "d2h", "next_wait",
          "decode", "overlap", "generation_overlap")


def prepare(processor, paths):
    """Run only the archived CPU preparation. Do not call CUDA in this thread."""
    from PIL import Image

    batch = []
    for path in paths:
        with Image.open(path) as source:
            batch.append(bench.conversation(source.convert("RGB")))
    tensors = processor.apply_chat_template(
        batch, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt", processor_kwargs={"padding": True},
    )
    require({"input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw", "pixel_values"} <= tensors.keys()
            and tensors.image_grid_thw.shape[0] == tensors.input_ids.shape[0] == len(paths)
            and all(t.device.type == "cpu" for t in tensors.values()), "Expected one CPU image per sample")
    return tensors, tensors.attention_mask.sum(dim=1).tolist()


def fingerprint(tensors):
    """Hash original prepared tensors before transfer. No next job or GPU operation is in flight."""
    import torch
    proof, size = sha256(), 0
    for key, t in sorted(tensors.items()):
        require(t.device.type == "cpu" and not t.requires_grad, "Expected CPU inference tensors")
        raw = memoryview(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
        descriptor = [key, str(t.dtype), list(t.shape), list(t.stride()), raw.nbytes]
        proof.update(json.dumps(descriptor, separators=(",", ":")).encode() + b"\n")
        proof.update(raw)
        size += raw.nbytes
    return proof.hexdigest(), size


def infer(torch, model, decoder, cpu):
    """The caller alone owns the model, all transfers, CUDA replay and token collection."""
    width = cpu.input_ids.shape[1]
    c, r = decoder.stats["captures"], decoder.stats["replays"]
    decoder.last = None
    x = cpu.to(model.device).to(torch.bfloat16)
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        generated = model.generate(**x, **bench.DECODE)
    torch.cuda.synchronize()
    end = perf_counter()
    ids = generated[:, width:].tolist()
    require(decoder.last and decoder.last[0] == len(ids[0]), "Missing or bypassed p1 decoder")
    trace = (model._cache.get_max_length(), decoder.last, decoder.stats["captures"]-c, decoder.stats["replays"]-r)
    return start, end, ids, trace


def overlap(job, left, right):
    if job is None:
        return 0.
    return max(0., min(job[1], right) - max(job[0], left))


def execute(groups, pool, processor, device, ahead):
    """Exactly one input job per batch. Consume the next future before reusing the tokenizer."""
    owner = get_ident()

    def task(group):
        require(get_ident() != owner, "Expected a separate CPU preparation worker")
        start = perf_counter()
        x, lengths = prepare(processor, group)
        return start, perf_counter(), x, lengths

    next_job = None
    traces, timings, stages, rows = [], [], [], []
    start_utc = datetime.now(timezone.utc).isoformat()
    origin = previous = perf_counter()
    for i, group in enumerate(groups):
        if next_job is None:
            next_job = pool.submit(task, group).result()
        p0, p1, x, lengths = next_job
        next_job = None
        width = x.input_ids.shape[1]
        require(width == max(lengths), "Unexpected input padding")
        audit = perf_counter()
        sha, byte_count = fingerprint(x)
        audited = perf_counter()
        future = pool.submit(task, groups[i+1]) if ahead and i+1 < len(groups) else None
        transfer = perf_counter()
        g0, g1, ids, trace = device(x)
        collected = perf_counter()
        del x
        if future is not None:
            next_job = future.result()
            del future
        ready = perf_counter()
        output = [dict(bench.decode(processor, seq), prompt_tokens=n)
                  for seq, n in zip(ids, lengths, strict=True)]
        end = perf_counter()
        elapsed = end-previous
        stages.append(dict(seconds=elapsed, prepare=p1-p0, prep_start=p0-origin, prep_end=p1-origin,
                           prep_sha256=sha, prep_bytes=byte_count, ready_wait=audit-previous, hash=audited-audit,
                           submit=transfer-audited, h2d=g0-transfer, generate=g1-g0, d2h=collected-g1,
                           next_wait=ready-collected, decode=end-ready,
                           overlap=overlap(next_job, transfer, collected), generation_overlap=overlap(next_job, g0, g1)))
        timings.append(dict(n=len(group), tokens=sum(t["tokens"] for t in output),
                            padded_input_width=width, seconds=elapsed, generate_seconds=g1-g0))
        traces.append((ids, trace))
        rows.extend(output)
        previous = end
    end_utc = datetime.now(timezone.utc).isoformat()
    span = previous-origin
    counters = [greedy.batch_report(ids, t, *trace, 1) for (ids, trace), t in zip(traces, timings, strict=True)]
    require(len(rows) == sum(map(len, groups)) and next_job is None, "Unconsumed preparation job")
    return rows, timings, counters, stages, dict(start_utc=start_utc, end_utc=end_utc, span_seconds=span)


def aggregate(stages, span):
    totals = {}
    for key in STAGES:
        values = [s[key] for s in stages]
        totals[key] = dict(total=math.fsum(values), p50=median(values),
                           p95=sorted(values)[math.ceil(.95*len(values))-1])
    require(math.isclose(totals["seconds"]["total"], span), "Pipeline timer drift")
    return dict(stages=totals, hash_adjusted_seconds=span-totals["hash"]["total"],
                fill_seconds=stages[0]["ready_wait"], drain_seconds=stages[-1]["seconds"]-stages[-1]["ready_wait"])


def run(args):
    import torch
    import transformers as tr

    require(digest(greedy.__file__) == P1, "Changed p1 implementation")
    caches, stops = greedy.preflight(torch, tr)
    snapshot = bench.MODELS[args.model]
    source = bench.verify_snapshot(args.lab, snapshot)
    records = bench.load_records(args.input, args.limit)
    paths = [args.input / r["img"] for r in records]
    groups = [paths[i:i+args.batch_size] for i in range(0, len(paths), args.batch_size)]
    torch.manual_seed(bench.SEED)
    start = perf_counter()
    processor, model = bench.load_model(source, torch, tr)
    require(type(model) is tr.PaddleOCRVLForConditionalGeneration and model.dtype == torch.bfloat16
            and model.config.text_config._attn_implementation == "sdpa"
            and model.config.vision_config._attn_implementation == "sdpa", "Expected frozen PaddleOCR")
    config = model.generation_config
    config.use_cache, config.cache_implementation, config.max_cache_len = True, "static", greedy.FLOOR
    stats = dict(strategy="greedy", cache_floor=greedy.FLOOR, captures=0, replays=0, script_sha256=P1)
    decoder = greedy.Greedy(torch, caches, stops, 1, stats)
    model.generate = partial(model.generate, custom_generate=decoder)
    model.eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter()-start
    timestamp = datetime.now(timezone.utc).isoformat()
    ahead = args.strategy == "lookahead"
    with ThreadPoolExecutor(max_workers=1) as pool:
        single = partial(execute, pool=pool, processor=processor,
                         device=partial(infer, torch, model, decoder), ahead=ahead)
        warm_rows, warm, warm_trace, warm_stage, _ = single(groups[:1])
        torch.cuda.reset_peak_memory_stats()
        rows, timings, trace, stages, clock = single(groups)
    require(warm_rows == rows[:len(warm_rows)] and warm_trace[0]["ids_sha256"] == trace[0]["ids_sha256"]
            and warm_stage[0]["prep_sha256"] == stages[0]["prep_sha256"], "Warmup failed to repeat")
    total = {k: sum(r[k] for r in trace) for k in trace[0] if k not in
             ("ids_sha256", "padded_input_width", "cache_capacity")}
    require(all(stats[k] == total[k]+warm_trace[0][k] for k in ("captures", "replays")), "Wrong graph counts")
    greedy_report = dict(clock, strategy="greedy", poll=1, sources=greedy.PINS, runner_sha256=P1,
                         warmup=warm_trace[0], batches=trace, measured=total)
    pipeline = dict(aggregate(stages, clock["span_seconds"]), strategy=args.strategy, workers=1,
                    runner_sha256=digest(__file__), warmup=warm_stage[0], batches=stages)
    summary = dict(bench.summarize(timings), timestamp=timestamp, load_seconds=load_seconds, warmup=warm[0],
                   repo=snapshot.repo, revision=snapshot.revision, seed=bench.SEED, batch_size=args.batch_size,
                   script_sha256=digest(bench.__file__),
                   input_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                   torch=torch.__version__, cuda=torch.version.cuda, transformers=tr.__version__,
                   gpu=torch.cuda.get_device_name(), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                   dtype=str(model.dtype), prompt=bench.PROMPT, decode=bench.DECODE, mrope_section=[16, 24, 24],
                   text_attention="sdpa", vision_attention="sdpa", empty=sum(not x["hyp"] for x in rows),
                   truncated=sum(x["truncated"] for x in rows),
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   decode_experiment=stats, greedy_experiment=greedy_report, lookahead_experiment=pipeline)

    # Finish the measured pipeline before any writer or second-pass trace work.
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp) / "run"
        work.mkdir(mode=0o700)
        with (work / "predictions.jsonl").open("x", encoding="utf-8") as f:
            for ref, row in zip(records, rows, strict=True):
                result = dict(ref, engine=snapshot.repo, revision=snapshot.revision, **row)
                print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=f)
        with (work / "batches.jsonl").open("x") as f:
            for timing in timings:
                print(json.dumps(timing, allow_nan=False), file=f)
        (work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
        require(not args.out.exists() and not args.out.is_symlink(), "Unexpected output")
        work.rename(args.out)
    print(json.dumps(summary, allow_nan=False))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("lab", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", choices=bench.MODELS, required=True)
    parser.add_argument("--strategy", choices=("serial", "lookahead"), required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not args.out.exists() and not args.out.is_symlink(), "Expected fresh output")
    run(args)


if __name__ == "__main__":
    main()
