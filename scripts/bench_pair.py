"""Compare the same two resident OCR workers serially and concurrently on separate GPUs."""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

import bench_ocr as bench


def windows(repeats):
    """Interleave conditions, reversing their order on alternate passes."""
    for i in range(repeats):
        phases = ("base", "v1", "both")
        for phase in (reversed(phases) if i % 2 else phases):
            yield i, phase


def measure_window(workers):
    start = min(w["start"] for w in workers)
    end = max(w["end"] for w in workers)
    overlap = min(w["end"] for w in workers) - max(w["start"] for w in workers)
    if overlap <= 0 or any(w["n"] <= 0 for w in workers):
        raise ValueError("Workers did not overlap or processed an empty set")
    return dict(seconds=end - start, overlap_seconds=overlap if len(workers) > 1 else 0,
                n=sum(w["n"] for w in workers))


def summarize(records, repeats):
    totals = {}
    changes = {name: 0 for name in bench.MODELS}
    first = {}
    for i, phase in windows(repeats):
        selected = {}
        for name in bench.MODELS:
            if phase in ("both", name):
                item = records[name][i, phase]
                selected[name] = item
                reference = first.setdefault(name, item["outputs"])
                changes[name] += sum(a != b for a, b in zip(reference, item["outputs"], strict=True))
        result = measure_window(list(selected.values()))
        group = totals.setdefault(phase, dict(n=0, seconds=0, overlap_seconds=0))
        for k in group:
            group[k] += result[k]
    for group in totals.values():
        group["images_per_second"] = group["n"] / group["seconds"]
    sequential = totals["base"]["seconds"] + totals["v1"]["seconds"]
    return dict(windows=totals, speedup=sequential / totals["both"]["seconds"],
                changed_outputs=changes)


def worker(args, name, gpu, barrier):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    import transformers as tr

    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != gpu.removeprefix("GPU-"):
        raise RuntimeError("Unexpected GPU identity")
    torch.manual_seed(bench.SEED)
    snapshot = bench.MODELS[name]
    processor, model = bench.load_model(bench.verify_snapshot(args.lab, snapshot), torch, tr)
    inputs = bench.load_records(args.input)
    if not all(row.get("split") == "dev" for row in inputs):
        raise ValueError("Only use development probes")
    batches = [[args.input / row["img"] for row in inputs[j:j + args.batch_size]]
               for j in range(0, len(inputs), args.batch_size)]
    bench.predict(processor, model, batches[0], torch)
    run = dict(gpu=gpu, name=torch.cuda.get_device_name(), repo=snapshot.repo, revision=snapshot.revision,
               torch=torch.__version__, cuda=torch.version.cuda, transformers=tr.__version__,
               input_sha256=hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
               windows=[])
    for i, phase in windows(args.repeats):
        barrier.wait(timeout=300)
        if phase in ("both", name):
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            outputs, timings = [], []
            for paths in batches:
                batch, timing = bench.predict(processor, model, paths, torch)
                outputs.extend(batch)
                timings.append(timing)
            end = time.monotonic()
            run["windows"].append(dict(iteration=i, phase=phase, start=start, end=end,
                                       peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                       outputs=outputs, **bench.summarize(timings)))
    barrier.wait(timeout=300)  # Keep both models resident through the last window.
    (args.out / f"{name}.json").write_text(json.dumps(run))


def run(args):
    if args.base == args.v1 or args.batch_size < 1 or args.repeats < 1:
        raise ValueError("Use two different reserved UUIDs and positive counts")
    args.out.mkdir(mode=0o700, exist_ok=False)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    processes = [ctx.Process(target=worker, args=(args, name, getattr(args, name), barrier))
                 for name in bench.MODELS]
    try:
        for proc in processes:
            proc.start()
        while any(p.is_alive() for p in processes):
            for proc in processes:
                proc.join(timeout=1)
                if proc.exitcode not in (0, None):
                    raise RuntimeError("GPU worker failed")
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError("GPU worker failed")
    finally:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join()
    data = {name: json.loads((args.out / f"{name}.json").read_text()) for name in bench.MODELS}
    if len({v["input_sha256"] for v in data.values()}) != 1:
        raise ValueError("Workers saw different inputs")
    records = {name: {(w["iteration"], w["phase"]): w for w in v["windows"]} for name, v in data.items()}
    stats = summarize(records, args.repeats)
    for v in data.values():
        for window in v["windows"]:
            del window["outputs"]
    stats.update(workers=data, batch_size=args.batch_size, repeats=args.repeats,
                 prompt=bench.PROMPT, decode=bench.DECODE, seed=bench.SEED,
                 scripts={Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                          for p in (__file__, bench.__file__)})
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2))
    print(stats["windows"], stats["speedup"], stats["changed_outputs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in bench.MODELS:
        parser.add_argument("--" + key, required=True, help="Reserved GPU UUID including GPU- prefix")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    run(parser.parse_args())
