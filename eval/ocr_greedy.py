"""Validate two frozen greedy-decode development sweeps, emitting aggregate CPU evidence only."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import fmean

import score_ocr_lines as ocr
import ocr_offsets
import ocr_varlen
import bench_ocr_greedy as runner

require = runner.require
SCRIPT = "941619460df9ab472798b0f02fc1f25ade5ff8c5593d6e549cc7eb1bb1602b4c"
DEVICE = "b7d6f9bddca0881194b801a22075a2f8914f2fbb55d2eaaa2bc727b2b739abd1"
NAMES = ("predictions.jsonl", "summary.json", "batches.jsonl", "gpu.csv", "inventory")
MODES = {"graph": 1, "p1": 1, "p4": 4, "p8": 8}
COUNTS = ("n", "tokens", "visible_steps", "issued_steps", "pad_slots", "tail_steps", "tail_slots",
          "eager", "captures", "replays", "completion_polls")


def pack(value):
    return json.dumps(value, allow_nan=False, sort_keys=True).encode()


def unique(items):
    result = dict(items)
    require(len(items) == len(result), "Duplicate JSON key")
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda value: require(False, "Nonfinite JSON value"))


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    require(path.is_file() and not path.is_symlink(), "Expected a regular file")
    return path.read_bytes()


def transferred(folder):
    require(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(NAMES), "Different run inventory")
    raw = {name: read(folder/name) for name in NAMES}
    pins = {name: digest(raw[name]) for name in NAMES}
    evidence = read(folder.with_suffix(".hashes"))
    require(evidence == "".join(f"{pins[k]}  {k}\n" for k in NAMES).encode(), "Transfer hash mismatch")
    return raw, dict(pins, receipt=digest(evidence))


def utc(value):
    result = datetime.fromisoformat(value)
    require(result.tzinfo == timezone.utc, "Expected UTC timestamps")
    return result


def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def trace(meta, batches, rows, mode):
    """Derive cache lifetimes and work from useful lengths, independent of recorded graph counters."""
    proof = meta["greedy_experiment"]
    strategy = "graph" if mode == "graph" else "greedy"
    poll = MODES[mode]
    require(set(proof) == {"strategy", "poll", "runner_sha256", "sources", "warmup", "batches", "measured",
                           "span_seconds", "start_utc", "end_utc"}
            and proof["runner_sha256"] == SCRIPT and proof["sources"] == runner.PINS
            and proof["strategy"] == strategy and type(proof["poll"]) is int and poll == proof["poll"],
            "Wrong greedy source or polling interval")
    stamps = [utc(t) for t in (meta["timestamp"], proof["start_utc"], proof["end_utc"])]
    span = proof["span_seconds"]
    require(stamps[0] < stamps[1] < stamps[2] and positive(span) and span >= meta["seconds"]
            and abs((stamps[2]-stamps[1]).total_seconds() - span) < .01, "Inconsistent measured window")
    capacity = last_batch = consumed = 0
    ids, all_stats = [], []
    size = meta["batch_size"]
    for j, (timing, check) in enumerate(zip([meta["warmup"], *batches],
                                            [proof["warmup"], *proof["batches"]], strict=True)):
        start = max(j-1, 0) * size
        group = rows[start:start+size]
        visible = max(r["tokens"] for r in group)
        n, width, useful = len(group), max(r["prompt_tokens"] for r in group), sum(r["tokens"] for r in group)
        require(set(timing) == {"n", "tokens", "padded_input_width", "seconds", "generate_seconds"}
                and pack([timing["n"], timing["padded_input_width"], timing["tokens"]]) == pack([n, width, useful])
                and positive(timing["seconds"]) and positive(timing["generate_seconds"])
                and timing["seconds"] >= timing["generate_seconds"], "Invalid warmup or measured batch")
        need = max(512, width + 255)
        if last_batch != n or need > capacity:
            last_batch, capacity, consumed = n, need, 0
        blocks = math.ceil((visible-1)/poll)
        issued = min(256, 1+blocks*poll)
        eager = min(issued-1, max(0, 2-consumed))
        expected = dict(n=n, tokens=useful, padded_input_width=width, cache_capacity=capacity,
                        visible_steps=visible, issued_steps=issued, pad_slots=n*visible-useful,
                        tail_slots=n*(issued-visible), tail_steps=issued-visible, eager=eager,
                        captures=int(consumed <= 2 < consumed+issued-1), replays=issued-1-eager,
                        completion_polls=1+blocks)
        consumed += issued-1
        key = check["ids_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", key) and pack(check) == pack(dict(expected, ids_sha256=key)),
                "Inconsistent cache, replay, step or padding trace")
        ids.append(key)
        all_stats.append(expected)
    total = {k: sum(d[k] for d in all_stats[1:]) for k in COUNTS}
    detail = dict(strategy=strategy, cache_floor=512, script_sha256=ocr.GRAPH_RUNNER if mode == "graph" else SCRIPT,
                  captures=total["captures"]+all_stats[0]["captures"], replays=total["replays"]+all_stats[0]["replays"])
    require(ids[0] == ids[1] and pack(total) == pack(proof["measured"]) and total["replays"] > 0
            and pack(meta["decode_experiment"]) == pack(detail), "Wrong warmup, totals or graph activity")
    return total, ids, stamps


def predictions(meta, rows, batches, manifest, size, snapshot):
    fixed = dict(repo=snapshot.repo, revision=snapshot.revision, seed=ocr.bench.SEED,
                 input_sha256=digest(pack(manifest)), script_sha256=ocr.UNTRIMMED, batch_size=size,
                 prompt=ocr.bench.PROMPT, decode=ocr.bench.DECODE, n=len(manifest),
                 vision_attention="sdpa", text_attention="sdpa", mrope_section=[16, 24, 24],
                 gpu="NVIDIA L40S", dtype="torch.bfloat16", torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1")
    fields = {"engine", "revision", "raw_hyp", "hyp", "prompt_tokens", "tokens", "truncated"}
    for ref, row in zip(manifest, rows, strict=True):
        require(set(row) == ref.keys() | fields and pack(ref) == pack({k: row[k] for k in ref})
                and row["engine"] == snapshot.repo and row["revision"] == snapshot.revision
                and isinstance(row["raw_hyp"], str) and row["hyp"] == row["raw_hyp"].strip()
                and type(row["prompt_tokens"]) is int and row["prompt_tokens"] > 0
                and type(row["tokens"]) is int and 1 <= row["tokens"] <= 256
                and type(row["truncated"]) is bool and (not row["truncated"] or row["tokens"] == 256),
                "Unpaired prediction or invalid generation metadata")
    fixed.update(empty=sum(not r["hyp"] for r in rows), truncated=sum(r["truncated"] for r in rows))
    extra = {"timestamp", "gpu_uuid", "warmup", "load_seconds", "peak_allocated_mib", "peak_reserved_mib",
             "decode_experiment", "greedy_experiment"}
    require(meta.keys() == fixed.keys() | extra | ocr.bench.summarize(batches).keys()
            and pack(fixed) == pack({k: meta[k] for k in fixed})
            and all(positive(meta[k]) for k in ("peak_allocated_mib", "peak_reserved_mib", "load_seconds"))
            and meta["peak_reserved_mib"] >= meta["peak_allocated_mib"], "Wrong model, input, allocator or runtime")
    ocr.check_batches(meta, rows, batches, False)


def device(value):
    return digest(value.lower().removeprefix("gpu-").encode())


def telemetry(raw, stamps, gpu_uuid):
    """Host nvidia-smi timestamps were recorded in UTC. Sample strictly inside the measured span."""
    inventory = raw["inventory"].decode()
    sizes = re.findall(r"\|\s*(\d+)MiB\s*/\s*(\d+)MiB", inventory)
    drivers = re.findall(r"Driver Version:\s*([\d.]+)", inventory)
    require(device(gpu_uuid) == DEVICE and inventory.count("NVIDIA L40S") == 1 and len(sizes) == 1
            and drivers == ["580.196.07"] and int(sizes[0][1]) == 46068, "Wrong device or driver")
    _, start, end = stamps
    samples = []
    for stamp, uuid, used, free, util, power in csv.reader(raw["gpu.csv"].decode().splitlines(), skipinitialspace=True):
        t = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        used, free, util, power = int(used), int(free), int(util), float(power)
        require((not samples or samples[-1][0] < t) and device(uuid) == DEVICE
                and used >= 0 and free >= 0 and 0 < used + free <= 46069
                and 0 <= util <= 100 and positive(power), "Invalid telemetry or device")
        samples.append((t, used, free, util, power))
    window = [s for s in samples if start <= s[0] <= end]
    require(window and samples[0][0] <= start and samples[-1][0] >= end, "Missing telemetry coverage")
    times, used, free, util, power = zip(*window)
    edges = [start, *times, end]
    return dict(driver=drivers[0], samples=len(window), peak_used_mib=max(used), minimum_free_mib=min(free),
                mean_utilization_pct=fmean(util), mean_watts=fmean(power), peak_watts=max(power),
                max_gap_seconds=max((b-a).total_seconds() for a, b in zip(edges, edges[1:])),
                whole_run_samples=len(samples), whole_run_minimum_free_mib=min(s[2] for s in samples),
                whole_run_peak_used_mib=max(s[1] for s in samples))


def load(folder, mode, manifest, size, snapshot):
    raw, hashes = transferred(folder)
    meta = parse(raw["summary.json"])
    rows, batches = ([parse(line) for line in raw[k+".jsonl"].splitlines()] for k in ("predictions", "batches"))
    predictions(meta, rows, batches, manifest, size, snapshot)
    counts, ids, stamps = trace(meta, batches, rows, mode)
    run = {k: meta[k] for k in ("seconds", "generate_seconds", "load_seconds", "empty", "truncated",
                               "batch_p50_seconds", "batch_p95_seconds", "images_per_second", "tokens_per_second",
                               "peak_allocated_mib", "peak_reserved_mib")}
    proof = meta["greedy_experiment"]
    run.update(sha256=hashes, ordered_ids_sha256=digest(pack(ids)), counts=counts,
               warmup_counts={k: proof["warmup"][k] for k in COUNTS},
               batches_with_tail=sum(b["tail_steps"] > 0 for b in proof["batches"]),
               warmup_seconds=meta["warmup"]["seconds"], start_utc=stamps[1].isoformat(), end_utc=stamps[2].isoformat(),
               span_seconds=proof["span_seconds"], gpu=telemetry(raw, stamps, meta["gpu_uuid"]))
    return run, rows, ids, stamps


def changes(reference, trial):
    a, rows, ids = reference
    b, predictions, keys = trial
    delta = {"changed_"+k: sum(r[k] != s[k] for r, s in zip(rows, predictions, strict=True))
             for k in ("raw_hyp", "hyp", "tokens", "truncated", "prompt_tokens")}
    delta.update(predictions_identical=a["sha256"]["predictions.jsonl"] == b["sha256"]["predictions.jsonl"],
                 padded_ids_identical=ids == keys, changed_warmup_ids=ids[0] != keys[0],
                 changed_batches=sum(x != y for x, y in zip(ids[1:], keys[1:], strict=True)))
    return delta


def pool(trials):
    counts = {k: sum(t["counts"][k] for t in trials) for k in COUNTS}
    seconds = sum(t["seconds"] for t in trials)
    generate = sum(t["generate_seconds"] for t in trials)
    gpu = [t["gpu"] for t in trials]
    samples = sum(u["samples"] for u in gpu)
    return dict(trials=trials, counts=counts, seconds=seconds, generate_seconds=generate,
                lines_per_second=counts["n"]/seconds, useful_tokens_per_second=counts["tokens"]/seconds,
                generate_tokens_per_second=counts["tokens"]/generate,
                peak_allocated_mib=max(t["peak_allocated_mib"] for t in trials),
                peak_reserved_mib=max(t["peak_reserved_mib"] for t in trials),
                samples=samples, minimum_free_mib=min(u["minimum_free_mib"] for u in gpu),
                mean_watts=sum(u["samples"]*u["mean_watts"] for u in gpu)/samples,
                peak_watts=max(u["peak_watts"] for u in gpu))


def contrasts(runs, eligible):
    result = {}
    for a in ("graph", "p1"):
        for b in runs:
            if b == "graph" or a == b or a not in runs:
                continue
            left, right = runs[a], runs[b]
            result[b+"_vs_"+a] = dict(
                seconds_saved=left["seconds"]-right["seconds"],
                throughput_ratio=left["seconds"]/right["seconds"] if eligible else None,
                generation_ratio=left["generate_seconds"]/right["generate_seconds"] if eligible else None,
                sweep_ratios=[x["seconds"]/y["seconds"]
                              for x, y in zip(left["trials"], right["trials"], strict=True)] if eligible else None)
    return result


def panel(root, source, kind):
    smoke = kind == "smoke"
    refs, manifest, size, snapshot = ocr_offsets.data(source, "bn" if smoke else kind)
    if smoke:
        manifest, size = manifest[:5], 4
    modes = ("graph", "p4") if smoke else tuple(MODES)
    trials = {m: [] for m in modes}
    last = reference = None
    exact = True
    for sweep in ((1,) if smoke else (1, 2)):
        for mode in modes if sweep == 1 else reversed(modes):
            folder = root / f"greedy51-{kind}-{sweep}-{mode}"
            report, rows, ids, stamps = load(folder, mode, manifest, size, snapshot)
            require(last is None or last < stamps[0], "Reverse sweeps out of order or overlapping")
            last = stamps[-1]
            if reference is None:
                reference = report, rows, ids
            delta = changes(reference, (report, rows, ids))
            exact &= delta["predictions_identical"] and delta["padded_ids_identical"]
            report.update(sweep=sweep, versus_first_graph=delta)
            if not smoke:
                report["quality"] = ocr_varlen.quality(refs, rows, kind)[0]
            trials[mode].append(report)
    runs = {m: pool(v) for m, v in trials.items()}
    return dict(n=len(manifest), batch_size=size, input_sha256=digest(pack(manifest)), revision=snapshot.revision,
                all_exact=exact, runs=runs, comparisons=contrasts(runs, exact and not smoke))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("results", type=Path)
    parser.add_argument("--bn", required=True, type=Path)
    parser.add_argument("--print", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and args.print is None:
        parser.error("The full study requires both development panels")
    require(runner.digest(runner.__file__) == SCRIPT and runner.digest(ocr.bench.__file__) == ocr.UNTRIMMED
            and runner.digest(runner.stock.__file__) == ocr.GRAPH_RUNNER, "Changed runner bundle")
    sources = {"smoke": args.bn} if args.smoke else {"bn": args.bn, "print": args.print}
    report = {kind: panel(args.results, data, kind) for kind, data in sources.items()}
    print(json.dumps(dict(report, runner_sha256=SCRIPT, verifier_sha256=runner.digest(__file__),
                          gpu_uuid_sha256=DEVICE), indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
