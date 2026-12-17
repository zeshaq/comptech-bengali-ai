"""Replay the frozen CPU lookahead trials against earlier p1 controls. No models or device access."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

import ocr_greedy as prior
from ocr_greedy import pack, parse, require, digest
import bench_ocr_lookahead as runner

SCRIPT = "0b8bf16b5579fa3cce872822617a963550704fb7e5c3d4526b12bbbf864a4e67"
# SHA-256 of the ordered pair of transfer receipt digests, using prior.pack.
ARCHIVES = {
    "smoke": "6653642417414c77259d8c23543d0f4ff2f1f5b864c992bbe8e835e475772e7d",
    "bn": "2e1a71986af1016361cbabbf604418a52f6e1671278ed1e136323680b550481b",
    "print": "b029f9021cfe54e773deac54bbab4c9918de3331377f0ec57229ce634d18d065",
}
MODES = ("serial", "lookahead")
PATH = ("ready_wait", "hash", "submit", "h2d", "generate", "d2h", "next_wait", "decode")
STAGES = PATH + ("seconds", "prepare", "overlap", "generation_overlap")
EPS = 1e-7


def distribution(stages):
    result = {}
    for key in STAGES:
        a = sorted(s[key] for s in stages)
        result[key] = dict(total=math.fsum(a), p50=median(a), p95=a[math.ceil(len(a)*.95)-1])
    return result


def schedule(stages, timings, mode):
    """Reconstruct worker, digest, generation and collection intervals on one relative clock."""
    require(mode in MODES and stages, "Invalid schedule")
    end, previous = 0., None
    for stage, batch in zip(stages, timings, strict=True):
        times = {*STAGES, "prep_start", "prep_end"}
        require(set(stage) == times | {"prep_bytes", "prep_sha256"}
                and all(type(stage[k]) in (float, int) and 0 <= stage[k] < math.inf for k in times)
                and type(stage["prep_bytes"]) is int and stage["prep_bytes"] > 0
                and re.fullmatch("[0-9a-f]{64}", stage["prep_sha256"])
                and stage["seconds"] == batch["seconds"] and stage["generate"] == batch["generate_seconds"]
                and stage["hash"] > 0 and stage["prepare"] > 0, "Invalid CPU trace")
        start = end
        boundaries = {}
        for name in PATH:
            boundaries[name] = end
            end += stage[name]
        a, b = stage["prep_start"], stage["prep_end"]
        require(abs(end-start-stage["seconds"]) < EPS and abs(b-a-stage["prepare"]) < EPS
                and b <= boundaries["hash"]+EPS, "Preparation or critical path time mismatch")
        if previous is None or mode == "serial":
            require(a >= start-EPS, "Preparation started before serial submission")
        else:
            prev, slots = previous
            require(a >= slots["submit"]-EPS and b <= slots["decode"]+EPS, "Job overlaps hash or tokenizer")
            for key, left, right in (("overlap", "h2d", "next_wait"), ("generation_overlap", "generate", "d2h")):
                shared = max(0., min(b, slots[right])-max(a, slots[left]))
                require(abs(prev[key]-shared) < EPS, "Incorrect overlap interval")
        if mode == "serial":
            require(stage["overlap"] == stage["generation_overlap"] == 0, "Unexpected serial overlap")
        previous = stage, boundaries
    require(stages[-1]["overlap"] == stages[-1]["generation_overlap"] == 0, "Unconsumed job")
    return end


def pipeline(proof, mode, meta, timings):
    require(proof["strategy"] == mode and proof["runner_sha256"] == SCRIPT and type(proof["workers"]) is int
            and proof["workers"] == 1, "Wrong runner or CPU worker count")
    warm, stages = proof["warmup"], proof["batches"]
    schedule([warm], [meta["warmup"]], mode)
    span = schedule(stages, timings, mode)
    clock = meta["greedy_experiment"]["span_seconds"]
    require(abs(clock-span) < EPS, "Incorrect inclusive wall time")
    totals = distribution(stages)
    expected = dict(stages=totals, hash_adjusted_seconds=clock-totals["hash"]["total"],
                    fill_seconds=stages[0]["ready_wait"], drain_seconds=stages[-1]["seconds"]-stages[-1]["ready_wait"])
    expected.update(strategy=mode, runner_sha256=SCRIPT, workers=1, warmup=warm, batches=stages)
    require(pack(proof) == pack(expected), "Invalid pipeline totals, percentiles, fill or drain")
    digests = [(b["prep_sha256"], b["prep_bytes"]) for b in [warm, *stages]]
    require(digests[0] == digests[1], "Warmup did not reproduce CPU inputs")
    return digests


def archive(root, kind, manifest, batch, snapshot):
    keys = ((1, "graph"), (1, "p4")) if kind == "smoke" else ((1, "p1"), (2, "p1"))
    runs = [prior.load(root/f"greedy51-{kind}-{s}-{mode}", mode, manifest, batch, snapshot) for s, mode in keys]
    require(digest(pack([x[0]["sha256"]["receipt"] for x in runs])) == ARCHIVES[kind]
            and runs[0][3][-1] < runs[1][3][0], "Unreviewed greedy controls")
    same = prior.changes(runs[0][:3], runs[1][:3])
    require(same["predictions_identical"] and same["padded_ids_identical"], "Inconsistent greedy controls")
    return runs[0][:3], runs[1][3][-1]


def load(folder, mode, manifest, batch, snapshot, reference):
    raw, hashes = prior.transferred(folder)
    meta = parse(raw["summary.json"])
    proof = meta.pop("lookahead_experiment")
    rows, batches = ([parse(x) for x in raw[k+".jsonl"].splitlines()] for k in ("predictions", "batches"))
    prior.predictions(meta, rows, batches, manifest, batch, snapshot)
    counts, ids, stamps = prior.trace(meta, batches, rows, "p1")
    keys = pipeline(proof, mode, meta, batches)
    change = prior.changes(reference, (dict(sha256=hashes), rows, ids))
    metrics = {k: meta[k] for k in ("load_seconds", "generate_seconds", "peak_allocated_mib", "peak_reserved_mib",
                                    "empty", "truncated")}
    for key in ("fill_seconds", "drain_seconds", "hash_adjusted_seconds", "stages"):
        metrics[key] = proof[key]
    report = dict(metrics, sha256=hashes, counts=counts, seconds=meta["greedy_experiment"]["span_seconds"],
                  warmup_seconds=meta["warmup"]["seconds"], gpu=prior.telemetry(raw, stamps, meta["gpu_uuid"]),
                  versus_archive=change, ordered_ids_sha256=digest(pack(ids)), prep_sha256=digest(pack(keys)),
                  prep_bytes=sum(b for _, b in keys[1:]), start_utc=stamps[1].isoformat(), end_utc=stamps[2].isoformat())
    return report, proof["batches"], keys, stamps


def summarize(trials, stages):
    result = prior.pool(trials)
    adjusted = sum(r["hash_adjusted_seconds"] for r in trials)
    return dict(result, stages=distribution(stages), adjusted_lines_per_second=result["counts"]["n"]/adjusted,
                hash_adjusted_seconds=adjusted, mean_fill_seconds=sum(r["fill_seconds"] for r in trials)/len(trials),
                mean_drain_seconds=sum(r["drain_seconds"] for r in trials)/len(trials))


def comparison(serial, ahead):
    """Ratios above one favor lookahead. Use all six matched trials for each panel."""
    pairs = list(zip(serial, ahead, strict=True))
    require(len(pairs) == 6, "Expected six pairs")
    result = {}
    for k in ("seconds", "hash_adjusted_seconds", "generate_seconds"):
        ratios = [x[k]/y[k] for x, y in pairs]

        def pooled(selected):
            return sum(x[k] for x, y in selected)/sum(y[k] for x, y in selected)

        result[k] = dict(pooled_ratio=pooled(pairs), serial_first=pooled(pairs[::2]), lookahead_first=pooled(pairs[1::2]),
                         pair_ratios=ratios, minimum=min(ratios), median=median(ratios), maximum=max(ratios),
                         faster_pairs=sum(q > 1 for q in ratios), seconds_saved=sum(x[k]-y[k] for x, y in pairs))
    return result


def panel(root, source, kind):
    smoke = kind == "smoke"
    refs, manifest, batch, snapshot = prior.ocr_offsets.data(source, "bn" if smoke else kind)
    if smoke:
        manifest, batch = manifest[:5], 4
    reference, previous = archive(root, kind, manifest, batch, snapshot)
    trials, stages = ({k: [] for k in MODES} for _ in range(2))
    baseline = None
    parity = True
    for i in range(1, 2 if smoke else 7):
        for mode in MODES if i % 2 else MODES[::-1]:
            folder = root / f"ahead53-{kind}-{i}-{mode}"
            report, logs, keys, stamps = load(folder, mode, manifest, batch, snapshot, reference)
            require(previous < stamps[0], "Trial order changed or clocks overlap")
            previous = stamps[-1]
            if baseline is None:
                baseline = keys
            report["pair"] = i
            report["changed_prep_batches"] = sum(x != y for x, y in zip(keys[1:], baseline[1:], strict=True))
            change = report["versus_archive"]
            parity &= keys == baseline and change["predictions_identical"] and change["padded_ids_identical"]
            trials[mode].append(report)
            stages[mode].extend(logs)
    runs = {k: summarize(trials[k], stages[k]) for k in MODES}
    matched = comparison(trials["serial"], trials["lookahead"]) if parity and not smoke else None
    return dict(n=len(manifest), batch_size=batch, revision=snapshot.revision, input_sha256=digest(pack(manifest)),
                archive_sha256=ARCHIVES[kind], all_exact=parity, runs=runs, comparison=matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("results", type=Path)
    parser.add_argument("--bn", type=Path, required=True)
    parser.add_argument("--print", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and args.print is None:
        parser.error("The full study requires both development panels")
    require(runner.digest(runner.__file__) == SCRIPT and runner.digest(runner.greedy.__file__) == prior.SCRIPT
            and runner.digest(runner.bench.__file__) == prior.ocr.UNTRIMMED
            and runner.digest(runner.greedy.stock.__file__) == prior.ocr.GRAPH_RUNNER, "Wrong runner bundle")
    sources = {"smoke": args.bn} if args.smoke else {"bn": args.bn, "print": args.print}
    result = {k: panel(args.results, v, k) for k, v in sources.items()}
    print(json.dumps(dict(result, runner_sha256=SCRIPT, verifier_sha256=runner.digest(__file__),
                          base_verifier_sha256=runner.digest(prior.__file__), gpu_uuid_sha256=prior.DEVICE),
                     indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
