"""Recheck the four locked boundary runs before scoring any of their synthetic labels."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import math
import os
from pathlib import Path
import sys

import numpy as np

import printed_confidence as collector
import printed_evidence as ev
from printed_evidence import digest, private, read, require, write

PRINTED = Path(__file__).resolve().parents[1] / "finetune" / "printed_words"
sys.path.insert(0, str(PRINTED))
import adaptive_ink as ai

STAGE = "ee059c13cda8cbcd80b051898dba00cd0dc93214daf4e5954c4d44bc2f6e6f45"
ORIGINAL_DEV = "b083a264d55870953fc5c36665520f6f5d32605c7636ee3ff751d093b704ceb4"
PINS = {**collector.INPUT_SCRIPTS,
        "adaptive_ink.py": "95d4844a384727eb12bd4cc7b4e8fc3681faf1bac92f7e4257ece556df286319",
        "observe_adaptive.py": "dc867a02e71c5a9f0cf3b5c55f07a613197320e46b5a67c57eff89c6cd984b26"}
MODES = ("original", "mask", "gap", "both")
parse, pack = collector.parse, collector.pack


def validate_summary(info, mode, stage):
    mask, gap = mode in ("mask", "both"), mode in ("gap", "both")
    settings = dict(seed=1217, cut_threshold=0, gap_batch=1024, word_batch=192, cudnn_benchmark=False,
                    matmul_tf32=False, cudnn_tf32=True, adaptive_mask=mask, adaptive_gap=gap)
    require(mode in MODES and info["tag"] == "syllable-27-adaptive" and info["mode"] == mode
            and info["model_sha256"] == collector.CHECKPOINT and info["config_sha256"] == collector.CONFIG
            and info["training_sha256"] == collector.TRAINING and info["scripts"] == PINS
            and info["script_sha256"] == PINS["observe_adaptive.py"] and info["score_kind"] == "ctc"
            and pack(info["settings"]) == pack(settings) and info["gpu_name"] == "NVIDIA L40S"
            and isinstance(info["gpu"], str) and info["gpu"] and info["torch"] == "2.8.0+cu128"
            and info["cuda"] == "12.8" and info["batch"] == 32 and info["n"] == stage["images"]
            and info["input_sha256"] == stage["inputs_sha256"], "Wrong inputs, model, mode or runtime")
    times = info["batch_seconds"]
    stats = ("lines_s", "peak_allocated_mib", "peak_reserved_mib", "load_seconds", "seconds")
    require(len(times) == math.ceil(info["n"] / 32)
            and all(type(x) in (int, float) and 0 < x < math.inf for x in times + [info[k] for k in stats])
            and math.fsum(times) == info["seconds"] and info["n"] / info["seconds"] == info["lines_s"]
            and info["peak_reserved_mib"] >= info["peak_allocated_mib"]
            and all(sorted(times)[math.ceil(q * len(times)) - 1] == info[k]
                    for k, q in (("batch_p50", .5), ("batch_p95", .95))), "Inconsistent timing or memory")


def inventory(root, runs, split):
    """Bind the reviewed sources, mode order and collector summaries without opening reference rows."""
    private(root)
    private(runs)
    require(ai.MODES == MODES and all(digest(read(PRINTED / n)) == pin for n, pin in PINS.items()),
            "Changed observer code")
    raw = read(root / "summary.json")
    require(digest(raw) == STAGE and split in ("dev", "test"), "Wrong boundary pool")
    stage = parse(raw)["splits"][split]
    private(root / split)
    private(root / split / "inputs")
    inputs = read(root / split / "inputs" / "manifest.jsonl")
    require(digest(inputs) == stage["inputs_sha256"], "Unexpected input order")
    previous = device = None
    receipts = {}
    for mode in MODES:
        path = runs / f"boundary34-{split}-{mode}"
        private(path)
        raw = read(path / "summary.json")
        info = parse(raw)
        require(raw == pack(info), "Noncanonical summary")
        validate_summary(info, mode, stage)
        timestamp = datetime.fromisoformat(info["timestamp"])
        require(timestamp.tzinfo and (previous is None or previous < timestamp), "Unexpected run order")
        previous = timestamp
        device = device or info["gpu"]
        require(info["gpu"] == device and (mode != "original" or split != "dev"
                or info["observations_sha256"] == ORIGINAL_DEV), "Device or baseline changed")
        receipts[mode] = digest(raw)
    return dict(stage=STAGE, split=split, device_sha256=digest(device.encode()), summaries=receipts,
                code={**collector.scripts(), "boundary_trial.py": digest(read(Path(__file__)))})


def verified_run(folder, inputs, items, mode, checksum, cache):
    raw = read(folder / "summary.json")
    require(digest(raw) == checksum, "Unexpected collector summary")
    info = parse(raw)
    raw = read(folder / "observations.jsonl")
    require(info["observations_sha256"] == digest(raw), "Changed observations")
    records = [parse(row) for row in raw.splitlines()]
    require(len(records) == len(items) == info["n"] and b"".join(map(pack, records)) == raw
            and sum(len(r["gaps"]) for r in records) == info["gaps"]
            and sum(len(r["words"]) for r in records) == info["regions"], "Partial observation set")
    projected = []
    for item, row in zip(items, records, strict=True):
        # The gap treatment only changes the classifier view. Both mask variants
        # still need separate verification of their emitted regions and logits.
        key = (item["id"], mode in ("mask", "both"))
        if key in cache:
            other = cache[key]
            require(other == (row["extent"], row["contrast"], [g[:2] for g in row["gaps"]]),
                    "Gap view changed the original mask")
        ai.measured(read(inputs / item["img"]), item, row, mode)
        cache[key] = (row["extent"], row["contrast"], [g[:2] for g in row["gaps"]])
        require(all(ev.valid_word(w, item["width"], item["height"]) for w in row["words"]),
                "Malformed raw word")
        projected.append(pack(dict(item, words=row["words"])))
    require(info["predictions_sha256"] == digest(b"".join(projected)), "Changed prediction projection")
    fields = ("observations_sha256", "predictions_sha256", "seconds", "lines_s", "batch_p50", "batch_p95",
              "regions", "gaps", "peak_allocated_mib", "peak_reserved_mib")
    return records, {k: info[k] for k in fields}


def cuts(gold, gaps):
    """Greedy left-to-right assignment of disjoint intervals to distinct reference gap midpoints."""
    spaces = [a["box"][2] + b["box"][0] for a, b in zip(gold, gold[1:])]
    candidates, selected = set(), set()
    total = 0
    for left, right, logit in gaps:
        hit = next((i for i, mid in enumerate(spaces) if 2 * left <= mid < 2 * right), None)
        if hit is not None:
            candidates.add(hit)
        if logit >= 0:
            total += 1
            if hit is not None:
                selected.add(hit)
    return dict(spaces=len(spaces), possible=len(candidates), cuts=total,
                correct_cuts=len(selected), extra_cuts=total-len(selected))


def line(ref, obs):
    result = ev.reading(ref, "ok", obs["words"])
    counts = result["counts"]
    counts.update(cuts(ref["words"], obs["gaps"]))
    counts.update(no_mask=int(not ref["blank"] and not obs["extent"]))
    for (script, _, correct), word in zip(result["scripts"], ref["words"], strict=True):
        counts[script + "_ref"] += 1
        counts[script + "_correct"] += int(correct)
        if "্" in word["text"]:
            counts["conjunct_ref"] += 1
            counts["conjunct_correct"] += int(correct)
    return counts, result["hits"]


def scopes(ref):
    view = "/".join(ref[k] for k in ("tone", "spacing", "texture"))
    yield "all"
    yield view
    yield "paper/" + ref["paper"]
    if len(ref["words"]) > 1:
        yield "multi/" + view
    if ref["blank"]:
        yield "blank/" + ref["paper"]


def summarize(refs, records):
    groups = defaultdict(Counter)
    scores = []
    for ref, obs in zip(refs, records, strict=True):
        counts, hits = line(ref, obs)
        for key in scopes(ref):
            groups[key].update(counts)
        scores.append((counts, hits))
    return {k: ev.summary(v) for k, v in groups.items()}, scores


def intervals(groups, samples=2000):
    """Resample complete source groups, keeping repeated renderings paired in both methods."""
    totals = np.asarray([groups[k] for k in sorted(groups)], dtype=np.int64)
    rng = np.random.default_rng(1217)
    draws = []
    for start in range(0, samples, 64):
        batches = min(64, samples - start)
        values = totals[rng.integers(len(totals), size=(batches, len(totals)))].sum(axis=1)
        require(np.all(values[:, :2] > 0), "Missing positive population")
        draws.append(100 * values[:, 2:] / values[:, :2])
    out = np.sort(np.vstack(draws), axis=0)[[int(.025 * samples), math.ceil(.975 * samples) - 1]]
    return dict(zip(("word_delta_pp", "line_delta_pp"), out.T.tolist(), strict=True))


def paired(refs, before, after):
    groups = defaultdict(lambda: [0] * 4)
    changes = defaultdict(Counter)
    for ref, (a, old), (b, new) in zip(refs, before, after, strict=True):
        word_pairs = list(zip(old, new, strict=True))
        delta = dict(word_gained=sum(y and not x for x, y in word_pairs),
                     word_lost=sum(x and not y for x, y in word_pairs),
                     line_gained=max(0, b["line_joint"] - a["line_joint"]),
                     line_lost=max(0, a["line_joint"] - b["line_joint"]),
                     blank_fixed=max(0, b["blank_correct"] - a["blank_correct"]),
                     blank_lost=max(0, a["blank_correct"] - b["blank_correct"]))
        for key in scopes(ref):
            changes[key].update(delta)
        row = groups[ref["group"]]
        row[0] += len(old)
        row[1] += a["positive"]
        row[2] += sum(new) - sum(old)
        row[3] += b["line_joint"] - a["line_joint"]
    return dict(scopes=changes, groups=len(groups), paired_95=intervals(groups))


def evaluate(root, runs, receipt):
    split = receipt["split"]
    stage = parse(read(root / "summary.json"))["splits"][split]
    inputs = root / split / "inputs"
    items = list(map(parse, read(inputs / "manifest.jsonl").splitlines()))
    require(len(items) == len({r["id"] for r in items}) == stage["images"], "Incomplete input manifest")
    data, timing, cache = {}, {}, {}
    for mode in MODES:
        folder = runs / f"boundary34-{split}-{mode}"
        data[mode], timing[mode] = verified_run(folder, inputs, items, mode, receipt["summaries"][mode], cache)
    del cache
    raw = read(root / split / "manifest.jsonl")
    require(digest(raw) == stage["manifest_sha256"], "Changed references")
    refs = list(map(parse, raw.splitlines()))
    require(all({k: r[k] for k in ev.IDENTITY} == item for r, item in zip(refs, items, strict=True))
            and len({r["group"] for r in refs}) == stage["groups"], "Reference mismatch")
    scores, metrics = {}, {}
    for mode in MODES:
        metrics[mode], scores[mode] = summarize(refs, data.pop(mode))
        totals = metrics[mode]["all"]
        require(totals["gold"] == stage["words"] and totals["blank"] == stage["blanks"]
                and totals["emitted"] == timing[mode]["regions"]
                and totals["cuts"] + totals["positive"] - totals["no_mask"] + totals["blank_regions"]
                == totals["emitted"], "Unaccounted regions")
    comparisons = {b + "_minus_" + a: paired(refs, scores[a], scores[b])
                   for a, b in (("original", "both"), ("original", "mask"), ("original", "gap"),
                                ("mask", "both"), ("gap", "both"))}
    return dict(receipt=receipt, timing=timing, metrics=metrics, comparisons=comparisons)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("seal", "score"))
    parser.add_argument("split", choices=("dev", "test"))
    for name in ("root", "runs", "lock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lock-sha")
    args = parser.parse_args()
    private(args.lock.parent)
    receipt = inventory(args.root, args.runs, args.split)
    data = pack(receipt)
    if args.command == "seal":
        require(not args.lock_sha, "Unexpected pin for new lock")
        write(args.lock, data)
        print(digest(data))
    else:
        require(args.lock_sha == digest(data) and read(args.lock) == data, "Review all four modes first")
        print(pack(evaluate(args.root, args.runs, receipt)).decode(), end="")


if __name__ == "__main__":
    main()
