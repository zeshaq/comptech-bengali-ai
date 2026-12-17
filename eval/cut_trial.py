"""Frozen follow-up on printed-boundaries-1. Evaluate heads against a matched replay control."""
import argparse
from collections import Counter
from datetime import datetime
from functools import partial
import math
import os
from pathlib import Path

import boundary_trial as trial
from boundary_trial import digest, ev, pack, parse, private, read, require, write
import robust_ink


PIN = "5ef2b324d68f7a0b2fc438df142d778be36918ed3677f1f8cc7e9ad4e4a87ce6"
SCRIPTS = {**trial.PINS,
           "robust_ink.py": "ed06e637b7c98d6bbf55ecf4dea2fc2633446ecf54bf2e34d346f8fe7d85f43b",
           "read_cuts.py": "f3995e7afcdad273c933baa8b1643b6d0245089db0ffb784861a316f5159424e"}
READER = "0d82cd008c23f7f1b89fa72ef5fb5df00ac5c79caf9831a4b50fd1ad80f55dc0"
HEADS = {
    "parent": None,
    "replay": dict(report="5c295b1f3f8d15070baecccf955ca49552966f768322a5a94a6cd18da8561d3f",
                   weights="fd5e851752d1d82e9171e96bcf8e1bc75bbd0e5aaccde7cbb7f6365a7e956d12",
                   state="7f8144da44f146e7014716fe28d303c89d9dcd17737e45add783aa5d164c6296"),
    "narrow": dict(report="d19af3715fa808c87c1b257d373f1ef19cda75bbe81dc3574ae5d79a704e9f3a",
                   weights="e51e6a77ccdbbdf9cff079504941f39e45f2993918957a35f8b2c2526ec99040",
                   state="1625f7912f6df3a36063be61571abb60ab6b733d672826466b9771918e421511"),
}
ARMS = tuple(f"{mask}-{head}" for head in HEADS for mask in ("mask", "robust"))
PAIRS = [("robust-replay", "robust-narrow"), ("mask-replay", "mask-narrow")]
PAIRS += [(f"mask-{h}", f"robust-{h}") for h in HEADS]
PAIRS += [(f"{m}-parent", f"{m}-{h}") for m in ("mask", "robust") for h in ("replay", "narrow")]
PAIRS += [("mask-parent", "robust-narrow")]


def check_report(info, arm, stage, device):
    mask, head = arm.split("-")
    expected = dict(tag="printed-cuts-1", parent=trial.collector.CHECKPOINT, reader=READER, head=head,
                    proof=HEADS[head], mask=mask, scripts=SCRIPTS, input_sha256=stage["inputs_sha256"],
                    n=stage["images"], batch=32, seed=1217, score_kind="ctc", cut_threshold=0,
                    gap_batch=1024, word_batch=192, torch="2.8.0+cu128", cuda="12.8", gpu_name="NVIDIA L40S",
                    cudnn_benchmark=False, cudnn_tf32=True, matmul_tf32=False)
    require(arm in ARMS and pack({k: info[k] for k in expected}) == pack(expected)
            and digest(info["gpu"].encode()) == device, "Unreviewed head, mask, inputs, device or settings")
    times = info["batch_seconds"]
    require(len(times) == math.ceil(info["n"] / 32)
            and all(type(t) in (float, int) and 0 < t < math.inf for t in [*times, info["setup_seconds"]])
            and math.fsum(times) == info["seconds"] and info["lines_s"] == info["n"] / info["seconds"]
            and all(info[k] == sorted(times)[math.ceil(q * len(times)) - 1]
                    for k, q in (("batch_p50", .5), ("batch_p95", .95)))
            and 0 < info["peak_allocated_mib"] <= info["peak_reserved_mib"] < math.inf, "Runtime mismatch")


def seal(root, runs, split, first_lock, first_pin):
    require(digest(read(Path(trial.__file__))) == PIN
            and all(digest(read(trial.PRINTED / name)) == pin for name, pin in SCRIPTS.items()),
            "Unexpected observer or evaluation scripts")
    baseline = trial.inventory(root, runs, split)
    require(pack(baseline) == read(first_lock) and digest(pack(baseline)) == first_pin, "Unreviewed first trial")
    stage = parse(read(root / "summary.json"))["splits"][split]
    old = parse(read(runs / f"boundary34-{split}-mask" / "summary.json"))
    previous = datetime.fromisoformat(parse(read(runs / f"boundary34-{split}-both" / "summary.json"))["timestamp"])
    summaries = {}
    for arm in ARMS:
        folder = runs / f"head36-{split}-{arm}"
        private(folder)
        raw = read(folder / "summary.json")
        info = parse(raw)
        require(pack(info) == raw, "Noncanonical report")
        check_report(info, arm, stage, baseline["device_sha256"])
        stamp = datetime.fromisoformat(info["timestamp"])
        require(previous < stamp, "Unexpected chronology")
        previous = stamp
        if arm == "mask-parent":
            require(old["observations_sha256"] == info["observations_sha256"], "Changed mask control")
        summaries[arm] = digest(raw)
    return dict(first_sha256=first_pin, summaries=summaries, split=split, script=digest(read(Path(__file__))))


def observations(folder, inputs, items, arm, pin):
    raw = read(folder / "summary.json")
    require(digest(raw) == pin and arm in ARMS, "Wrong arm or summary")
    info = parse(raw)
    raw = read(folder / "observations.jsonl")
    require(info["observations_sha256"] == digest(raw), "Changed observations")
    check = robust_ink.measured if arm.startswith("robust-") else partial(trial.ai.measured, mode="mask")
    projected, observations = [], []
    for item, line in zip(items, raw.splitlines(keepends=True), strict=True):
        row = parse(line)
        require(pack(row) == line and all(ev.valid_word(w, item["width"], item["height"]) for w in row["words"]),
                "Malformed readings")
        check(read(inputs / item["img"]), item, row)
        projected.append(pack(dict(item, words=row["words"])))
        observations.append(row)
    require(len(observations) == info["n"] and sum(len(x["words"]) for x in observations) == info["regions"]
            and sum(len(x["gaps"]) for x in observations) == info["gaps"]
            and digest(b"".join(projected)) == info["predictions_sha256"], "Wrong count or projection")
    keys = ("gaps", "regions", "seconds", "lines_s", "batch_p50", "batch_p95", "peak_allocated_mib",
            "peak_reserved_mib", "observations_sha256", "predictions_sha256")
    return observations, {k: info[k] for k in keys}


def mask_signature(row):
    return digest(pack((row["id"], row["contrast"], row["extent"], [v[:2] for v in row["gaps"]])))


def shared(refs, left, right):
    """Measure observed reading changes on identical image coordinates within one mask method."""
    stats = Counter(shared=0, changed=0, digit_changes=0, exact_gained=0, exact_lost=0)
    for ref, a, b in zip(refs, left, right, strict=True):
        for box in a.keys() & b.keys():
            x, y = a[box], b[box]
            stats["shared"] += 1
            if x == y:
                continue
            stats["changed"] += 1
            stats["digit_changes"] += int(ev.digits(x) != ev.digits(y))
            # This is a crop-local diagnostic. Joint page scoring uses full set assignment.
            match = ev.match(ref["words"], [{"box": box}])
            if match:
                text = ref["words"][match[0][1]]["text"]
                stats["exact_gained"] += int(y == text)
                stats["exact_lost"] += int(x == text)
    return dict(stats)


def evaluate(root, runs, receipt):
    split = receipt["split"]
    stage = parse(read(root / "summary.json"))["splits"][split]
    inputs = root / split / "inputs"
    raw = read(inputs / "manifest.jsonl")
    require(digest(raw) == stage["inputs_sha256"], "Input drift")
    items = list(map(parse, raw.splitlines()))
    raw = read(root / split / "manifest.jsonl")
    require(digest(raw) == stage["manifest_sha256"], "Reference drift")
    refs = list(map(parse, raw.splitlines()))
    require(len({r["id"] for r in items}) == len(items) == stage["images"]
            and all({k: r[k] for k in ev.IDENTITY} == item for r, item in zip(refs, items, strict=True))
            and len({r["group"] for r in refs}) == stage["groups"], "Unexpected corpus")
    summaries, scores, timings, boxes, signatures = {}, {}, {}, {}, {}
    for arm in ARMS:
        data, timings[arm] = observations(runs / f"head36-{split}-{arm}", inputs, items, arm,
                                          receipt["summaries"][arm])
        mask = arm.split("-")[0]
        signature = [mask_signature(row) for row in data]
        require(signatures.setdefault(mask, signature) == signature, "Classifier changed foreground geometry")
        summaries[arm], scores[arm] = trial.summarize(refs, data)
        boxes[arm] = [{tuple(w["box"]): w["text"] for w in row["words"]} for row in data]
        del data
        total = summaries[arm]["all"]
        require(total["gold"] == stage["words"] and total["blank"] == stage["blanks"]
                and total["emitted"] == timings[arm]["regions"]
                and total["emitted"] == total["cuts"] + total["positive"] - total["no_mask"] + total["blank_regions"],
                "Unaccounted population")
    changes = {}
    for a, b in PAIRS:
        diff = trial.paired(refs, scores[a], scores[b])
        if a.split("-")[0] == b.split("-")[0]:
            diff["shared_boxes"] = shared(refs, boxes[a], boxes[b])
        changes[b + "_minus_" + a] = diff
    return dict(receipt=receipt, metrics=summaries, comparisons=changes, timing=timings)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("seal", "score"))
    parser.add_argument("split", choices=("dev", "test"))
    for key in ("root", "runs", "first", "lock"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--first-sha", required=True)
    parser.add_argument("--lock-sha")
    args = parser.parse_args()
    private(args.lock.parent)
    receipt = seal(args.root, args.runs, args.split, args.first, args.first_sha)
    raw = pack(receipt)
    if args.command == "seal":
        require(not args.lock_sha, "Unexpected pin for new lock")
        write(args.lock, raw)
        print(digest(raw))
    else:
        require(read(args.lock) == raw and args.lock_sha == digest(raw), "Check six ordered summaries first")
        print(pack(evaluate(args.root, args.runs, receipt)).decode(), end="")


if __name__ == "__main__":
    main()
