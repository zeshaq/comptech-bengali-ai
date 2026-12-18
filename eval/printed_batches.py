"""Replay the first-25 development batch study from saved receipts, on CPU.

Give the full stage, independently computed checkpoint SHA-256, and parent
directory of the eight read-dev-{a,b}-first-25-bN runs. Pass a goes up,
pass b goes down. Each uses its own batch-one baseline. A changed rectangle
is removed and added. Score deltas and threshold crossings compare only
identical image/box pairs, while line comparisons cover every output in
order. Text differences use the original Unicode strings before NFC.
Batch latency uses nearest ranks in seconds. Throughput pools both passes
by dividing total lines by total measured seconds. Matching device IDs
and nonoverlapping timestamps cannot prove exclusive GPU use.
"""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
from uuid import UUID

import printed_development as dev
import printed_evidence as ev
from printed_evidence import digest, ratio, read, require

MODEL = "9055e70e64db3720c013006ee98451672b8f723304f66f24c6a051b3186e4479"
SETTINGS = dict(
    tag="first-25", model_sha256=MODEL, stage=dev.FULL, score_kind="ctc",
    gpu_name="NVIDIA L40S", torch="2.8.0+cu128", cuda="12.8",
    # read_scratch.py at 1337e86, training sources at 6d62e09 pinned in first-25/config.json.
    script_sha256="08ba37f09c1fe3034ddf391d9b74f0c96bae639a26c1f2c361f7edb4baa18737",
    training_scripts={
        "ink.py": "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172",
        "scratch_data.py": "c58d6207329d985549f2e4417a9929efcf0564b1e768fd58d30617e8e0c9ce86",
        "scratch_net.py": "cb7b878c036c4cd407e60c594684d551213c8ea8a7a3c78fac44c5075799d1cd",
        "train_scratch.py": "056c4fb3400b9d81ba6fc4ff34e626931c1bb6f92aeb134b99faa72956a04c4e",
    })
SIZES = (1, 8, 32, 128)
ORDER = [("a", b) for b in SIZES] + [("b", b) for b in reversed(SIZES)]
NUMBERS = ("load_seconds", "seconds", "lines_s", "batch_p50", "batch_p95",
           "peak_allocated_mib", "peak_reserved_mib")


def positive(value):
    # The pinned process emits float-valued JSON for timings and allocator counters.
    require(type(value) is Decimal and value > 0 and math.isfinite(float(value))
            and Decimal(str(float(value))) == value, "Invalid floating-point counter")
    return float(value)


def validate(info, expected):
    """Check the exact receipt schema, timing arithmetic and allocator units."""
    require(isinstance(info, dict)
            and info.keys() == {*expected, *NUMBERS, "batch_seconds", "timestamp", "gpu"}
            and all(type(info[k]) is type(v) and info[k] == v for k, v in expected.items()),
            "Unexpected run settings, record counts or hashes")
    gpu, stamp = info["gpu"], info["timestamp"]
    require(isinstance(gpu, str) and str(UUID(gpu)) == gpu and UUID(gpu).int, "Invalid GPU identifier")
    require(isinstance(stamp, str), "Invalid timestamp")
    start = datetime.fromisoformat(stamp)
    require(start.tzinfo == timezone.utc and start.isoformat() == stamp, "Expected UTC timestamp")
    timings = info["batch_seconds"]
    require(isinstance(timings, list) and len(timings) == math.ceil(info["n"] / info["batch"]),
            "Unexpected batch count")
    times = sorted(map(positive, timings))
    stats = {k: positive(info[k]) for k in NUMBERS}
    require(math.fsum(times) == stats["seconds"] and info["n"] / stats["seconds"] == stats["lines_s"]
            and times[math.ceil(.50 * len(times)) - 1] == stats["batch_p50"]
            and times[math.ceil(.95 * len(times)) - 1] == stats["batch_p95"], "Timing mismatch")
    allocated, reserved = stats["peak_allocated_mib"], stats["peak_reserved_mib"]
    require(allocated <= reserved <= 48 * 1024 and all((v * 2**20).is_integer() for v in (allocated, reserved)),
            "Invalid allocator counters")
    return start, gpu, dict(stats, batches=len(times))


def quality(refs, raw):
    """Separate misses and extras from recognition errors conditional on IoU matches."""
    audit, aligned = ev.align(refs, raw)
    require(audit["complete"], "Incomplete, malformed or misordered predictions")
    rows = [json.loads(line)["words"] for line in raw.splitlines()]
    c = Counter()
    for ref, (state, words) in zip(refs, aligned, strict=True):
        # ink.Line.regions always returns disjoint boxes separated by a real gap.
        require(all(a["box"][2] < b["box"][0] for a, b in zip(words, words[1:])),
                "Expected strictly separated left-to-right regions")
        c.update(ev.reading(ref, state, words)["counts"])
    bad_order = c["positive"] - c["line_ordered"]
    return rows, dict(ev.summary(c), missed_rate=ratio(c["missed"], c["gold"]),
                      extra_rate=ratio(c["extra"], c["emitted"]),
                      matched_incorrect_rate=ratio(c["wrong"], c["located"]),
                      geometry_or_order_errors=bad_order, geometry_or_order_rate=ratio(bad_order, c["positive"]),
                      ordered_incorrect_rate=ratio(c["line_ordered"] - c["line_joint"], c["line_ordered"]))


def load_run(path, batch, refs, input_sha):
    ev.private(path)
    raw = read(path / "predictions.jsonl")
    summary = read(path / "summary.json")
    rows, metrics = quality(refs, raw)
    expected = dict(SETTINGS, input_sha256=input_sha, predictions_sha256=digest(raw),
                    batch=batch, n=len(refs), regions=metrics["emitted"])
    start, gpu, stats = validate(ev.parse(summary), expected)
    stats.update(batch=batch, metrics=metrics, summary_sha256=digest(summary),
                 predictions_sha256=expected["predictions_sha256"])
    return start, gpu, stats, rows


def differences(left, right):
    c = Counter(box_lines=0, raw_lines=0, score_lines=0, removed_boxes=0, added_boxes=0,
                same_boxes=0, raw_changes=0, nfc_changes=0, higher=0, lower=0,
                up90=0, down90=0, up99=0, down99=0)
    deltas = []
    for before, after in zip(left, right, strict=True):
        for field, key in (("box", "box_lines"), ("text", "raw_lines"), ("score", "score_lines")):
            c[key] += [w[field] for w in before] != [w[field] for w in after]
        old = {tuple(w["box"]): w for w in before}
        new = {tuple(w["box"]): w for w in after}
        c["removed_boxes"] += len(old.keys() - new.keys())
        c["added_boxes"] += len(new.keys() - old.keys())
        for box in old.keys() & new.keys():
            x, y = old[box], new[box]
            a, b = x["score"], y["score"]
            c["same_boxes"] += 1
            c["raw_changes"] += x["text"] != y["text"]
            c["nfc_changes"] += ev.nfc(x["text"]) != ev.nfc(y["text"])
            c["higher"] += a < b
            c["lower"] += a > b
            for pct in (90, 99):
                c[f"up{pct}"] += a < pct / 100 <= b
                c[f"down{pct}"] += b < pct / 100 <= a
            deltas.append(abs(b - a))
    return dict(c, score_changes=c["higher"] + c["lower"], max_abs_delta=max(deltas, default=None),
                mean_abs_delta=ratio(math.fsum(deltas), len(deltas)))


def compare(stage, model_sha, runs):
    require(model_sha == MODEL, "Expected independent first-25 checkpoint SHA-256")
    ev.private(runs)
    refs, split = dev.development(stage)
    stats, rows = {}, {}
    earliest = card = None
    for name, batch in ORDER:
        run = runs / f"read-dev-{name}-first-25-b{batch}"
        key = f"{name}{batch}"
        start, gpu, s, rows[key] = load_run(run, batch, refs, split["inputs_sha256"])
        require(card is None or card == gpu, "Changed GPU")
        require(earliest is None or start >= earliest, "Wrong pass order or overlapping measurements")
        # Lower bound on process duration. It excludes startup, warm-up and file writes.
        earliest = start + timedelta(seconds=s["load_seconds"] + s["seconds"])
        card, stats[key] = gpu, s

    def pair(a, b):
        return dict(baseline=a, candidate=b, speedup=stats[b]["lines_s"] / stats[a]["lines_s"],
                    byte_identical=stats[a]["predictions_sha256"] == stats[b]["predictions_sha256"],
                    **differences(rows[a], rows[b]))

    changes = [pair(f"{p}1", f"{p}{n}") for p in "ab" for n in SIZES[1:]]
    repeats = [pair(f"a{n}", f"b{n}") for n in SIZES]
    pooled = {n: 2 * len(refs) / (stats[f"a{n}"]["seconds"] + stats[f"b{n}"]["seconds"]) for n in SIZES}
    scripts = (__file__, dev.__file__, ev.__file__)
    proof = dict(SETTINGS, input_sha256=split["inputs_sha256"], manifest_sha256=split["manifest_sha256"],
                 n=len(refs), gpu_sha256=digest(card.encode()),
                 validator_scripts={Path(p).name: digest(read(Path(p))) for p in scripts})
    return dict(evidence=proof, runs=stats, vs_one=changes, repeats=repeats, pooled_lines_s=pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("model_sha", help="SHA-256 of first-25/printed.safetensors")
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.stage, args.model_sha, args.runs), indent=2, allow_nan=False))
