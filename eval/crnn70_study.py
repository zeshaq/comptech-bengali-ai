"""Rebuild study 70's independent FP32 checksums and verify the clocks and pair order."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median

if __package__:
    from . import line_variation_decode as base
else:
    import line_variation_decode as base

seal, check, digest = base.seal, base.check, base.digest
LOCK = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
OLD = "bf6ad38f1c6b374708f3043c2c023ec0087074baeff59597d87a92e5221fc1ab"
GOLD = "36af20d982c7daef3fcd32a021bfbfefd2eeadb09951c3594680181c8331b903"
RUNNER = "09978fcec1e2eec7b3bb2b75628c5aebea82278f88a62bdba791bb9ab4440a62"
TAG = "original-1217"
N = 702
BATCHES = [[w, i, min(32, n-i)] for w, n in base.pilot.BUCKETS.items() for i in range(0, n, 32)]
SHAPES = list(dict.fromkeys((w, n, j % 2) for j, (w, _, n) in enumerate(BATCHES)))
SIZES = dict(pageable_h2d=23715840, pageable_d2h=81523200, pinned_input=3145728,
             pinned_output=10813440, device_input=3145728)


def reference(lab):
    check(digest(seal.CODE/"bench_crnn.py") == RUNNER, "Changed GPU benchmark")
    doc = base.evidence(lab, LOCK, OLD)
    run = doc["observations"][TAG]
    folder = lab/"variation61"
    s = seal.document(folder/"emissions"/TAG/"summary.json", run["summary"])
    check(s["files"] == run["files"] and s["tag"] == TAG and s["lock"] == LOCK
          and s["pins"]["weights"] == doc["training"][TAG]["weights"], "Wrong archived state")
    arrays = base.arrays(folder, TAG, s)
    gold = dict(version="crnn70-v1", lock=LOCK, tag=TAG, weights=s["pins"]["weights"], inputs=s["inputs"],
                summary=run["summary"], logits={str(k): sha256(x).hexdigest() for k, x in arrays.items()},
                paths=s["files"]["paths.jsonl"], predictions=s["files"]["predictions.jsonl"])
    check(sha256(seal.encode(gold)).hexdigest() == GOLD, "Different FP32 reference")
    return gold, s


def memory(row):
    check(all(type(row[k]) is int and row[k] > 0 for k in ("allocated", "reserved", "peak_allocated",
          "peak_reserved", "process_peak_rss")) and row["allocated"] <= row["reserved"] <= row["peak_reserved"]
          and row["allocated"] <= row["peak_allocated"] <= row["peak_reserved"] <= 48*1024**3,
          "Invalid memory record")


def clock(text):
    x = datetime.fromisoformat(text)
    check(x.tzinfo == timezone.utc, "Expected UTC clocks")
    return x.timestamp()


def verify_phase(doc, arms):
    a, b = arms
    pairs = doc["pairs"]
    check(doc["arms"] == [a, b] and [r["arm"] for r in doc["warm"]] == [a, b] and
          [[r["arm"] for r in p] for p in pairs] == [[a, b], [b, a]]*4, "Unbalanced rounds")
    table = [{r["arm"]: r["seconds"] for r in p} for p in pairs]
    check(all(seal.positive(t) for r in table for t in r.values()), "Invalid measurement")
    values = {k: [r[k] for r in table] for k in arms}
    seconds = {k: dict(minimum=min(x), median=median(x), maximum=max(x)) for k, x in values.items()}
    rates = {k: N/s["median"] for k, s in seconds.items()}
    paired = [r[a]/r[b] for r in table]
    check(doc["seconds"] == seconds and doc["lines_per_second"] == rates and doc["ratios"] == paired
          and [doc[k] for k in ("median", "minimum", "maximum")] == [median(paired), min(paired), max(paired)],
          "Incorrect timing summary")
    runs = [r for p in pairs for r in p]
    summary = dict(seconds=seconds, rates=rates, ratio=median(paired), low=min(paired), high=max(paired),
                   improved=sum(x > 1 for x in paired), difference_s=median(r[a]-r[b] for r in table))
    summary["peak"] = {k: {m: max(r["after"][m] for r in runs if r["arm"] == k)
                            for m in ("peak_allocated", "peak_reserved")} for k in arms}
    return summary, [*doc["warm"], *runs]


def verify(doc, expected, archive):
    check(doc["version"] == expected["version"] and doc["gold_pin"] == GOLD and doc["gold"] == expected
          and doc["source"] == RUNNER and doc["n"] == N and doc["batch"] == 32 and doc["batches"] == BATCHES
          and doc["dtype"] == "float32" and doc["tf32"] is False and doc["torch_threads"] == 1
          and doc["setup"]["sizes"] == SIZES, "Changed protocol")
    check(set(doc["identity"]) == {"arm", "tag", "source", "env", "lock", "loader", "emitter",
          "inputs", "condition", "seed", "pins"} and all(v == archive[k] for k, v in doc["identity"].items()),
          "Different runtime or model")
    graph = doc["graph"]
    for obj in (doc["load_memory"], doc["setup"]["memory"], graph["before"], graph["after"], doc["final_memory"]):
        memory(obj)
    captured = graph["status"] == "captured"
    shapes = [list(x) for x in SHAPES]
    check(graph["warm_passes"] == 9 and graph["shapes"] == shapes[:len(graph["shapes"])]
          and all(seal.positive(v) for v in (doc["load_seconds"], doc["prep_seconds"], doc["setup"]["seconds"],
                                             graph["seconds"])), "Invalid setup")
    transfer, rows = verify_phase(doc["transfer"], ("eager", "async"))
    replay = None
    if captured:
        check(graph["shapes"] == shapes and "recovery" not in graph, "Missing captured graph")
        replay, add = verify_phase(graph["phase"], ("async", "graph"))
    else:
        check(graph["status"] == "unsupported" and "phase" not in graph and len(graph["shapes"]) < len(shapes)
              and graph["failed_shape"] == shapes[len(graph["shapes"])] and
              [r["arm"] for r in graph["recovery"]] == ["eager", "async"], "Invalid fallback")
        add = graph["recovery"]
    times = []
    target = dict(malformed=archive["malformed"], **{k: expected[k] for k in ("logits", "paths", "predictions")})
    setup = doc["prep_seconds"] + doc["load_seconds"] + doc["setup"]["seconds"]
    end = clock(doc["start"])+setup
    for j, r in enumerate(rows+add):
        start = clock(r["start"])
        if j == 18:
            end += graph["seconds"]
        check(start+.002 >= end and seal.positive(r["seconds"]) and seal.positive(r["verify_seconds"])
              and r["observed"] == target and r["replays"] == (24 if r["arm"] == "graph" else 0),
              "Observed data, schedule or clock disagreement")
        for k in ("before", "after"):
            memory(r[k])
        times.append(r["seconds"]+r["verify_seconds"])
        end = start+times[-1]
    elapsed = clock(doc["finished"])-clock(doc["start"])
    check(end <= clock(doc["finished"])+.002 and setup+graph["seconds"]+math.fsum(times) <= elapsed+.002,
          "Inconsistent pass duration")
    return dict(transfer=transfer, replay=replay, setup_s=setup, capture_s=graph["seconds"],
                status=graph["status"], passes=len(times), seconds=elapsed,
                checked_logits_bytes=len(times)*SIZES["pageable_d2h"], checked_lines=len(times)*N)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--pin")
    args = cli.parse_args()
    root = args.lab/"crnn70"
    gold, old = reference(args.lab)
    if args.pin:
        check(seal.document(root/"gold.json", GOLD) == gold and
              (root/"host.sha256").read_text() == args.pin+"  summary.json\n" and
              {x.name for x in (root/"run").iterdir()} == {"summary.json"}, "Different transfer")
        result = verify(seal.document(root/"run/summary.json", args.pin), gold, old)
        print(json.dumps(dict(source=digest(Path(__file__)), pin=args.pin, reference=GOLD, **result),
                         allow_nan=False, sort_keys=True))
    else:
        print(base.save(root/"gold.json", seal.encode(gold)))
