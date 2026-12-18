"""Audit study 77 offline and print only aggregate timings and decision evidence.

Use OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m eval.combined77_verify LAB --receipt SHA256_OF_HOST_SHA256.
Host timings are intervals, not measurements of kernel overlap. Free device
bytes are observations at phase boundaries, not a continuous minimum.
"""
import argparse
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median

from . import combined77_anchor as anchor

check, seal = anchor.check, anchor.seal
RUNNER = "47949af31609c1a9e32e5c93ea7bb5b5ee55f52e832e424951d5d02b1c979cf6"
GOLD = "ba4a1d1f1215aedc619a3faf08ec5a4a7f7b1f1b7350535f95f3e503e4ee21d7"
BUCKETS = ((512, 242), (768, 394), (1024, 66))
SLOTS = [(w, i) for w, count in BUCKETS for i in range(count)]
JOBS = [[w, i, min(32, n-i)] for w, n in BUCKETS for i in range(0, n, 32)]
SHAPES = list(dict.fromkeys((w, n) for w, _, n in JOBS))
ARMS = ("serial", "overlap")
TAGS = ("both-1217", "both-1218", "both-1219")
MODEL_BYTES = 3 * 6766725 * 4
TIMES = ("seconds", "submit", "barrier", "drain", "clear_seconds", "check_seconds")


def sizes(graph):
    """The full pass uses per-job pinned slices but per-shape device storage."""
    host = sum(w*n for w, _, n in JOBS)
    device = sum(w*n for w, n in SHAPES)
    # One float per model/class at each of width / 4 frames.
    return dict(pageable_h2d=host*48, pinned_input=host*48, pinned_output=host*165*3,
                device_input=device*48, graph_output=device*165*3 if graph else 0)


def proof(gold, traces):
    """Recheck stored raw winners, literal substitutions and marker count independently."""
    raw, logical, bad = [], sha256(), 0
    signs = {162: 131, 163: 136, 164: 137}
    for (w, i), row in zip(SLOTS, traces, strict=True):
        ids = row["raw"]["beam_lm"]
        check((row["bucket"], row["slot"]) == (w, i) and type(ids) is list and len(ids) <= w//4
              and all(type(t) is int and 1 <= t <= 164 for t in ids), "Unexpected archived winner")
        raw.append(ids)
        bad += sum(t in signs for t in ids)
        logical.update(seal.encode(dict(bucket=w, slot=i, ids=[signs.get(t, t) for t in ids])))
    digest = sha256(json.dumps(raw, separators=(",", ":")).encode()).hexdigest()
    check(digest == gold["raw"] and logical.hexdigest() == gold["logical"], "Inconsistent archived paths")
    return dict(triples=gold["triples"], raw=digest, logical=gold["logical"], n=len(raw), malformed=bad,
                logits={tag: gold["models"][tag]["logits"] for tag in TAGS})


def fixed(lock, gold):
    """Exact emit_variation.verify state schema for each sealed Both reader."""
    check(gold["inputs"] == lock["inputs"] == seal.BLIND and gold["lock"] == anchor.LOCK
          and gold["cpu"]["smoke"] == 12 and list(gold["models"]) == list(TAGS)
          and all(gold["models"][t]["weights"] == lock["models"][t]["weights"] for t in TAGS),
          "Wrong benchmark anchors")
    states = {t: dict(tag=t, seed=int(t[-4:]), arm="logical", condition="both", env=lock["env"],
                      inputs=seal.BLIND, lock=anchor.LOCK, pins=lock["models"][t], source=lock["observer"],
                      loader=lock["loader"], emitter=lock["emitter"]) for t in TAGS}
    # The runner verifies smoke before timing but stores the immutable signature only.
    cpu = {k: v for k, v in gold["cpu"].items() if k != "smoke"}
    return dict(version=anchor.VERSION, source=RUNNER, gold=GOLD, states=states, cpu=cpu, jobs=JOBS,
                torch_threads=1, cpu_workers=4, tf32=False, dtype="float32")


def clock(value):
    check(type(value) is str, "Missing UTC clock")
    dt = datetime.fromisoformat(value)
    check(value == dt.isoformat() and dt.tzinfo == timezone.utc, "Unexpected UTC clock")
    return dt


def memory(m, floor):
    check(type(m) is dict and m.keys() == {"allocated", "reserved", "peak_allocated", "peak_reserved",
          "process_peak_rss", "device_bytes", "free_bytes"} and all(type(x) is int for x in m.values())
          and floor <= m["allocated"] <= m["reserved"] <= m["peak_reserved"] <= m["device_bytes"] <= 48*1024**3
          and m["allocated"] <= m["peak_allocated"] <= m["peak_reserved"] and m["process_peak_rss"] > 0
          and 0 <= m["free_bytes"] <= m["device_bytes"]-m["reserved"], "Invalid memory observation")


def resources(records):
    return dict(device_bytes=records[0]["device_bytes"], samples=len(records),
                observed_min_free_bytes=min(m["free_bytes"] for m in records),
                observed_max_free_bytes=max(m["free_bytes"] for m in records),
                **{k: max(m[k] for m in records) for k in ("peak_reserved", "peak_allocated", "process_peak_rss")})


def timing(row, arm, expected):
    check(type(row) is dict and row.keys() == {"arm", "replays", "before", "after", "checked", "spans", *TIMES}
          and row["arm"] == arm and type(row["replays"]) is int
          and row["replays"] == (0 if arm == "eager" else len(JOBS))
          and seal.encode(row["checked"]) == seal.encode(expected), "Wrong arm, graph count or result proof")
    spans = row["spans"]
    check(type(spans) is list and len(spans) == len(JOBS)
          and all(type(x) is list and len(x) == 2 and all(map(seal.positive, x)) for x in spans)
          and all(seal.positive(row[k]) or (k == "barrier" and arm == "overlap"
                  and type(row[k]) is float and row[k] == 0.) for k in TIMES), "Invalid host interval")
    wait, decode = map(math.fsum, zip(*spans))
    total = math.fsum([row["submit"], row["barrier"], wait, decode, row["drain"]])
    check(math.isclose(total, row["seconds"], rel_tol=1e-12), "Intervals do not telescope")
    before, after = row["before"], row["after"]
    for m in before, after:
        memory(m, MODEL_BYTES + sizes(True)["device_input"] + sizes(arm != "eager")["graph_output"])
    check(all(before[k] == before["peak_"+k] <= after["peak_"+k] for k in ("allocated", "reserved")),
          "Peaks were not reset or do not cover the pass")
    return dict(wait=wait, decode=decode, **{k: row[k] for k in TIMES})


def decision(serial, overlap):
    """Apply the three gates to unrounded paired seconds, retaining both orders."""
    ratios = [Fraction(a)/Fraction(b) for a, b in zip(serial, overlap, strict=True)]
    check(len(ratios) == 12, "Missing pair")
    by_order = {f"{arm}_first": median(ratios[i::2]) for i, arm in enumerate(ARMS)}
    wins = sum(x > 1 for x in ratios)
    speed = median(ratios)
    keep = speed >= Fraction(21, 20) and wins >= 9 and min(by_order.values()) > 1
    return dict(ratios=list(map(float, ratios)), median_ratio=float(speed), wins=wins,
                order_medians={k: float(v) for k, v in by_order.items()},
                leave_one_out=[float(median(ratios[:i]+ratios[i+1:])) for i in range(12)],
                median_saved_seconds=median(a-b for a, b in zip(serial, overlap, strict=True)),
                decision="overlap" if keep else "serial")


def verify(doc, gold, lock, expected):
    head = fixed(lock, gold)
    check(doc.keys() == head.keys() | {"started", "finished", "load_seconds", "decoder_seconds",
          "load_memory", "setup", "capture", "eager", "warmup", "pairs", "final_memory"}
          and seal.encode({k: doc[k] for k in head}) == seal.encode(head), "Unrecognized run identity or jobs")
    elapsed = (clock(doc["finished"])-clock(doc["started"])).total_seconds()
    setup, capture = doc["setup"], doc["capture"]
    preparation = dict(load=doc["load_seconds"], decoder=doc["decoder_seconds"],
                       setup=setup["seconds"], capture=capture["seconds"])
    check(setup.keys() == {"seconds", "memory", "sizes"} and capture.keys() == setup.keys() | {"shapes"}
          and all(map(seal.positive, preparation.values()))
          and seal.encode([setup["sizes"], capture["sizes"], capture["shapes"]])
          == seal.encode([sizes(False), sizes(True), SHAPES]), "Wrong setup, traffic or graph inventory")
    memory(doc["load_memory"], MODEL_BYTES)
    memory(setup["memory"], MODEL_BYTES + sizes(False)["device_input"])
    for m in capture["memory"], doc["final_memory"]:
        memory(m, MODEL_BYTES + sizes(True)["device_input"] + sizes(True)["graph_output"])
    warm, pairs = doc["warmup"], doc["pairs"]
    check(type(warm) is list and len(warm) == 2 and type(pairs) is list and len(pairs) == 12
          and all(type(p) is list and len(p) == 2 for p in pairs), "Incomplete pairs")
    rows = [doc["eager"], *warm, *(r for pair in pairs for r in pair)]
    plan = ("eager", *ARMS) + (ARMS+ARMS[::-1])*6
    times = [timing(row, arm, expected) for row, arm in zip(rows, plan, strict=True)]
    records = [doc["load_memory"], setup["memory"], rows[0]["before"], rows[0]["after"], capture["memory"],
               *(r[k] for r in rows[1:] for k in ("before", "after")), doc["final_memory"]]
    check(len({m["device_bytes"] for m in records}) == 1
          and all(a["process_peak_rss"] <= b["process_peak_rss"] for a, b in zip(records, records[1:]))
          and all(records[-2][k] <= records[-1][k] for k in ("peak_allocated", "peak_reserved")),
          "Inconsistent device or process peaks")
    accounted = math.fsum([*preparation.values(), *(r[k] for r in times
                          for k in ("clear_seconds", "seconds", "check_seconds"))])
    check(0 < elapsed and accounted <= elapsed+.002, "Impossible wall duration")
    measured = {}
    for arm in ARMS:
        indices = [i for i in range(3, len(plan)) if plan[i] == arm]
        seconds = [times[i]["seconds"] for i in indices]
        observed = [rows[i][k] for i in indices for k in ("before", "after")]
        measured[arm] = dict(seconds=seconds, lines_per_second=len(SLOTS)/median(seconds),
                             median_seconds={k: median(times[i][k] for i in indices) for k in times[0]},
                             memory=resources(observed))
    phases = dict(load=doc["load_memory"], setup=setup["memory"], capture=capture["memory"],
                  final=doc["final_memory"])
    for key, row in zip(("eager", "warm_serial", "warm_overlap"), rows[:3], strict=True):
        phases[key] = resources([row["before"], row["after"]])
    return dict(paired=decision(*(m["seconds"] for m in measured.values())), measured=measured,
                elapsed_seconds=elapsed, accounted_seconds=accounted, preparation_seconds=preparation,
                eager_seconds=times[0], warmup_seconds=dict(zip(ARMS, times[1:3], strict=True)),
                memory=resources(records), phase_memory=phases, traffic_bytes=sizes(True), unique_graphs=len(SHAPES),
                checked_passes=len(rows), checked_lines=len(rows)*len(SLOTS),
                checked_fp32_bytes=len(rows)*sizes(True)["pinned_output"], malformed_per_pass=expected["malformed"],
                replays=sum(r["replays"] for r in rows), measured_replays=sum(r["replays"] for r in rows[3:]))


def transfer(root, receipt):
    anchor.history._private(root, True)
    anchor.history._private(root/"host.sha256")
    anchor.history._folder(root/"run", ["summary.json"])
    check(anchor.history._sha(receipt), "Invalid host receipt digest")
    raw = anchor.pilot.pinned(root/"host.sha256", receipt)
    match = re.fullmatch(rb"([a-f0-9]{64})  summary\.json\n", raw)
    check(match, "Unexpected host file roster")
    pin = match[1].decode()
    return pin, seal.document(root/"run/summary.json", pin)


def audit(lab, receipt):
    root = lab/"combined77"
    check(not any((p/".git").exists() for p in (root, *root.resolve().parents)), "Require private lab")
    pin, doc = transfer(root, receipt)
    anchor.history._private(root/"gold.json")
    check(anchor.digest(seal.CODE/"bench_combined77.py") == RUNNER, "Different GPU runner")
    gold = anchor.reference(lab)
    check(seal.encode(gold) == anchor.pilot.pinned(root/"gold.json", GOLD), "Different reference")
    lock = seal.document(lab/"variation61/models.lock", anchor.LOCK)
    results = json.loads(anchor.pilot.pinned(lab/"scores/variation61.json", anchor.RESULTS))
    prior = results["decoders"]["both"]["native"]
    check(clock(doc["started"]) > clock(prior["start"])+timedelta(seconds=prior["seconds"]),
          "Benchmark predates its prior")
    raw = anchor.pilot.pinned(lab/"variation61/native/both/traces.jsonl", prior["files"]["traces"])
    expected = proof(gold, map(json.loads, raw.splitlines()))
    return dict(source=anchor.digest(Path(__file__)), runner=RUNNER, gold=GOLD, host=receipt, summary=pin,
                **verify(doc, gold, lock, expected))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--receipt", required=True)
    args = cli.parse_args()
    print(json.dumps(audit(args.lab, args.receipt), allow_nan=False, sort_keys=True))
