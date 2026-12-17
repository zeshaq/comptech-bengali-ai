"""Audit the paired 84 stream trial on the workstation. Print aggregates only.

Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1.
python -B -m eval.streams84_verify LAB --receipt SHA256_OF_HOST_SHA256 --runner RUNNER_SHA256

Both timed paths overlap CPU decoding with ordered event waits. Only the
lane sequence distinguishes them. Memory snapshots give sampled headroom.
The calculated extra payload excludes graph internals and allocator slack.
"""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
from statistics import median

from . import combined77_verify as old

anchor, seal, check = old.anchor, old.seal, old.check
VERSION = "streams84-v1"
PLAN = "aad979cfde909d6bcfdfda1f0f280d0b7f272151ce592f42bbf238ebfecd04e5"
VERIFIER = "dc0ad8b13611d30a70540c8aa06a84192fbf6f434299d8a39d2737e0168b1e34"
MIN_FREE = 32 * 2**30
ARMS = ("single", "dual")
SCHEDULE = (ARMS, ARMS[::-1]) * 6
LANES = {"eager0": [0]*24, "eager1": [1]*24, "single": [0]*24, "dual": [0, 1]*12}
SHAPES = [[lane, w, n] for lane in (0, 1) for w, n in old.SHAPES]


def sizes(graph):
    result = old.sizes(graph)
    for key in ("device_input", "graph_output"):
        result[key] *= 2
    return result


def floor(graph):
    buffers = sizes(graph)
    return old.MODEL_BYTES + buffers["device_input"] + buffers["graph_output"]


def timing(record, path, expected):
    """Preserve both arms' #77 overlap timing semantics, including the near-zero barrier."""
    check(type(record) is dict and type(record.get("lanes")) is list
          and all(type(x) is int for x in record["lanes"]) and record["lanes"] == LANES[path],
          "Wrong lane count or assignment")
    graph = path in ARMS
    row = {k: v for k, v in record.items() if k != "lanes"}
    result = old.timing(row, "overlap" if graph else "eager", expected)
    for m in row["before"], row["after"]:
        old.memory(m, floor(graph))
    return result


def decision(single, dual, free):
    """Apply the exact paired timing test and the additional sampled-headroom gate."""
    check(type(free) is int and free >= 0, "Invalid sampled memory")
    result = old.decision(single, dual)
    by_order = result["order_medians"]
    timing_pass = result["decision"] == "overlap"
    memory_pass = free >= MIN_FREE
    return dict(result, order_medians=dict(single_first=by_order["serial_first"],
                                           dual_first=by_order["overlap_first"]),
                timing_pass=timing_pass, headroom_pass=memory_pass, minimum_required_free_bytes=MIN_FREE,
                decision="dual" if timing_pass and memory_pass else "single")


def verify(doc, gold, lock, expected, runner):
    check(anchor.history._sha(runner) and runner != old.RUNNER, "Expected independent study 84 runner SHA")
    header = dict(old.fixed(lock, gold), version=VERSION, source=runner, plan=PLAN, inherited=old.RUNNER)
    check(type(doc) is dict and doc.keys() == header.keys() | {
          "started", "finished", "load_seconds", "decoder_seconds", "load_memory",
          "setup", "capture", "eager", "warmup", "pairs", "final_memory"}
          and seal.encode({k: doc[k] for k in header}) == seal.encode(header), "Changed run identity or jobs")
    elapsed = (old.clock(doc["finished"])-old.clock(doc["started"])).total_seconds()
    setup, capture = doc["setup"], doc["capture"]
    check(type(setup) is type(capture) is dict and setup.keys() == {"seconds", "memory", "sizes"}
          and capture.keys() == setup.keys() | {"shapes"}, "Missing setup or graph receipt")
    prep = dict(load=doc["load_seconds"], decoder=doc["decoder_seconds"],
                setup=setup["seconds"], capture=capture["seconds"])
    check(all(map(seal.positive, prep.values()))
          and seal.encode([setup["sizes"], capture["sizes"], capture["shapes"]])
          == seal.encode([sizes(False), sizes(True), SHAPES]), "Different device lanes, shapes or setup")

    eager, warm, pairs = doc["eager"], doc["warmup"], doc["pairs"]
    check(all(type(x) is list and len(x) == 2 for x in (eager, warm))
          and type(pairs) is list and len(pairs) == len(SCHEDULE)
          and all(type(p) is list and len(p) == 2 for p in pairs), "Incomplete passes")
    rows = [*eager, *warm, *(r for pair in pairs for r in pair)]
    paths = ["eager0", "eager1", *ARMS, *(path for pair in SCHEDULE for path in pair)]
    times = [timing(r, path, expected) for r, path in zip(rows, paths, strict=True)]
    charged = ("clear_seconds", "seconds", "check_seconds")
    accounted = math.fsum([*prep.values(), *(t[k] for t in times for k in charged)])
    check(0 < elapsed and accounted <= elapsed+.002, "Host times exceed elapsed run")

    phases = dict(load=doc["load_memory"], setup=setup["memory"], capture=capture["memory"],
                  final=doc["final_memory"])
    for name, m in phases.items():
        old.memory(m, old.MODEL_BYTES if name == "load" else floor(name != "setup"))
    records = [phases["load"], phases["setup"], *(x[k] for x in eager for k in ("before", "after")),
               phases["capture"], *(x[k] for x in rows[2:] for k in ("before", "after")), phases["final"]]
    check(len({m["device_bytes"] for m in records}) == 1
          and all(a["process_peak_rss"] <= b["process_peak_rss"] for a, b in zip(records, records[1:]))
          and all(records[-2][k] <= records[-1][k] for k in ("peak_allocated", "peak_reserved")),
          "Inconsistent device or process peaks")
    resources = old.resources(records)
    for name, row in zip(("eager0", "eager1", "warm_single", "warm_dual"), rows[:4], strict=True):
        phases[name] = old.resources([row["before"], row["after"]])

    measured = {}
    for arm in ARMS:
        idx = [i for i in range(4, len(rows)) if paths[i] == arm]
        seconds = [times[i]["seconds"] for i in idx]
        measured[arm] = dict(seconds=seconds, lines_per_second=len(old.SLOTS)/median(seconds),
                             median_seconds={k: median(times[i][k] for i in idx) for k in times[0]},
                             memory=old.resources([rows[i][k] for i in idx for k in ("before", "after")]))
    paired = decision(measured["single"]["seconds"], measured["dual"]["seconds"], resources["observed_min_free_bytes"])
    extra = {k: sizes(True)[k] - old.sizes(True)[k] for k in ("device_input", "graph_output")}

    def lane_replays(graph_rows):
        return [sum(row["lanes"].count(lane) for row in graph_rows) for lane in (0, 1)]

    return dict(paired=paired, measured=measured, elapsed_seconds=elapsed, accounted_seconds=accounted,
                preparation_seconds=prep, eager_seconds=dict(zip(paths[:2], times[:2], strict=True)),
                warmup_seconds=dict(zip(ARMS, times[2:4], strict=True)), phase_memory=phases, memory=resources,
                traffic_bytes=sizes(True), extra_resident_bytes_vs77=dict(extra, total=sum(extra.values())),
                unique_graphs=len(SHAPES), checked_passes=len(rows), checked_lines=len(rows)*len(old.SLOTS),
                checked_fp32_bytes=len(rows)*sizes(True)["pinned_output"], malformed_per_pass=expected["malformed"],
                pass_order=paths, lane_replays=lane_replays(rows[2:]), measured_lane_replays=lane_replays(rows[4:]),
                replays=sum(row["replays"] for row in rows), measured_replays=sum(row["replays"] for row in rows[4:]))


def sources(runner):
    check(anchor.history._sha(runner) and runner != old.RUNNER and all(anchor.digest(p) == h for p, h in (
        (Path(old.__file__), VERIFIER), (seal.CODE/"STREAMS84.md", PLAN),
        (seal.CODE/"bench_combined77.py", old.RUNNER), (seal.CODE/"bench_streams84.py", runner))),
        "Unexpected protocol or benchmark source")


def audit(lab, receipt, runner):
    sources(runner)
    root = lab/"streams84"
    check(not any((p/".git").exists() for p in (root, *root.resolve().parents)), "Require private lab")
    pin, doc = old.transfer(root, receipt)
    check(doc.get("source") == runner, "Different runner receipt")
    path = lab/"combined77/gold.json"
    anchor.history._private(path)
    gold = anchor.reference(lab)
    check(seal.encode(gold) == anchor.pilot.pinned(path, old.GOLD), "Different reference")
    lock = seal.document(lab/"variation61/models.lock", anchor.LOCK)
    results = json.loads(anchor.pilot.pinned(lab/"scores/variation61.json", anchor.RESULTS))
    prior = results["decoders"]["both"]["native"]
    check(old.clock(doc["started"]) > old.clock(prior["start"])+timedelta(seconds=prior["seconds"]),
          "Benchmark predates its reference")
    raw = anchor.pilot.pinned(lab/"variation61/native/both/traces.jsonl", prior["files"]["traces"])
    expected = old.proof(gold, map(json.loads, raw.splitlines()))
    return dict(source=anchor.digest(Path(__file__)), runner=runner, plan=PLAN, inherited=old.RUNNER,
                verifier77=VERIFIER, gold=old.GOLD, host=receipt, summary=pin,
                **verify(doc, gold, lock, expected, runner))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--receipt", required=True)
    cli.add_argument("--runner", required=True)
    args = cli.parse_args()
    print(json.dumps(audit(args.lab, args.receipt, args.runner), allow_nan=False, sort_keys=True))
