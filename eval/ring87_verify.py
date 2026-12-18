"""Audit study 87's two fixed host staging schedules on the workstation.

python -B -m eval.ring87_verify LAB --host SHA256_OF_HOST_SHA256

Each event is a cumulative host clock. Replay every submission, wait,
digest and decode in program order before taking any timing differences.
Completion gaps include the first submission through the first decoded
batch. They measure cadence in this stream, not request latency.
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

from . import streams84_verify as streams

anchor, seal, check, old = streams.anchor, streams.seal, streams.check, streams.old
PLAN = "e7ef3ba8a7099fb46e9a47412da15773f43bd96910cd4de0d3476739729689e0"
RUNNER = "305886dfceb0b6e4889578b86c74bfe6db0aa10aacd40f4c415de3affd4b0332"
BASE = "ae1e36132f62ebf2f75f83d8e87651bac5bf4811ce3f12516e9f377141c566ee"
VERIFIER = "d08726dfaad496025f0f7c5f1fb7becc63a7681ce31437271637021b6a38c60f"
PACKAGE = "c1b8240ad11cff9583d487d26f785de00812ccb112ca03cc805c501c5ed19e31"
DEVICE = "83bada68a03f5bb09e5d1906df9f234d2cd5223bff7b05f04fcc76af56f7264e"
TOTAL_MIB = 46068
ARMS = ("full","four")
ORDER = [((p,i),arm) for p in range(1,9)
         for i,arm in enumerate(ARMS if p%2 else ARMS[::-1],1)]
FILES = ("run/summary.json","opening","closing","run.log","inventory")
N = len(old.JOBS)
TRIALS = 5


def sizes(mode, graph):
    check(mode in ARMS, "Invalid mode")
    cells = [w*n for w,_,n in old.JOBS] if mode == "full" else [32*1024]*4
    return dict(streams.sizes(graph), slots=cells, pinned_input=sum(cells)*48, pinned_output=sum(cells)*495)


def payload(mode):
    buffers = sizes(mode,True)
    return buffers["pinned_input"] + buffers["pinned_output"]


def timeline(events, mode, lane, seconds):
    """Reconstruct the bounded work queue using a single strictly increasing clock."""
    capacity = len(sizes(mode,False)["slots"])
    check(type(events) is list and len(events) == N and seal.positive(seconds), "Incomplete clock")
    for j,row in enumerate(events):
        path = j%2 if lane is None else lane
        check(type(row) is list and len(row) == 7 and all(type(i) is int for i in row[:3])
              and row[:3] == [j,j%capacity,path] and all(map(seal.positive,row[3:])),
              "Wrong event, slot, stream or timestamp")
    cursor, last = 0., 0.
    spans = {k:[] for k in ("submit","wait","hash","decode","drain")}
    gaps = []

    def advance(kind, stamp):
        nonlocal cursor
        check(cursor < stamp, "Submission before consumption or reversed clock")
        spans[kind].append(stamp-cursor)
        cursor = stamp

    for j in range(capacity):
        advance("submit",events[j][3])
    for j,row in enumerate(events):
        advance("wait",row[4])
        advance("hash",row[5])
        advance("decode",row[6])
        gaps.append(cursor-last)
        last = cursor
        if j+capacity < N:
            advance("submit",events[j+capacity][3])
    advance("drain",seconds)
    result = {k:math.fsum(v) for k,v in spans.items()}
    check(math.isclose(math.fsum(result.values()),seconds,rel_tol=1e-12), "Clock does not telescope")
    return result,gaps


def timing(row, mode, lane, expected):
    check(type(row) is dict and row.keys() == {"lane","clear","seconds","events","checked","verification",
          "before","after"} and type(row["lane"]) is type(lane) and row["lane"] == lane
          and seal.encode(row["checked"]) == seal.encode(expected)
          and all(seal.positive(row[k]) for k in ("clear","seconds","verification")),
          "Unexpected arm, output or duration")
    before, after = row["before"],row["after"]
    for m in (before,after):
        old.memory(m,streams.floor(lane is None))
    check(all(before[k] == before["peak_"+k] <= after["peak_"+k] for k in ("allocated","reserved")),
          "Peaks do not cover the pass")
    result, gaps = timeline(row["events"],mode,lane,row["seconds"])
    return dict(result,**{k:row[k] for k in ("seconds","clear","verification")}),gaps


def engine(doc, pair, position, mode, lock, gold, expected):
    inherited = dict(source=BASE, plan=streams.PLAN, inherited=old.RUNNER)
    header = dict(old.fixed(lock,gold), version="ring87-v1", source=RUNNER, plan=PLAN, base=BASE,
                  inherited=inherited, mode=mode, pair=pair, position=position)
    check(type(doc) is dict and doc.keys() == header.keys() | {"started","finished","load_seconds","load_memory",
          "decoder_seconds","setup","eager","capture","warmup","trials","final_memory"}
          and seal.encode({k:doc[k] for k in header}) == seal.encode(header), "Wrong process or workload")
    setup, capture = doc["setup"], doc["capture"]
    check(type(setup) is type(capture) is dict and setup.keys() == {"seconds","memory","sizes"}
          and capture.keys() == setup.keys() | {"shapes"}
          and seal.encode([setup["sizes"],capture["sizes"],capture["shapes"]])
          == seal.encode([sizes(mode,False),sizes(mode,True),streams.SHAPES]), "Wrong staging or graph inventory")
    prep = dict(load=doc["load_seconds"],decoder=doc["decoder_seconds"],
                setup=setup["seconds"],capture=capture["seconds"])
    check(all(map(seal.positive,prep.values())) and type(doc["eager"]) is type(doc["trials"]) is list
          and len(doc["eager"]) == 2 and len(doc["trials"]) == TRIALS, "Incomplete startup or trials")
    rows = [*doc["eager"],doc["warmup"],*doc["trials"]]
    times, gaps = zip(*(timing(r,mode,i if i < 2 else None,expected) for i,r in enumerate(rows)))
    accounted = math.fsum([*prep.values(), *(t[k] for t in times for k in ("clear","seconds","verification"))])
    elapsed = (old.clock(doc["finished"])-old.clock(doc["started"])).total_seconds()
    check(0 < elapsed and accounted <= elapsed+.002, "Processes with impossible durations")
    old.memory(doc["load_memory"],old.MODEL_BYTES)
    old.memory(setup["memory"],streams.floor(False))
    for m in (capture["memory"],doc["final_memory"]):
        old.memory(m,streams.floor(True))
    records = [doc["load_memory"],setup["memory"],*(r[k] for r in rows[:2] for k in ("before","after")),
               capture["memory"],*(r[k] for r in rows[2:] for k in ("before","after")),doc["final_memory"]]
    check(len({m["device_bytes"] for m in records}) == 1
          and all(a["process_peak_rss"] <= b["process_peak_rss"] for a,b in zip(records,records[1:]))
          and all(records[-2][k] <= records[-1][k] for k in ("peak_allocated","peak_reserved")),
          "Contradictory memory samples")
    run = dict(pair=pair,position=position,mode=mode,elapsed_seconds=elapsed,accounted_seconds=accounted,
               preparation_seconds=prep,eager=list(times[:2]),warmup=times[2],trials=list(times[3:]),
               median_seconds=median(r["seconds"] for r in times[3:]),memory=old.resources(records))
    measured = [r[k] for r in rows[3:] for k in ("before","after")]
    return run, [g for group in gaps[3:] for g in group], records, measured


def decision(full, four, free):
    check(type(free) is int and free >= 0 and len(full) == len(four) == 8
          and all(map(seal.positive,[*full,*four])), "Missing paired observations")
    ratios = [Fraction(a)/Fraction(b) for a,b in zip(full,four,strict=True)]
    speed = median(ratios)
    by_order = {mode+"_first":median(ratios[i::2]) for i,mode in enumerate(ARMS)}
    saved = 1 - Fraction(payload("four"),payload("full"))
    timing_ok = min(speed,*by_order.values()) >= Fraction(19,20)
    space_ok, memory_ok = saved >= Fraction(7,10), free >= streams.MIN_FREE
    return dict(ratios=list(map(float,ratios)), median_ratio=float(speed), wins=sum(x>1 for x in ratios),
                order_medians={k:float(x) for k,x in by_order.items()},
                leave_one_out=[float(median(ratios[:i]+ratios[i+1:])) for i in range(8)],
                payload_saved_fraction=float(saved), timing_pass=timing_ok, payload_pass=space_ok,
                headroom_pass=memory_ok, decision="four" if timing_ok and space_ok and memory_ok else "full")


def cadence(values):
    check(len(values) == 8*TRIALS*N, "Missing completions")
    return dict(median=median(values),p95=sorted(values)[math.ceil(95*len(values)/100)-1])


def sample(raw):
    match = re.fullmatch(rb"([0-9T.+:-]+)\n(GPU-[a-f0-9-]{36})\n([1-9][0-9]*)\n",raw)
    check(match and sha256(match[2]).hexdigest() == DEVICE and int(match[3]) <= TOTAL_MIB,
          "Wrong GPU or host sample")
    stamp = datetime.fromisoformat(match[1].decode())
    check(stamp.tzinfo == timezone.utc and stamp.isoformat(timespec="microseconds").encode() == match[1],
          "Unexpected sample clock")
    return stamp, int(match[3])*2**20


def verify(docs, lock, gold, expected, previous):
    check(len(docs) == len(ORDER) and expected["n"] == len(old.SLOTS) and expected["malformed"] == 0,
          "Incomplete experiment or wrong winner count")
    expected = {k:expected[k] for k in ("triples","raw","logical","malformed","n")}
    records, available, runs = [], [], []
    gaps = {a:[] for a in ARMS}
    steady = {a:[] for a in ARMS}
    for ((pair,position),mode),(doc,start,end,pin) in zip(ORDER,docs,strict=True):
        opening, initial = sample(start)
        closing, final = sample(end)
        check(previous < opening < old.clock(doc["started"]) < old.clock(doc["finished"]) < closing
              and initial >= 43000*2**20, "Out of order processes or insufficient initial headroom")
        run, intervals, readings, trials = engine(doc,pair,position,mode,lock,gold,expected)
        run.update(summary=pin,host_seconds=(closing-opening).total_seconds(),
                   initial_free_bytes=initial,final_free_bytes=final)
        previous = closing
        runs.append(run)
        records.extend(readings)
        available.extend((initial,final))
        gaps[mode].extend(intervals)
        steady[mode].extend(trials)
    check(len({r["device_bytes"] for r in records}) == 1 and records[0]["device_bytes"] <= TOTAL_MIB*2**20,
          "Inconsistent device capacity")
    resources = old.resources(records)
    free = min(resources["observed_min_free_bytes"],min(available))
    resources.update(host_samples=len(available),host_min_free_bytes=min(available),minimum_free_bytes=free)
    measured = {}
    for mode in ARMS:
        group = [r for r in runs if r["mode"] == mode]
        seconds = [r["median_seconds"] for r in group]
        times = [t for r in group for t in r["trials"]]
        measured[mode] = dict(seconds=seconds,lines_per_second=len(old.SLOTS)/median(seconds),
                              cadence_seconds=cadence(gaps[mode]),memory=old.resources(steady[mode]),
                              median_seconds={k:median(t[k] for t in times) for k in times[0]},
                              preparation_seconds={k:median(r["preparation_seconds"][k] for r in group)
                                                   for k in group[0]["preparation_seconds"]},
                              process_peak_rss=max(r["memory"]["process_peak_rss"] for r in group))
    paired = decision(measured["full"]["seconds"],measured["four"]["seconds"],free)
    passes, trials = (3+TRIALS)*len(runs), TRIALS*len(runs)
    traffic = old.sizes(True)
    return dict(measured=measured,paired=paired,runs=runs,memory=resources,checked_passes=passes,
                checked_lines=passes*len(old.SLOTS),checked_fp32_bytes=passes*traffic["pinned_output"],
                measured_passes=trials, measured_lines=trials*len(old.SLOTS),replays=(passes-2*len(runs))*N,
                measured_replays=trials*N,bindings={a:sizes(a,True) for a in ARMS},
                transfers_per_pass=dict(h2d=traffic["pinned_input"],d2h=traffic["pinned_output"]),
                pinned_bytes={a:payload(a) for a in ARMS},checked=expected)


def transfer(root, pin):
    private = anchor.history._private
    private(root,True)
    private(root/"host.sha256")
    check(anchor.history._sha(pin), "Expected host receipt digest")
    raw = anchor.pilot.pinned(root/"host.sha256",pin)
    output = root/"output"
    private(output,True)
    order = [f"pair-{p:02d}-{i}" for (p,i),_ in ORDER]
    check({p.name for p in output.iterdir()} == set(order), "Incorrect process directory list")
    hashes, docs = [], []
    for name in order:
        folder = output/name
        private(folder,True)
        check({p.name for p in folder.iterdir()} == {"run",*FILES[1:]}, "Unexpected process output")
        anchor.history._folder(folder/"run",["summary.json"])
        for filename in FILES:
            path = folder/filename
            private(path)
            check(path.stat().st_nlink == 1,"Linked evidence")
            hashes.append(f"{anchor.digest(path)}  {name}/{filename}\n")
    check(raw == "".join(hashes).encode(), "Host fingerprint or order mismatch")
    for idx,name in enumerate(order):
        folder = output/name
        sha = hashes[idx*len(FILES)][:64]
        doc = seal.document(folder/"run/summary.json",sha)
        device, _, model = (folder/"inventory").read_bytes().partition(b", ")
        check(sha256(device).hexdigest() == DEVICE and model == f"NVIDIA L40S, {TOTAL_MIB}\n".encode(),
              "Unexpected GPU inventory")
        docs.append((doc,(folder/"opening").read_bytes(),(folder/"closing").read_bytes(),sha))
    return docs


def audit(lab, host):
    root = lab/"ring87"
    check(not any((p/".git").exists() for p in (root,*root.resolve().parents)), "Require private lab")
    streams.sources(BASE)
    for path,expected in ((Path(streams.__file__),VERIFIER),(seal.CODE/"bench_ring87.py",RUNNER),
                          (seal.CODE/"RING87.md",PLAN),(root/"bundle.sha256",PACKAGE)):
        check(anchor.digest(path) == expected, "Changed protocol or package")
    docs = transfer(root,host)
    anchor.history._private(root/"gold.json")
    gold = anchor.reference(lab)
    check(seal.encode(gold) == anchor.pilot.pinned(root/"gold.json",old.GOLD),"Changed reference")
    lock = seal.document(lab/"variation61/models.lock",anchor.LOCK)
    results = json.loads(anchor.pilot.pinned(lab/"scores/variation61.json",anchor.RESULTS))
    prior = results["decoders"]["both"]["native"]
    previous = old.clock(prior["start"])+timedelta(seconds=prior["seconds"])
    raw = anchor.pilot.pinned(lab/"variation61/native/both/traces.jsonl",prior["files"]["traces"])
    expected = old.proof(gold,map(json.loads,raw.splitlines()))
    return dict(source=anchor.digest(Path(__file__)),plan=PLAN,runner=RUNNER,package=PACKAGE,
                host=host,gold=old.GOLD,**verify(docs,lock,gold,expected,previous))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("--host",required=True)
    args = cli.parse_args()
    print(json.dumps(audit(args.lab,args.host),allow_nan=False,sort_keys=True))
