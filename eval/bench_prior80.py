"""CPU startup benchmark. Pin to one core with taskset and use the study 77 Python environment."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import gc
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from . import combined77_anchor as anchor
import weights80 as new

check,cpu,old = anchor.check,anchor.cpu,anchor.old
PLAN = "2903d35868ab0a574f9560fba9cb071c01b6ed1565581bba0e6bb339b3518b50"
LOADER = "d007a37cf808b5b27d1587810ba117293d686ff65bf07c633fbea7e36b16c01f"
GOLD = "ba4a1d1f1215aedc619a3faf08ec5a4a7f7b1f1b7350535f95f3e503e4ee21d7"
METHODS = ("build","load")


def identity():
    cpus = sorted(os.sched_getaffinity(0))
    check(len(cpus)==1 and anchor.digest(anchor.CODE/"PRIOR80.md")==PLAN and
          anchor.digest(Path(new.__file__))==LOADER and anchor.digest(Path(cpu.__file__))==
          anchor.PINS["decoder77.py"] and new.old is cpu and new.search is anchor.history.ensemble,
          "Unexpected affinity or code")
    return dict(cpu=cpus[0],sources=cpu.sources(),loader=LOADER,plan=PLAN,gold=GOLD,
                run=anchor.digest(Path(__file__)),numpy=np.__version__,python=sys.version.split()[0])


def build(fit,audit):
    cpu.sources()
    lm = cpu.beam.fit_lm(fit)
    native = cpu.search.Prior(lm)
    cpu.fingerprint(native)
    if audit:
        portable = cpu.search.old.Prior(lm)
        check(portable.hash==native.hash,"Changed prior")
        return lm,portable,native
    return native


def complete(left,right):
    """Compare every FP64 bit, including fallback for all missing initial contexts."""
    a,b = left[0],right[0]
    check(a._table.keys()==b._table.keys() and (a.tokens,a.lines,a.classes)==(b.tokens,b.lines,b.classes),
          "Different history set")
    for key in a._table:
        check(a.weights(key).tobytes()==b.weights(key).tobytes(),"Different reference terms")
    for value in range(1,165):
        key = bytes((value,164,164))
        check(key not in b._table and a.weights(key).tobytes()==b.weights(key).tobytes(),
              "Bad fallback for absent context")
    for index in (1,2):
        check(left[index].fingerprint()==right[index].fingerprint()==cpu.PRIOR,"Different table")
    check(left[2].maxima.tobytes()==right[2].maxima.tobytes(),"Different maxima")
    return dict(suffixes=len(a._table),missing=164,tokens=a.tokens,lines=a.lines)


def decision(times):
    check(len(times)==12 and all(set(t)==set(METHODS) and
          all(type(t[m]) is int and t[m]>0 for m in METHODS) for t in times), "Invalid times")
    factors = [Fraction(t["build"],t["load"]) for t in times]
    wins = sum(x>1 for x in factors)
    speed = median(factors)
    orders = [median(factors[i::2]) for i in range(2)]
    return dict(median_ns={m:median(t[m] for t in times) for m in METHODS},median_ratio=float(speed),
                first=dict(zip(METHODS,map(float,orders),strict=True)),wins=wins,
                saved_ns=median(t["build"]-t["load"] for t in times),
                passed=wins>=10 and min(orders)>1 and speed>=Fraction(6,5))


def compare(fit,path,audit):
    warm,times = {},[]
    for pair in range(-1,12):
        row={}
        for op in METHODS if pair<0 or pair%2==0 else METHODS[::-1]:
            gc.collect()
            tick=perf_counter_ns()
            result = build(fit,audit) if op=="build" else new.load(path,audit=audit)
            row[op]=perf_counter_ns()-tick
            cpu.fingerprint(result[-1] if audit else result)
            if audit:
                check(result[1].fingerprint()==cpu.PRIOR,"Changed portable table")
            del result
        if pair<0:
            warm=row
        else:
            times.append(row)
    return dict(warm=warm,ordered_pairs_ns=[list(t.items()) for t in times],**decision(times))


def decode(lab,path):
    gold=anchor.seal.document(lab/"combined77/gold.json",GOLD)
    evidence=old.evidence(lab,anchor.LOCK,anchor.INPUTS)
    blocks=old.triples(lab,evidence,"both")
    check(old.timing.timing.fingerprint(blocks)==gold["triples"], "Changed anchor blocks")
    table=new.load(path)
    with cpu.search.compiled() as (lib,_):
        paths=[row for x in blocks for row in cpu.cpu.decode(lib,x,table,1)]
    slots=anchor.history._slots(anchor.pilot.BUCKETS)
    rows=[dict(bucket=w,slot=i,raw=dict(beam_lm=p)) for (w,i),p in zip(slots,paths,strict=True)]
    raw=old.timing.timing.pinned_output(paths)
    logical=sha256(old.predictions(rows,"beam_lm")).hexdigest()
    check(len(paths)==702 and raw==gold["raw"] and logical==gold["logical"],"Different decoded path")
    cpu.fingerprint(table)
    return dict(n=len(paths),raw=raw,logical=logical)


def run(lab):
    config=identity()
    now=lambda:datetime.now(timezone.utc).isoformat()
    start=now()
    fit,path=lab/"lines47/fit",lab/"prior80/weights.bin"
    target=lab/"scores/prior80.json"
    check(not os.path.lexists(target),"Fresh results required")
    for d in (lab,fit,path.parent,target.parent):
        new._local(d)
    size=sum((fit/k).stat().st_size for k in ["hashes.json",*(f"{n}_{w}.npy" for n in
             ("lengths","targets") for w in new.beam.FIT)])
    evidence=complete(build(fit,True),new.load(path,audit=True))
    timings={k:compare(fit,path,k=="audit") for k in ("native","audit")}
    proof=decode(lab,path)
    check(identity()==config,"Changed benchmark")
    out=dict(start=start,end=now(),config=config,original_bytes=size,weights_bytes=path.stat().st_size,
             evidence=evidence,timings=timings,decode=proof,prior=cpu.PRIOR,bounds=cpu.BOUNDS)
    return anchor.history.save(target,anchor.seal.encode(out))


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("lab",type=Path)
    print(run(p.parse_args().lab))
