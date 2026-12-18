"""Replay every blind partition and margin before scoring a study 89 result."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

if __package__:
    from . import print_partition89_metrics as measures
else:
    import print_partition89_metrics as measures
import partition89_decode as exact
import partition89_lock as lock
import spacing59_lock as old

check,digest,dump = lock.require,lock.digest,lock.dump


def sources():
    here = Path(__file__).resolve().parent
    names = ("print_partition89_study","print_partition89_metrics","print_panel89","print_panel78",
             "print_spacing78_metrics","print_spacing59_metrics","print_tracking_metrics",
             "print_tracking_geometry","printed_evidence")
    check(all((here/(name+".py")).resolve() == Path(sys.modules[key].__file__).resolve()
              for name in names[1:] for key in (name,"eval."+name) if key in sys.modules),
          "Imported a different evaluator")
    return {name+".py":digest(here/(name+".py")) for name in names}


def source_pin():
    return sha256(dump(sources())).hexdigest()


def runtime(info, seal, seed, after, pin):
    expected = dict(seed=seed,lock=pin,scripts=seal["sources"],gpu=seal["gpu"],gaps=lock.GAPS,
                    torch="2.8.0+cu128",cuda="12.8",benchmark=False,tf32=False,conv_tf32=True)
    check(type(info) is dict and info.keys() == {*expected,"timestamp","peak_allocated_mib",
          "peak_reserved_mib","receipts","batch_seconds","positions"}
          and all(dump(info[k]) == dump(v) for k,v in expected.items()),"Unexpected runtime record")
    stamp,times = lock.old.start(info),info["batch_seconds"]
    allocated,reserved = info["peak_allocated_mib"],info["peak_reserved_mib"]
    check(stamp > after and type(times) is list and len(times) == lock.COUNT//32
          and all(map(lock.old.positive,times)) and lock.old.positive(allocated) and lock.old.positive(reserved)
          and allocated <= reserved and type(info["receipts"]) is dict
          and info["receipts"].keys() == set(lock.METHODS)
          and re.fullmatch("[0-9a-f]{64}",info["positions"]),"Invalid plan or missing batch")
    return stamp+math.fsum(times)


def decision(arm, n, row):
    """Demand the exact evidence sent by the observer, including types and signed zeroes."""
    check(arm in lock.METHODS and type(row) is dict and type(row.get("logits")) is list
          and len(row["logits"]) == n,"Wrong decision inventory")
    logits = row["logits"]
    for value in logits:
        exact.units(value)
    if arm == "joint":
        arcs = row.get("spans")
        check(type(arcs) is list and all(type(values) is list for values in arcs),"Expected span rows")
        expected = dict(logits=logits,spans=arcs,**exact.decode(logits,arcs))
    else:
        expected = dict(logits=logits)
        scores = logits
        if arm == "unary":
            terms = row.get("residual")
            check(type(terms) is list and len(terms) == n,"Missing local residuals")
            for value in terms:
                exact.units(value)
            scores = [exact.F32.unpack(exact.F32.pack(a+b))[0] for a,b in zip(logits,terms,strict=True)]
            expected["residual"] = terms
        expected.update(cuts=[s >= 0 for s in scores],margins=scores,tied=0. in scores)
    check(dump(expected) == dump(row),"Wrong cut, score, tie or margin")
    return expected["cuts"]


def replay(inputs, evidence, paths):
    """Read only anonymous images, retained model scores and predictions. Never reconstruct cuts from text."""
    items = measures.ink.manifest(inputs,lock.INPUT)
    check(len(items) == lock.COUNT and paths.keys() == set(lock.METHODS),"Incomplete blind panel")
    totals = {m:Counter() for m in lock.METHODS}
    with ExitStack() as stack:
        proof = stack.enter_context(evidence.open("rb"))
        streams = {m:stack.enter_context(path.open("rb")) for m,path in paths.items()}
        for item,raw in zip(items,proof,strict=True):
            line = measures.m.robust_ink.RobustLine.observe(measures.ink.load_image(inputs,item))
            parts = json.loads(raw)["methods"]
            check(type(parts) is dict and parts.keys() == set(lock.METHODS)
                  and dump(dict(id=item["id"],extent=line.extent,gaps=line.gaps,methods=parts)) == raw,
                  "Different geometry, manifest order or score encoding")
            for arm,r in parts.items():
                cuts = decision(arm,len(line.gaps),r)
                boxes = line.regions(cuts)
                words = measures.m.decode(streams[arm].readline(),item)
                check([w["box"] for w in words] == boxes,"Stored boxes do not implement the recorded path")
                margins = r["margins"]
                totals[arm].update(bands=1,gaps=len(cuts),regions=len(words),cuts=sum(cuts),
                                   ties=int(r["tied"]),zero_margins=margins.count(0.),
                                   omitted_ties=sum(v == 0 and not c for v,c in zip(margins,cuts,strict=True)))
        check(not any(f.read(1) for f in streams.values())
              and all(r["gaps"] == lock.GAPS for r in totals.values()),"Extra outputs or missing gaps")
    return totals


def history(lab):
    for path,f in [("spacing78/models.lock",lock.old.local),("spacing59.lock",old.local),
                   ("track52.lock",old.prior.local)]:
        check(dump(f(lab)) == (lab/path).read_bytes(),"Changed historical controls")
    train = lab/"spacing59-train/train"
    meta = train/"hashes.json"
    check(digest(meta) == old.ORDINARY and all(digest(train/k) == v for k,v in json.loads(
        meta.read_bytes())["arrays"].items()),"Training input mismatch")


def verify(lab, pin, host):
    root = lab/"partition89"
    seal = lock.local(lab)
    check(lock.document(root/"models.lock",pin) == seal and sha256(dump(seal)).hexdigest() == pin
          and measures.ARMS == lock.METHODS and measures.SEEDS == lock.SEEDS and measures.GAPS == lock.GAPS
          and len(set(host)) == len(host) == len(lock.SEEDS),"Changed method or lock")
    history(lab)
    fits = {}
    for arm in lock.METHODS:
        path = (lab/"spacing78" if arm == "varied" else root)/"fit"/arm/"training.json"
        doc = json.loads(path.read_bytes())
        fits[arm] = {k:doc[k] for k in ("timestamp","encode_seconds","training_seconds","elapsed",
                     "peak_allocated_mib","peak_reserved_mib","metrics","final")}
    end = max(lock.old.start(t)+t["elapsed"] for t in fits.values())
    paths,pins = ({m:{} for m in lock.METHODS} for _ in range(2))
    hardware = {}
    for seed,h in zip(lock.SEEDS,host,strict=True):
        directory = root/"reads"/str(seed)
        receipt = directory.with_suffix(".hashes")
        check(not receipt.is_symlink() and digest(receipt) == h
              and lock.record(directory,lock.OUTPUTS) == receipt.read_bytes()
              and {p.name for p in directory.iterdir()} == set(lock.OUTPUTS),"Broken blind transfer")
        path = directory/"summary.json"
        report = lock.document(path,digest(path))
        end = runtime(report,seal,seed,end,pin)
        evidence = directory/"positions.jsonl"
        check(digest(evidence) == report["positions"],"Missing position evidence")
        if seed == lock.SEEDS[0]:
            totals = replay(lab/"panel89-dev/inputs",evidence,
                            {k:directory/(k+".jsonl") for k in lock.METHODS})
            original = report["positions"]
        check(report["positions"] == original,"Decision evidence differs across readers")
        for k,row in report["receipts"].items():
            path = directory/(k+".jsonl")
            check(dump(row) == dump(dict(sha256=digest(path),n=lock.COUNT,regions=totals[k]["regions"])),
                  "Incomplete or changed observation")
            paths[k][seed],pins[k][seed] = path,row["sha256"]
        hardware[seed] = {k:v for k,v in report.items() if k not in ("scripts","gpu")}
    # The metric implementation checks each reader's input alignment and
    # requires exactly the first reader's boxes on every line.
    return paths,pins,fits,hardware,totals


def score(lab, pin, host, source):
    check(source_pin() == source and lab.resolve() == lab.absolute() and
          not any((p/".git").exists() for p in (lab,*lab.resolve().parents)),"Expected frozen code and private lab")
    paths,pins,fits,hardware,totals = verify(lab,pin,host)
    measured = measures.score(lab/"panel89-dev",measures.PACK,paths,pins)
    check(source_pin() == source,"Source changed during evaluation")
    return dict(measured,sources_sha256=sources(),source_pin=source,lock=pin,partitions=totals,
                host=dict(zip(lock.SEEDS,host,strict=True)),fits=fits,runtime=hardware)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("--lock",required=True)
    cli.add_argument("--host",nargs=3,required=True)
    cli.add_argument("--source",required=True)
    args = cli.parse_args()
    print(json.dumps(score(args.lab,args.lock,args.host,args.source),allow_nan=False,sort_keys=True))
