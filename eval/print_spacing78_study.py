"""Bind a predeclared scoring program to the four fits and three blind observation receipts."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

if __package__:
    from . import print_spacing78_metrics as measures
else:
    import print_spacing78_metrics as measures
import spacing78_lock as lock
import spacing59_lock as old

check, digest = lock.require, lock.digest
FILES = ("summary.json", *(k+".jsonl" for k in lock.METHODS))


def sources():
    here = Path(__file__).resolve().parent
    names = ("print_spacing78_study", "print_spacing78_metrics", "print_panel78",
             "print_spacing59_metrics", "print_tracking_metrics", "print_tracking_geometry", "printed_evidence")
    check(all((here/(name+".py")).resolve() == Path(sys.modules[key].__file__).resolve()
              for name in names[1:] for key in (name, "eval."+name) if key in sys.modules),
          "Imported a different evaluator")
    return {name+".py":digest(here/(name+".py")) for name in names}


def source_pin():
    return sha256(lock.dump(sources())).hexdigest()


def runtime(info, seal, seed, after, pin):
    expected = dict(seed=seed, lock=pin, scripts=seal["sources"], gpu=seal["gpu"], gaps=lock.GAPS,
                    torch="2.8.0+cu128", cuda="12.8", benchmark=False, tf32=False, conv_tf32=True)
    check(type(info) is dict and
          info.keys() == {*expected, "timestamp", "peak_allocated_mib", "peak_reserved_mib", "receipts", "batch_seconds"}
          and all(lock.dump(info[k]) == lock.dump(v) for k,v in expected.items()), "Unexpected runtime record")
    stamp, times = lock.start(info), info["batch_seconds"]
    allocated, reserved = info["peak_allocated_mib"], info["peak_reserved_mib"]
    check(stamp > after and type(times) is list and len(times) == lock.COUNT//32
          and all(map(lock.positive, times)) and lock.positive(allocated) and lock.positive(reserved)
          and allocated <= reserved and type(info["receipts"]) is dict
          and info["receipts"].keys() == set(lock.METHODS), "Invalid plan or missing batch")
    return stamp + math.fsum(times)


def verify_row(path, row, layouts, arm):
    check(row.keys() == {"sha256","n","geometry","regions"} and row["sha256"] == digest(path)
          and type(row["n"]) is type(row["regions"]) is int and row["n"] == lock.COUNT
          and re.fullmatch("[0-9a-f]{64}", row["geometry"])
          and layouts.setdefault(arm,row["geometry"]) == row["geometry"], "Observation or cut drift")
    n, regions = 0, 0
    with path.open("rb") as f:
        for line in f:
            n += 1
            regions += len(json.loads(line)["words"])
    check(n == row["n"] and regions == row["regions"], "Missing words or bands")


def verify(lab, pin, host):
    root = lab/"spacing78"
    seal = lock.local(lab)
    body = lock.dump(seal)
    check(sha256(body).hexdigest() == pin and not (root/"models.lock").is_symlink()
          and (root/"models.lock").read_bytes() == body and measures.ARMS == lock.METHODS
          and measures.SEEDS == lock.SEEDS and measures.GAPS == lock.GAPS
          and len(set(host)) == len(host) == len(lock.SEEDS), "Changed method or lock")
    check(lock.dump(old.local(lab)) == (lab/"spacing59.lock").read_bytes()
          and lock.dump(old.prior.local(lab)) == (lab/"track52.lock").read_bytes(), "Changed historical controls")
    train = lab/"spacing59-train/train"
    meta = train/"hashes.json"
    check(digest(meta) == old.ORDINARY and all(digest(train/k) == v for k,v in json.loads(
        meta.read_bytes())["arrays"].items()), "Training input mismatch")
    check(digest(lab/"panel78-dev/inputs/manifest.jsonl") == lock.INPUT, "Changed blind manifest")
    fits = {}
    for arm in lock.METHODS:
        doc = json.loads((root/"fit"/arm/"training.json").read_bytes())
        fits[arm] = {k:doc[k] for k in ("timestamp", "encode_seconds", "training_seconds", "elapsed",
                     "peak_allocated_mib", "peak_reserved_mib", "metrics", "bce_losses", "final")}
    end = max(lock.start(t)+t["elapsed"] for t in fits.values())
    paths, pins = ({m:{} for m in lock.METHODS} for _ in range(2))
    hardware, layouts = {}, {}
    for s,h in zip(lock.SEEDS,host,strict=True):
        directory = root/"reads"/str(s)
        receipt = directory.with_suffix(".hashes")
        check(not receipt.is_symlink() and digest(receipt) == h and lock.record(directory,FILES) == receipt.read_bytes()
              and {p.name for p in directory.iterdir()} == set(FILES), "Broken blind transfer")
        raw = (directory/"summary.json").read_bytes()
        report = json.loads(raw)
        check(lock.dump(report) == raw, "Noncanonical observation summary")
        end = runtime(report,seal,s,end,pin)
        for key,r in report["receipts"].items():
            path = directory/(key+".jsonl")
            verify_row(path,r,layouts,key)
            paths[key][s], pins[key][s] = path,r["sha256"]
        hardware[s] = {k:v for k,v in report.items() if k not in ("scripts","gpu")}
    return paths,pins,fits,hardware


def score(lab, pin, host, source):
    check(source_pin() == source and not any((p/".git").exists() for p in (lab,*lab.resolve().parents)),
          "Use frozen code and a private lab")
    paths,pins,fits,hardware = verify(lab,pin,host)
    measured = measures.score(lab/"panel78-dev",paths,pins)
    check(source_pin() == source, "Source changed during evaluation")
    return dict(measured, sources_sha256=sources(), source_pin=source, lock=pin,
                host=dict(zip(lock.SEEDS,host,strict=True)), fits=fits, runtime=hardware)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--lock", required=True)
    cli.add_argument("--host", nargs=3, required=True)
    cli.add_argument("--source", required=True)
    args = cli.parse_args()
    print(json.dumps(score(args.lab,args.lock,args.host,args.source),allow_nan=False,sort_keys=True))
