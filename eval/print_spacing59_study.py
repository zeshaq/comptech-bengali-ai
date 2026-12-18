"""Authenticate fitted heads and all nine blind observation sets before measuring spacing effects."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
from pathlib import Path

if __package__:
    from . import print_spacing59_metrics as measures
else:
    import print_spacing59_metrics as measures
import spacing59_lock as lock

PIN = "faef16a1cbd917ee3fa3a939a206499f357bbd499b77bef8ec2baf8199dfb487"
HOST = {
    1217: "90a89fc5f2b490f5076004226df9821021b48c4cbdde3871eb1345081704954e",
    1218: "a6ae7685fe1fecd137d838860c37915ab2544f30125eec01d25597ce97bd7361",
    1219: "98b7ff7644f945362e9b851ac77056c5924e7c2a5d3b777792858801cfdf4942",
}
check, digest = lock.require, lock.digest


def utc(raw):
    check(type(raw) is str, "Missing UTC timestamp")
    stamp = datetime.fromisoformat(raw)
    check(stamp.utcoffset() == timedelta(0), "Expected UTC timestamp")
    return stamp.timestamp()


def runtime(info, seal, seed, after):
    expected = dict(seed=seed, lock=PIN, scripts=seal["sources"], gpu=seal["gpu"], gaps=lock.GAPS,
                    torch="2.8.0+cu128", cuda="12.8", benchmark=False, tf32=False, conv_tf32=True)
    check(type(info) is dict and
          info.keys() == {*expected, "timestamp", "peak_allocated_mib", "peak_reserved_mib", "receipts", "batch_seconds"}
          and all(lock.dump(info[k]) == lock.dump(v) for k, v in expected.items()), "Unexpected runtime record")
    stamp, times = utc(info["timestamp"]), info["batch_seconds"]
    allocated, reserved = info["peak_allocated_mib"], info["peak_reserved_mib"]
    check(stamp > after and type(times) is list and len(times) == 168
          and all(type(t) is float and 0 < t < math.inf for t in times)
          and type(allocated) is type(reserved) is float and 0 < allocated <= reserved < math.inf
          and type(info["receipts"]) is dict
          and info["receipts"].keys() == set(lock.METHODS), "Invalid plan or missing batch")
    return stamp + math.fsum(times)


def verify(lab):
    seal = lock.local(lab)
    body = lock.dump(seal)
    check(sha256(body).hexdigest() == PIN and (lab/"spacing59.lock").read_bytes() == body
          and measures.ARMS == lock.METHODS and measures.SEEDS == lock.SEEDS
          and tuple(HOST) == lock.SEEDS, "Changed method, readers, inputs or sources")
    check(lock.prior.dump(lock.prior.local(lab)) == (lab/"track52.lock").read_bytes(), "Changed control history")
    train = lab/"spacing59-train/train"
    meta = train/"hashes.json"
    check(digest(meta) == lock.ORDINARY and all(digest(train/k) == v for k,v in json.loads(
        meta.read_bytes())["arrays"].items()), "Training input mismatch")
    fit_stats = {}
    for arm in lock.FITS:
        doc = json.loads((lab/"results"/("spacing59-"+arm)/"training.json").read_bytes())
        fit_stats[arm] = {k:doc[k] for k in ("timestamp", "encode_seconds", "training_seconds", "elapsed",
                          "peak_allocated_mib", "peak_reserved_mib", "metrics", "evidence", "final")}
    end = max(utc(t["timestamp"])+t["elapsed"] for t in fit_stats.values())
    files = ["summary.json", *(k+".jsonl" for k in lock.METHODS)]
    paths, pins = ({m:{} for m in lock.METHODS} for _ in range(2))
    hardware, layouts = {}, {}
    for s,h in HOST.items():
        directory = lab/"spacing59/reads"/str(s)
        receipt = directory.with_suffix(".hashes")
        check(not receipt.is_symlink() and digest(receipt) == h and lock.record(directory,files) == receipt.read_bytes()
              and {p.name for p in directory.iterdir()} == set(files), "Broken blind transfer")
        report = json.loads((directory/"summary.json").read_bytes())
        end = runtime(report,seal,s,end)
        for key,r in report["receipts"].items():
            path = directory/(key+".jsonl")
            rows = path.read_bytes().splitlines()
            check(r["sha256"] == digest(path) and len(rows) == r["n"] == lock.COUNT
                  and sum(len(json.loads(x)["words"]) for x in rows) == r["regions"]
                  and layouts.setdefault(key,r["geometry"]) == r["geometry"], "Observation or cut drift")
            paths[key][s], pins[key][s] = path,r["sha256"]
        hardware[s] = {k:v for k,v in report.items() if k not in ("scripts","gpu")}
    return paths,pins,fit_stats,hardware


def score(lab):
    paths,pins,fits,hardware = verify(lab)
    measured = measures.score(lab/"spacing59-dev",measures.PACK,paths,pins=pins)
    versions = {p.name:digest(p) for p in map(Path,(__file__, measures.__file__, measures.m.__file__))}
    return dict(measured, sources_sha256=versions, lock=PIN, host=HOST, fits=fits, runtime=hardware)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    print(json.dumps(score(cli.parse_args().lab),allow_nan=False,sort_keys=True))
