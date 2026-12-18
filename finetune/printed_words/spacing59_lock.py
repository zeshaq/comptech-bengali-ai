"""Bind the two spacing fits, previous Expanded state, three readers and blind band inventory."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import tracking_lock as prior
from tracking_lock import SEEDS, digest, dump, require, record, FILES

HISTORY = "398b011d3f949c2bb52c8bd5584c3de0ff4f00e92c5f890e5fb991f02db177d5"
INPUT = "4865541d0deac1765224ae4d899d31a4f6eb13a17220f0d0ca3bdb299e10c506"
ORDINARY = "4f62c8415eb69be8d072eb36e420642abca29b22dd91392a5b82a7446de29456"
TRAINER = "8c5de30387fba90b87f38def3a4628a78fa551ee111f5daf0255edf2bd478010"
COUNT, GAPS = 5376, 103830
FITS = dict(control="4dc018c0a26bd3ef6373e508a88f98f0c547666325d5c91f0803733fcb455104",
            varied="53db9eedde7f15dda80f001409724c1f9cd221fad751e4dd6de8bff24ccdceb2")
METHODS = ("expanded", *FITS)


def paired(left,right):
    def exclude(x, k):
        return {a:b for a,b in x.items() if a != k}
    for k, change in (("config","arm"),("evidence","index"),("metrics","losses")):
        require(exclude(left[k],change) == exclude(right[k],change) and left[k][change] != right[k][change],
                "Different matched settings or no treatment")
    require(left["final"] != right["final"] and
            datetime.fromisoformat(left["timestamp"]).timestamp() + left["training_seconds"]
            < datetime.fromisoformat(right["timestamp"]).timestamp(), "Unexpected model or fit order")


def seal(folders,history):
    require(not history.is_symlink() and digest(history) == HISTORY and set(folders) == set(METHODS),
            "Wrong historical roster")
    archive = json.loads(history.read_bytes())
    sources = dict(archive["sources"])
    sources["train_spacing59.py"] = TRAINER
    for name in ("read_spacing59.py","spacing59_lock.py"):
        sources[name] = digest(Path(__file__).with_name(name))
    require(all(not Path(__file__).with_name(k).is_symlink() and digest(Path(__file__).with_name(k)) == v
                for k,v in sources.items()), "Unpinned source")
    fits,heads = {},{}
    for arm,path in folders.items():
        receipt = sha256(record(path,FILES)).hexdigest()
        require(receipt == (FITS[arm] if arm in FITS else prior.FITS[arm])
                and {p.name for p in path.iterdir()} == set(FILES), "Changed state")
        report = json.loads((path/FILES[0]).read_bytes())
        config, stats = report["config"], report["metrics"]
        require(config == json.loads((path/FILES[1]).read_bytes()) and digest(path/FILES[1]) == report["config_sha256"]
                and digest(path/FILES[2]) == report["weights"] and report["strict"] and config["arm"] == arm
                and config["frozen"] == archive["frozen"] and config["narrow"] == archive["narrow"]
                and all(sources[k] == v for k,v in config["source"].items())
                and sha256(report["gpu"].encode()).hexdigest() == prior.GPU, "Unbound model")
        heads[arm] = dict(receipt=receipt,state=report["final"],weights=report["weights"])
        if arm == "expanded":
            require(heads[arm] == archive["heads"][arm], "Wrong previous state")
            continue
        require(config["ordinary"] == ORDINARY and config["script"] == TRAINER
                and config["history"] == prior.CODE["train_tracking.py"]
                and config["seed"] == 1217 and config["batch"] == 256 and config["trainable"] == 157249
                and stats["steps"] == 4144 and stats["tokens_per_epoch"] == 1319625
                and stats["positives_per_epoch"] == 206336 and len(stats["losses"]) == 14
                and all(0 < v < math.inf for v in stats["losses"])
                and 0 < report["peak_allocated_mib"] <= report["peak_reserved_mib"]
                and 0 < report["training_seconds"] < report["elapsed"], "Unexpected training plan")
        fits[arm] = report
    paired(fits["control"],fits["varied"])
    require(fits["control"]["evidence"]["prior"] == json.loads(
        (folders["expanded"]/FILES[0]).read_bytes())["evidence"], "Changed Expanded replay")
    return dict(archive, sources=sources, history=HISTORY, inputs={"ordinary":INPUT}, sizes={"ordinary":COUNT},
                methods=list(METHODS), heads=heads, gaps=GAPS)


def local(lab):
    folders = {k:lab/"results"/(("track52-" if k == "expanded" else "spacing59-")+k) for k in METHODS}
    for path in folders.values():
        require(record(path,FILES) == (lab/(path.name+".hashes")).read_bytes(), "Changed transfer")
    return seal(folders,lab/"track52.lock")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("lab",type=Path)
    lab = p.parse_args().lab
    body = dump(local(lab))
    out = lab/"spacing59.lock"
    with out.open("xb") as f:
        f.write(body)
    print(digest(out))
