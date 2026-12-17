"""Verify data and all six final typography fits before observing any evaluation image."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1]/"finetune"/"printed_words"
sys.path.insert(0, str(SRC))
import read_alpha as previous
import read_type63 as runs
from ink import require, digest

EXTRA = "9be9fb5727995d5c09389270f9a79a7480b3c00fbfed067227feed6b21d314f0"
TRAIN = "697f17e1c6045aefe41ef47c11f6b8afe320ebdb1fb5e1362ac3180f50e95076"
SOURCE = "cbbdc2344416e826751801397178cd3f5513c077e2a4300aadf87a672cd07f96"
WEIGHTS = "e9b35bae27016ddc83fee944322ac7110bfe5bfc37cde01d7fa15d327cbe5043"
# The same optimizer and augmentation streams as the archived study 54 fits.
STREAMS = {
    1217: ("d5447df45dcf840c1703156998cfa86bcb508f97e5ae89711bd33e0900562039",
           "fd91ff3edb7715b67d07fd1cd31d65e9ac454c46121d6b1c5f6c5060848f2789"),
    1218: ("37bbddb1f230fcb82d29cb1a99b192395e96e7d08be94fd30a695b273ca023e5",
           "80d71f5b646bc2d46d9918c14850f4944baa891beb82842e1946777a5808371f"),
    1219: ("219a1ee5a2d272196bab08a5dabd27bf367ff9baec7f3bc5df04a86b2ea20219",
           "d0083d762cf616c8937a0795a91507c0b4e79482517806982e66f5d60c78ee91"),
}
DETAILS = {"weight_sha256", "recognition", "order_sha256", "rng_sha256", "fit_seconds",
           "reader_sha256", "model_sha256", "total_seconds", "latin_count", "boundaries",
           "peak_allocated_mib", "peak_reserved_mib"}


def pinned(path, pin):
    require(path.is_file() and not path.is_symlink() and digest(path) == pin, "Changed file "+path.name)
    return path.read_bytes()


def raw(path):
    require(not path.is_symlink() and path.is_file(), "Expected regular input")
    data = path.read_bytes()
    value = json.loads(data, object_pairs_hook=runs.observer.unique)
    require(data == runs.encoded(value), "Noncanonical fit receipt")
    return value


def inputs(lab):
    path = lab/"type63b-train"
    meta = json.loads(pinned(path/"summary.json", EXTRA))
    for name, h in {**meta["files"], **{k+".sha256": v for k, v in meta["lists"].items()}}.items():
        require(not (path/name).is_symlink() and digest(path/name) == h, "Changed supplemental inventory")
    code = lab/"type63b"/"type63b-fit-src"
    names = pinned(code/"hashes", SOURCE).decode("ascii").splitlines()
    scripts = {}
    for row in names:
        h, k = row.split("  ")
        require(Path(k).name == k and not (SRC/k).is_symlink()
                and digest(SRC/k) == h == digest(code/k), "Mismatched training script")
        if not k.startswith("test_"):
            scripts[k] = h
    require(scripts["train_alpha.py"] == runs.ALPHA and scripts["train_type63.py"] == TRAIN
            and scripts["train_retention.py"] == runs.old.TRAIN, "Unrecognized trainer")
    return meta, scripts


def verify(tag, meta, scripts, config, fit, hashes):
    arm, s = tag.split("-")
    seed = int(s)
    stage = sha256((previous.REPLAY+"/"+EXTRA+"/"+arm).encode()).hexdigest()
    want = dict(previous.EXPECTED, arm=arm, seed=seed, supplement=EXTRA, pair_order=meta["order_sha256"],
                stage=stage, scripts=scripts, cudnn=91002, alphabet=meta["alphabet"], weight_sha256=WEIGHTS,
                rng_sha256=STREAMS[seed][0], order_sha256=STREAMS[seed][1], model_sha256=hashes[runs.FILES[0]])
    require(set(fit) == set(want) | DETAILS | {"timestamp", "staging_seconds"}
            and set(config) == set(fit)-DETAILS and fit["initial"] != fit["reader_sha256"]
            and all(runs.encoded(fit[k]) == runs.encoded(v) for k, v in want.items())
            and all(runs.encoded(fit[k]) == runs.encoded(v) for k, v in config.items()), "Fit recipe mismatch")
    epochs = fit["recognition"]
    require(len(epochs) == 6 and all(
        ep["epoch"] == i and ep["steps"] == 448*i and ep["loss"] > 0 and ep["unweighted_ctc"] > 0
        and ep["seconds"] > 0 and math.isclose(ep["words_per_second"]*ep["seconds"], 86016)
        for i, ep in enumerate(epochs, 1)), "Incomplete fitting")
    require(0 < fit["peak_allocated_mib"] <= fit["peak_reserved_mib"]
            and sum(e["seconds"] for e in epochs) <= fit["fit_seconds"]
            and 0 < fit["staging_seconds"] <= fit["total_seconds"]-fit["fit_seconds"],
            "Inconsistent cost")
    stamp = datetime.fromisoformat(fit["timestamp"])
    require(stamp.utcoffset() is not None and not stamp.utcoffset(), "Expected UTC")
    return stamp.timestamp()


def pack(lab):
    root = lab/"type63b"
    meta, scripts = inputs(lab)
    states, rows = {}, {}
    end = 0
    for tag in runs.FITS:
        folder = root/tag
        states[tag] = hashes = runs.old.bundle(folder)
        receipt = root/(tag+".hashes")
        require(not receipt.is_symlink() and receipt.read_bytes() == "".join(
            f"{hashes[k]}  {k}\n" for k in runs.FILES).encode(), "Host transfer mismatch")
        cfg, fit = (raw(folder/k) for k in ("config.json", "training.json"))
        start = verify(tag, meta, scripts, cfg, fit, hashes)
        require(start > end, "Overlapping or reversed fits")
        end = start+fit["fit_seconds"]
        rows[tag] = fit
    require(len({s[runs.FILES[0]] for s in states.values()}) == 6
            and len({r["reader_sha256"] for r in rows.values()}) == 6, "Duplicate checkpoint")
    return dict(states=states, sources=runs.sources(), trainer=TRAIN, inputs=runs.SPLITS,
                schedule=runs.FITS, supplement=EXTRA, seal=digest(Path(__file__))), rows


def seal(lab):
    target = lab/"type63b"/"models.lock"
    runs.old.fresh(target)
    lock, _ = pack(lab)
    with target.open("xb") as f:
        f.write(runs.encoded(lock))
    pin = digest(target)
    for tag in runs.FITS:
        runs.verify(target, pin, tag, target.parent/tag)
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    print(seal(cli.parse_args().lab))
