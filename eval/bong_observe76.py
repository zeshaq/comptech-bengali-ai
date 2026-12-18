"""Bongabdo CRNN observation and review on one anonymous set of up to 5,000 rows.

python -B eval/bong_observe76.py observer PRIVATE/emit_rows76.py
python -B eval/bong_observe76.py freeze LAB --inputs INPUT_SHA
python -B eval/bong_observe76.py decode LAB --inputs INPUT_SHA --pin EMISSIONS_SHA --workers 4
python -B eval/bong_observe76.py review LAB --inputs INPUT_SHA --pin EMISSIONS_SHA

The private observer differs from the frozen reader only in its maximum
input row count. Keep the compact hand-rows74-blind-v1 hashes.json schema,
numeric width order and unique rasters sorted within each bucket by SHA-256
of the padded bytes. Run each of the three sealed Both readers separately.
No page, layout, linkage or text metadata is an observer input.

Under LAB/bong76 use inputs/, emissions/{tag,tag.hashes}, emissions.lock,
both/{summary.json,traces.jsonl}, and decoded.lock. Each host receipt lists
summary.json, predictions.jsonl, paths.jsonl, then logits_{width}.npy for
present widths in increasing numeric order. The decoded lock is the exact
seal.encode(reviewed(lab, inputs_pin, emissions_pin)) result. Its trace pin
is results["both"]["traces"]. Raw ensemble paths are "beam" and "beam_lm".
As in study 74 all twelve paths survive, including reserved marker IDs.
"""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __package__:
    from . import hand_observe74 as base
else:
    import hand_observe74 as base

check, save, digest, seal = base.check, base.save, base.digest, base.seal
TAGS, WIDTHS, LOCK = base.TAGS, base.WIDTHS, base.LOCK
VERIFIER = "f294bc66d9cc7fbc3256a5969853a39e9ccf5887b587e8b0f31ab8b70d44f031"
OBSERVER = "577f0f5e0f0d8e674d093ea190c605f2653766daf2760f62fa1ec23008fca730"
MAX_ROWS = 5000


def observer_bytes():
    """Derive the separately pinned private entry point without editing the source."""
    check(digest(Path(base.__file__)) == VERIFIER, "Changed study 74 verification code")
    raw = base.pilot.pinned(base.study.CODE/"emit_rows74.py", base.OBSERVER)
    marker = b"MAX_ROWS = 2500\n"
    check(raw.count(marker) == 1, "Unexpected row limit")
    updated = raw.replace(marker, f"MAX_ROWS = {MAX_ROWS}\n".encode())
    check(sha256(updated).hexdigest() == OBSERVER, "Wrong observer derivation")
    return updated


def _private(path):
    base._private(path, True)
    check(not any((p/".git").exists() for p in (path, *path.resolve().parents)), "Keep outside Git")


def observer(path):
    _private(path.parent)
    check(path.name == "emit_rows76.py" and not path.exists() and not path.is_symlink(),
          "Expected a fresh private emit_rows76.py")
    pin = save(path, observer_bytes())
    check(pin == OBSERVER, "Observer write mismatch")
    return pin


def _sizes(raw):
    doc = json.loads(raw, object_pairs_hook=base.pilot.unique)
    check(type(doc) is dict and raw == (json.dumps(doc, sort_keys=True, separators=(",", ":"))+"\n").encode()
          and doc.keys() == {"version", "n", "buckets"} and doc["version"] == "hand-rows74-blind-v1"
          and type(doc["n"]) is int and 1 <= doc["n"] <= MAX_ROWS and type(doc["buckets"]) is list
          and 1 <= len(doc["buckets"]) <= len(WIDTHS), "Unexpected blind receipt")
    sizes = {}
    for row in doc["buckets"]:
        check(type(row) is dict and row.keys() == {"width", "n", "sha256"}
              and type(row["width"]) is int and row["width"] in WIDTHS
              and row["width"] > max(sizes, default=0) and base._sha(row["sha256"])
              and type(row["n"]) is int and 1 <= row["n"] <= MAX_ROWS, "Invalid bucket or hash")
        sizes[row["width"]] = row["n"]
    check(sum(sizes.values()) == doc["n"], "Wrong total")
    return sizes, doc["buckets"]


def counts(lab, inputs_pin):
    """Verify complete anonymous inputs and return the ordered integer width-to-count map."""
    root = lab/"bong76"
    _private(root)
    images = root/"inputs"
    base._private(images, True)
    receipt = images/"hashes.json"
    base._private(receipt)
    check(base._sha(inputs_pin) and receipt.stat().st_size <= 2048, "Invalid input receipt")
    sizes, rows = _sizes(base.pilot.pinned(receipt, inputs_pin))
    base._folder(images, ["hashes.json", *(f"images_{w}.npy" for w in sizes)])
    for row in rows:
        w = row["width"]
        a = base._array(images/f"images_{w}.npy", row["sha256"], (sizes[w], 48, w), "|u1")
        keys = [sha256(img).digest() for img in a]
        check(keys == sorted(set(keys)) and (a[:, :, :8] == 255).all() and (a[:, :, -8:] == 255).all(),
              "Changed raster order, uniqueness or margins")
    return sizes


def _runs(root, inputs_pin, sizes, lock, end):
    """Bind the new observer to the original training seals and measured chronology."""
    base._private(root, True)
    check({p.name for p in root.iterdir()} == set(TAGS) | {t+".hashes" for t in TAGS},
          "Unexpected observer set")
    files = ["summary.json", "predictions.jsonl", "paths.jsonl", *(f"logits_{w}.npy" for w in sizes)]
    runs, tables = {}, []
    for tag in TAGS:
        base._folder(root/tag, files)
        host = root/(tag+".hashes")
        base._private(host)
        sums = base.study.receipt(root, tag, {f: f for f in files})
        check(host.read_bytes() == "".join(f"{sums[k]}  {k}\n" for k in files).encode(),
              "Noncanonical host receipt")
        info = seal.document(root/tag/"summary.json", sums["summary.json"])
        fixed = dict(arm="logical", condition="both", seed=int(tag.split("-")[1]), tag=tag,
                     env=lock["env"], lock=LOCK, pins=lock["models"][tag], inputs=inputs_pin,
                     source=OBSERVER, previous_inputs=lock["inputs"], previous_observer=lock["observer"],
                     loader=lock["loader"], emitter=lock["emitter"], tf32=False, dtype="float32",
                     batch=32, n=sum(sizes.values()), files={k:sums[k] for k in files[1:]})
        check(info.keys() == fixed.keys() | {*base.COSTS, *base.MEMORY, "batches", "malformed", "start"}
              and seal.encode({k: info[k] for k in fixed}) == seal.encode(fixed), "Changed run identity")
        times = base._durations(info, sizes)
        check(type(info["start"]) is str, "Invalid timestamp")
        start = datetime.fromisoformat(info["start"])
        begin = start-timedelta(seconds=math.fsum(times[k] for k in base.COSTS))
        check(start.tzinfo == timezone.utc and start.isoformat() == info["start"] and begin > end,
              "Wrong observation order or overlapping preparations")
        end = start+timedelta(seconds=times["forward"]+times["copy"])
        tables.append(base.inspect(root/tag, info, sizes))
        runs[tag] = dict(summary=sums["summary.json"], host=digest(host), files=info["files"], times=times)
    return runs, tables


def _inventory(lab, inputs_pin):
    observer_bytes()
    sizes = counts(lab, inputs_pin)
    lock, end = base._history(lab)
    runs, tables = _runs(lab/"bong76/emissions", inputs_pin, sizes, lock, end)
    data = dict(source=digest(Path(__file__)), verifier74=VERIFIER, observer74=base.OBSERVER,
                observer=OBSERVER, inputs=inputs_pin, counts={str(w):n for w,n in sizes.items()},
                lock=LOCK, archive=base.ARCHIVE, schedule=list(TAGS), runs=runs,
                prior=base.previous.PRIOR, bounds=base.BOUNDS, portable=base.native.LIBRARY,
                ensemble=base.ensemble.LIBRARY, reference=base.replay.DECODER)
    return data, tables, sizes


def inventory(lab, inputs_pin):
    return _inventory(lab, inputs_pin)[0]


def freeze(lab, inputs_pin):
    return save(lab/"bong76/emissions.lock", seal.encode(inventory(lab, inputs_pin)))


def _sealed(lab, inputs_pin, emissions_pin):
    check(base._sha(emissions_pin), "Expected an emission pin")
    path = lab/"bong76/emissions.lock"
    base._private(path)
    raw = base.pilot.pinned(path, emissions_pin)
    data, tables, sizes = _inventory(lab, inputs_pin)
    check(raw == seal.encode(data), "Changed emission evidence")
    return data, tables, sizes


def _reference(tables, sizes, lm, workers):
    """Stream ordered blocks. The prior is inherited by CPU workers, never sent with each triple."""
    check(type(workers) is int and 1 <= workers <= 8, "Expected one to eight workers")
    with mp.get_context("fork").Pool(workers, initializer=base.old.initialize, initargs=(lm,)) as pool:
        blocks = pool.imap(base.old.batch_reference, base._blocks(tables, sizes), chunksize=1)
        raw = (item for block in blocks for item in block)
        return [dict(bucket=w, slot=i, raw=x) for (w,i), x in zip(base._slots(sizes), raw, strict=True)]


def decode(lab, inputs_pin, emissions_pin, workers=4):
    check(type(workers) is int and 1 <= workers <= 8, "Expected one to eight workers")
    target = lab/"bong76/both"
    check(not target.exists() and not target.is_symlink(), "Expected a fresh output")
    data, tables, sizes = _sealed(lab, inputs_pin, emissions_pin)
    prior = base._prior(lab)
    start = perf_counter()
    rows = _reference(tables, sizes, prior[0], workers)
    tests = base._checks(sizes, workers, perf_counter()-start)
    base._traces(rows, data["runs"], sizes)
    base._crosscheck(rows, tables, sizes, prior, workers, review=False)
    target.mkdir(mode=0o700)
    pin = save(target/"traces.jsonl", base.replay.serialize(rows))
    return save(target/"summary.json", seal.encode(dict(pin=emissions_pin, arm="both", traces=pin,
                checks=tests, n=len(rows), python=sys.version.split()[0], numpy=np.__version__)))


def _readback(folder, emissions_pin, sizes, runs):
    base._folder(folder, ("summary.json", "traces.jsonl"))
    path = folder/"summary.json"
    pin = digest(path)
    info = seal.document(path, pin)
    check(type(info.get("checks")) is dict and {"workers", "reference_seconds"} <= info["checks"].keys()
          and base._sha(info.get("traces")), "Missing CPU checks")
    tests = info["checks"]
    expected = dict(pin=emissions_pin, arm="both", traces=info["traces"], n=sum(sizes.values()),
                    checks=base._checks(sizes, tests["workers"], tests["reference_seconds"]),
                    python=sys.version.split()[0], numpy=np.__version__)
    check(seal.encode(info) == seal.encode(expected), "Changed CPU evidence")
    rows = base._rows(folder/"traces.jsonl", info["traces"], info["n"])
    base._traces(rows, runs, sizes)
    return dict(summary=pin, **info), rows


def reviewed(lab, inputs_pin, emissions_pin):
    """Replay portable and wide paths plus both native weighted ensemble checks."""
    data, tables, sizes = _sealed(lab, inputs_pin, emissions_pin)
    record, rows = _readback(lab/"bong76/both", emissions_pin, sizes, data["runs"])
    base._crosscheck(rows, tables, sizes, base._prior(lab), record["checks"]["workers"], review=True)
    return dict(evidence=data, emissions=emissions_pin, results={"both": record})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("observer", "freeze", "decode", "review"))
    parser.add_argument("path", type=Path, help="fresh emit_rows76.py for observer, lab root otherwise")
    parser.add_argument("--inputs")
    parser.add_argument("--pin")
    parser.add_argument("--workers", type=int, choices=range(1, 9))
    args = parser.parse_args()
    check((args.action == "observer") == (args.inputs is None)
          and (args.action in ("decode", "review")) == (args.pin is not None)
          and (args.workers is None or args.action == "decode"), "Unexpected arguments")
    if args.action == "observer":
        print(observer(args.path))
    elif args.action == "freeze":
        print(freeze(args.path, args.inputs))
    elif args.action == "decode":
        print(decode(args.path, args.inputs, args.pin, args.workers or 4))
    else:
        result = reviewed(args.path, args.inputs, args.pin)
        print(save(args.path/"bong76/decoded.lock", seal.encode(result)))
