"""Verify anonymous study 79 line observations and replay on CPU using the fixed prior.

python -B eval/hand_margin_observe79.py observer PRIVATE/emit_rows79.py
python -B eval/hand_margin_observe79.py freeze LAB --inputs INPUT_SHA
python -B eval/hand_margin_observe79.py decode LAB --inputs INPUT_SHA --pin EMISSIONS_SHA --workers 4
python -B eval/hand_margin_observe79.py review LAB --inputs INPUT_SHA --pin EMISSIONS_SHA

Only generated emit_rows79.py (one changed constant), its original code
dependencies, the model lock, each selected Both checkpoint and the blind
inputs/ directory are needed for observation. Never transfer layout or
reference files. Return each complete emissions/TAG/ plus TAG.hashes. Each
SHA-256 receipt lists summary.json, predictions.jsonl, paths.jsonl and
logits_{width}.npy in ascending present-width order. Recheck the approved
transfer digests independently.

Use private LAB/margin79 for inputs/, emissions/, emissions.lock,
both/{traces.jsonl,summary.json} and decoded.lock. The final lock equals
seal.encode(reviewed(lab, inputs_pin, emissions_pin)). For both CPU passes
set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1.
No previous line arrays, paths or fitting targets enter this replay.
"""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __package__:
    from . import bong_observe76 as previous
else:
    import bong_observe76 as previous

# Reuse the pinned verifier's CPU import path and the identical decoder classes.
import weights80

base = previous.base
check, save, digest, seal = base.check, base.save, base.digest, base.seal
TAGS, WIDTHS, LOCK = base.TAGS, base.WIDTHS, base.LOCK
_private, _reference, _readback = previous._private, previous._reference, previous._readback
VERIFIER = previous.VERIFIER
VERIFIER76 = "cfa624096555ea19a52e2f954d2654c0e3bc78199499bac1a1373c9cd9a95b2b"
PRIOR_LOADER = "d007a37cf808b5b27d1587810ba117293d686ff65bf07c633fbea7e36b16c01f"
DECODER77 = "89dbe50e8dcaccb9f056496a121799cf5833f828f16da4a35993ae9ba073bb24"
OBSERVER = "bad33a63e042dbe0d577254711ab5e6e1a18cd16571ceef057a30c1ea28de7da"
MAX_ROWS = 6000
INPUTS = "4e7d2c938e2df5e618b351b76a2656dccd2d0df1155ef8422bb06dd0670e7dd6"
COUNTS = {512: 1833, 768: 2956, 1024: 696, 1280: 78}


def _sources():
    sources = {previous: VERIFIER76, base: VERIFIER, weights80: PRIOR_LOADER, weights80.old: DECODER77,
               **weights80.old.SOURCES, **base.SOURCES, **base.previous.SCRIPTS}
    check(all(digest(Path(m.__file__)) == pin for m, pin in sources.items())
          and digest(base.native.SOURCE) == base.native.NATIVE
          and digest(base.ensemble.SOURCE) == base.ensemble.NATIVE
          and digest(Path(base.beam.__file__)) == base.replay.DECODER
          and digest(Path(base.replay.order.__file__)) == base.study.ORDERING
          and base.ensemble.old is base.native and weights80.search is base.ensemble
          and weights80.beam is base.beam is base.native.ref
          and weights80.old.PRIOR == base.previous.PRIOR and weights80.old.BOUNDS == base.BOUNDS
          and base.beam.BEAM == 16 and base.beam.FIT_PIN == seal.FIT
          and base.beam.SEEDS == base.study.SEEDS == (1217, 1218, 1219)
          and TAGS == tuple(f"both-{s}" for s in base.study.SEEDS), "Changed observer or decoder")


def observer_bytes():
    """Derive the separately pinned private entry point without editing the source."""
    _sources()
    raw = base.pilot.pinned(base.study.CODE/"emit_rows74.py", base.OBSERVER)
    marker = b"MAX_ROWS = 2500\n"
    check(raw.count(marker) == 1, "Unexpected row limit")
    updated = raw.replace(marker, f"MAX_ROWS = {MAX_ROWS}\n".encode())
    check(sha256(updated).hexdigest() == OBSERVER, "Wrong observer derivation")
    return updated


def observer(path):
    _private(path.parent)
    check(path.name == "emit_rows79.py" and not path.exists() and not path.is_symlink(),
          "Expected a fresh private emit_rows79.py")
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
    root = lab/"margin79"
    _private(root)
    images = root/"inputs"
    base._private(images, True)
    receipt = images/"hashes.json"
    base._private(receipt)
    check(inputs_pin == INPUTS and receipt.stat().st_size <= 2048, "Wrong study 79 input receipt")
    sizes, rows = _sizes(base.pilot.pinned(receipt, inputs_pin))
    check(sizes == COUNTS, "Different margin study roster")
    base._folder(images, ["hashes.json", *(f"images_{w}.npy" for w in sizes)])
    for row in rows:
        w = row["width"]
        a = base._array(images/f"images_{w}.npy", row["sha256"], (sizes[w], 48, w), "|u1")
        keys = [sha256(img).digest() for img in a]
        check(keys == sorted(set(keys)) and (a[:, :, :8] == 255).all() and (a[:, :, -8:] == 255).all(),
              "Changed raster order, uniqueness or margins")
    return sizes


def _history(lab):
    """Read #61 lock receipts and digest-bound aggregate summaries only.

    The two exact locks already attest to the training roster and chronology.
    Do not call the original lock builder, which reopens archived states.
    """
    root = lab/"variation61"

    def receipt(path, pin):
        check(path.resolve() == Path(os.path.abspath(path)), "Indirect historical receipt")
        return seal.document(path, pin)

    lock = receipt(root/"models.lock", LOCK)
    archive = receipt(root/"emissions.lock", base.ARCHIVE)
    scripts = lock["scripts"]
    sources = {**scripts, "emit_variation.py": seal.OBSERVER,
               "read_line.py": seal.LOADER, "emit_line.py": seal.EMITTER}
    check(lock["version"] == seal.VERSION and lock["inputs"] == seal.BLIND
          and lock["schedule"] == list(seal.TAGS) and set(lock["models"]) == set(seal.TAGS)
          and len({x["weights"] for x in lock["models"].values()}) == len(seal.TAGS)
          and (lock["loader"], lock["emitter"], lock["observer"]) == (seal.LOADER, seal.EMITTER, seal.OBSERVER)
          and set(scripts) == {"fit_line.py", "fit_variation.py", "line_crnn.py", "order.py", "writer_variation.py"}
          and all(digest(seal.CODE/k) == v for k, v in sources.items()),
          "Changed model roster or source")
    check(archive["source"] == base.SOURCES[base.previous] and archive["lock"] == LOCK
          and archive["prior"] == base.previous.PRIOR and archive["decoder"] == base.replay.DECODER
          and set(archive["observations"]) == set(seal.TAGS), "Different observation history")
    end = None
    for tag in seal.TAGS:
        meta = archive["observations"][tag]
        info = receipt(root/"emissions"/tag/"summary.json", meta["summary"])
        start = datetime.fromisoformat(info["start"])
        times = base.previous.batch_times(info)
        check(start.tzinfo == timezone.utc and (end is None or start > end) and info["tag"] == tag
              and info["source"] == lock["observer"] and info["pins"] == lock["models"][tag]
              and info["env"] == lock["env"] and info["lock"] == LOCK and info["inputs"] == lock["inputs"]
              and info["files"] == meta["files"] and times == meta["times"], "Wrong archived observation")
        end = start+timedelta(seconds=times["forward_seconds"]+times["copy_seconds"])
    return lock, end


def _prior(lab):
    """Restore the original FP64 terms and derived bounds, without fitting a model."""
    lm, table, bounded = weights80.load(lab/"prior80/weights.bin", audit=True)
    weights80.old.fingerprint(bounded)
    check((lm.classes, lm.lines, lm.tokens) == (165, 11234, 474874)
          and table.hash == table.fingerprint() == bounded.hash == base.previous.PRIOR
          and bounded.bounds_sha256 == base.BOUNDS, "Changed frozen prior")
    return lm, table, bounded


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
    lock, end = _history(lab)
    runs, tables = _runs(lab/"margin79/emissions", inputs_pin, sizes, lock, end)
    data = dict(source=digest(Path(__file__)), verifier74=VERIFIER, verifier76=VERIFIER76,
                observer74=base.OBSERVER, prior_loader=PRIOR_LOADER, decoder77=DECODER77,
                observer=OBSERVER, inputs=inputs_pin, counts={str(w):n for w,n in sizes.items()},
                lock=LOCK, archive=base.ARCHIVE, schedule=list(TAGS), runs=runs,
                prior=base.previous.PRIOR, bounds=base.BOUNDS, portable=base.native.LIBRARY,
                ensemble=base.ensemble.LIBRARY, reference=base.replay.DECODER)
    return data, tables, sizes


def inventory(lab, inputs_pin):
    return _inventory(lab, inputs_pin)[0]


def freeze(lab, inputs_pin):
    return save(lab/"margin79/emissions.lock", seal.encode(inventory(lab, inputs_pin)))


def _sealed(lab, inputs_pin, emissions_pin):
    check(base._sha(emissions_pin), "Expected an emission pin")
    path = lab/"margin79/emissions.lock"
    base._private(path)
    raw = base.pilot.pinned(path, emissions_pin)
    data, tables, sizes = _inventory(lab, inputs_pin)
    check(raw == seal.encode(data), "Changed emission evidence")
    return data, tables, sizes


def decode(lab, inputs_pin, emissions_pin, workers=4):
    check(type(workers) is int and 1 <= workers <= 8, "Expected one to eight workers")
    target = lab/"margin79/both"
    check(not target.exists() and not target.is_symlink(), "Expected a fresh output")
    data, tables, sizes = _sealed(lab, inputs_pin, emissions_pin)
    prior = _prior(lab)
    start = perf_counter()
    rows = _reference(tables, sizes, prior[0], workers)
    tests = base._checks(sizes, workers, perf_counter()-start)
    base._traces(rows, data["runs"], sizes)
    base._crosscheck(rows, tables, sizes, prior, workers, review=False)
    target.mkdir(mode=0o700)
    pin = save(target/"traces.jsonl", base.replay.serialize(rows))
    return save(target/"summary.json", seal.encode(dict(pin=emissions_pin, arm="both", traces=pin,
                checks=tests, n=len(rows), python=sys.version.split()[0], numpy=np.__version__)))


def reviewed(lab, inputs_pin, emissions_pin):
    """Replay portable and wide paths plus both native weighted ensemble checks."""
    data, tables, sizes = _sealed(lab, inputs_pin, emissions_pin)
    record, rows = _readback(lab/"margin79/both", emissions_pin, sizes, data["runs"])
    base._crosscheck(rows, tables, sizes, _prior(lab), record["checks"]["workers"], review=True)
    return dict(evidence=data, emissions=emissions_pin, results={"both": record})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("observer", "freeze", "decode", "review"))
    parser.add_argument("path", type=Path, help="fresh emit_rows79.py for observer, lab root otherwise")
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
        print(save(args.path/"margin79/decoded.lock", seal.encode(result)))
