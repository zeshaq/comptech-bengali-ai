"""Seal and decode three Both observers on anonymous, already staged line crops.

python -B eval/hand_observe74.py freeze LAB --inputs INPUT_SHA
python -B eval/hand_observe74.py decode LAB --inputs INPUT_SHA --pin EMISSIONS_SHA --workers 4
python -B eval/hand_observe74.py review LAB --inputs INPUT_SHA --pin EMISSIONS_SHA

Each action prints one new SHA-256. Supply checksums independently.
Freeze writes page74/emissions.lock. Decode writes page74/both/{traces.jsonl,
summary.json}. Review recomputes the CPU paths before writing decoded.lock.
The caller compares that lock with seal.encode(reviewed(lab, inputs_pin,
emissions_pin)). No geometry scores, page identities or text references enter
this process. Only the original pinned numeric fit targets supply the prior.

For each tag the host receipt lists summary.json, predictions.jsonl,
paths.jsonl and then logits_{w}.npy in increasing numeric width order.
reference_seconds includes block packing and worker startup. all_twelve
counts portable cross-checks at widths through 1024. At 1280 and 1536
the reference algorithm supplies all twelve paths and review repeats them.
Both native ensemble checks apply to all rows.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np

if __package__:
    from . import hand_observe67 as old
else:
    import hand_observe67 as old

previous, beam, pilot, replay = old.previous, old.beam, old.pilot, old.replay
study, seal, native, ensemble = old.study, old.seal, old.native, old.ensemble
check, digest = old.check, old.digest
LOCK, ARCHIVE = old.LOCK, old.ARCHIVE
OBSERVER = "20875168bed2c83f2121e11224987a1983a4d3fb7c15f90b9a94f4fbd67e5dd9"
BOUNDS = "16a6205b3c9f3b7045cfe2db288d7bd12ecf8cdde38aa14d295345a8c7b6d0c6"
SOURCES = {old: "172575d39b65fcf2bee7e1134953ed4d2cabe4410495ce0064860a2a0ef24ad4", **old.SOURCES}
TAGS = ("both-1217", "both-1218", "both-1219")
WIDTHS = (512, 768, 1024, 1280, 1536)
COSTS = ("prep_seconds", "load_seconds", "warmup_seconds")
MEMORY = ("peak_allocated", "peak_reserved")


def save(path, raw):
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        f.write(raw)
    return digest(path)


def _private(path, directory=False):
    check(path.resolve() == Path(os.path.abspath(path)) and not path.is_symlink()
          and (path.is_dir() if directory else path.is_file()) and path.stat().st_uid == os.getuid()
          and not path.stat().st_mode & 0o077, "Require direct, owner-only storage")


def _folder(path, names):
    _private(path, True)
    check({p.name for p in path.iterdir()} == set(names), "Different private inventory")
    for name in names:
        _private(path/name)


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _array(path, pin, shape, dtype):
    """Map precisely the validated, unpadded bytes of a canonical numeric NPY."""
    buf = BytesIO()
    np.lib.format.write_array_header_1_0(buf, dict(descr=dtype, fortran_order=False, shape=shape))
    header = buf.getvalue()
    check(path.stat().st_size == len(header)+math.prod(shape)*np.dtype(dtype).itemsize
          and digest(path) == pin, "Changed array length or hash")
    with path.open("rb") as f:
        check(f.read(len(header)) == header, "Wrong array layout")
    return np.memmap(path, shape=shape, dtype=dtype, mode="r", offset=len(header))


def counts(lab, inputs_pin):
    """Check the observer's compact blind receipt and image bytes, return {int width: int n}."""
    root = lab/"page74"
    _private(root, True)
    check(not any((p/".git").exists() for p in (root, *root.resolve().parents)), "Keep outside Git")
    path = root/"inputs"
    _private(path, True)
    _private(path/"hashes.json")
    check(_sha(inputs_pin) and (path/"hashes.json").stat().st_size <= 2048, "Invalid input receipt")
    raw = pilot.pinned(path/"hashes.json", inputs_pin)
    doc = json.loads(raw, object_pairs_hook=pilot.unique)
    check(type(doc) is dict and raw == (json.dumps(doc, sort_keys=True, separators=(",", ":"))+"\n").encode()
          and doc.keys() == {"version", "n", "buckets"} and doc["version"] == "hand-rows74-blind-v1"
          and type(doc["n"]) is int and 1 <= doc["n"] <= 2500 and type(doc["buckets"]) is list
          and 1 <= len(doc["buckets"]) <= len(WIDTHS), "Unexpected blind manifest")
    sizes = {}
    for row in doc["buckets"]:
        check(type(row) is dict and row.keys() == {"width", "n", "sha256"}
              and type(row["width"]) is int and row["width"] in WIDTHS
              and row["width"] > max(sizes, default=0) and _sha(row["sha256"])
              and type(row["n"]) is int and 1 <= row["n"] <= 2500, "Invalid bucket or digest")
        sizes[row["width"]] = row["n"]
    check(sum(sizes.values()) == doc["n"], "Incomplete input inventory")
    _folder(path, ["hashes.json", *(f"images_{w}.npy" for w in sizes)])
    for (w, n), row in zip(sizes.items(), doc["buckets"], strict=True):
        a = _array(path/f"images_{w}.npy", row["sha256"], (n, 48, w), "|u1")
        keys = [sha256(img).digest() for img in a]
        check(keys == sorted(set(keys)) and (a[:, :, :8] == 255).all() and (a[:, :, -8:] == 255).all(),
              "Changed raster order, uniqueness or margins")
    return sizes


def _history(lab):
    """Replay the #61 model lock and verify its observation chronology from the sealed receipts."""
    check(digest(study.CODE/"emit_rows74.py") == OBSERVER
          and all(digest(Path(module.__file__)) == h for module, h in SOURCES.items())
          and digest(native.SOURCE) == native.NATIVE and digest(ensemble.SOURCE) == ensemble.NATIVE
          and ensemble.old is native and beam.SEEDS == study.SEEDS == (1217, 1218, 1219)
          and beam.BEAM == 16 and beam.FIT_PIN == seal.FIT, "Changed observer or decoder code")
    lock = previous.input_lock(lab, LOCK)
    root = lab/"variation61"
    historic = seal.document(root/"emissions.lock", ARCHIVE)
    check(historic["source"] == SOURCES[previous] and historic["lock"] == LOCK
          and historic["prior"] == previous.PRIOR and set(historic["observations"]) == set(seal.TAGS),
          "Changed original controls")
    last = seal.TAGS[-1]
    fit = seal.document(root/last/"training.json", lock["models"][last]["training"])
    end = datetime.fromisoformat(fit["start"])+timedelta(seconds=fit["elapsed"]-fit["prepared_seconds"])
    for tag in seal.TAGS:
        meta = historic["observations"][tag]
        earlier = seal.document(root/"emissions"/tag/"summary.json", meta["summary"])
        start = datetime.fromisoformat(earlier["start"])
        times = previous.batch_times(earlier)
        check(start.tzinfo == timezone.utc and start > end and earlier["tag"] == tag
              and earlier["source"] == lock["observer"] and earlier["pins"] == lock["models"][tag]
              and times == meta["times"], "Invalid archived observation order or identity")
        end = start+timedelta(seconds=times["forward_seconds"]+times["copy_seconds"])
    return lock, end


def _durations(info, sizes):
    batches = info["batches"]
    plan = [(w, min(32, n-i)) for w, n in sizes.items() for i in range(0, n, 32)]
    check(type(batches) is list and len(batches) == len(plan) and all(
          type(x) is dict and x.keys() == {"width", "n", "seconds", "copy_seconds"}
          and type(x["width"]) is type(x["n"]) is int and (x["width"], x["n"]) == expected
          and seal.positive(x["seconds"]) and seal.positive(x["copy_seconds"])
          for x, expected in zip(batches, plan, strict=True)), "Changed batch shape, order or time")
    check(all(seal.positive(info[k]) for k in COSTS) and all(type(info[k]) is int for k in MEMORY)
          and 0 < info["peak_allocated"] <= info["peak_reserved"] <= 48*1024**3, "Invalid observer cost")
    return dict(forward=math.fsum(b["seconds"] for b in batches),
                copy=math.fsum(b["copy_seconds"] for b in batches),
                **{k: info[k] for k in (*COSTS, *MEMORY, "malformed")})


def _rows(path, pin, n):
    raw = pilot.pinned(path, pin)
    rows = [json.loads(line, object_pairs_hook=pilot.unique) for line in raw.splitlines()]
    check(len(rows) == n and all(type(x) is dict for x in rows) and replay.serialize(rows) == raw,
          "Incomplete or ambiguous path file")
    return rows


def inspect(folder, info, sizes):
    """Check full FP32 frame argmax, CTC collapse, logical markers and output receipts."""
    files, total = info["files"], sum(sizes.values())
    paths, outputs = (_rows(folder/k, files[k], total) for k in ("paths.jsonl", "predictions.jsonl"))
    tables, j, markers = {}, 0, 0
    for w, n in sizes.items():
        name = f"logits_{w}.npy"
        a = _array(folder/name, files[name], (n, w//4, 165), "<f4")
        replay.verify_array(a, w, n)
        for i, frames in enumerate(a):
            x, y = paths[j], outputs[j]
            check(all(type(p.get(k)) is int for p in (x, y) for k in ("bucket", "slot"))
                  and type(y.get("ids")) is list and all(type(c) is int for c in y["ids"])
                  and frames.argmax(-1).tolist() == x.get("path"), "Greedy replay mismatch")
            markers += study.trace(x, y, w, i, "logical")
            j += 1
        tables[w] = a
    check(type(info["malformed"]) is int and markers == info["malformed"], "Changed marker count")
    return tables


def _inventory(lab, inputs_pin):
    sizes = counts(lab, inputs_pin)
    lock, end = _history(lab)
    root = lab/"page74/emissions"
    _private(root, True)
    check({p.name for p in root.iterdir()} == set(TAGS) | {t+".hashes" for t in TAGS},
          "Unexpected observer set")
    files = ["summary.json", "predictions.jsonl", "paths.jsonl", *(f"logits_{w}.npy" for w in sizes)]
    runs, tables = {}, []
    for tag in TAGS:
        _folder(root/tag, files)
        host = root/(tag+".hashes")
        _private(host)
        sums = study.receipt(root, tag, {f: f for f in files})
        check(host.read_bytes() == "".join(f"{sums[k]}  {k}\n" for k in files).encode(),
              "Noncanonical host receipt")
        info = seal.document(root/tag/"summary.json", sums["summary.json"])
        fixed = dict(arm="logical", condition="both", seed=int(tag.split("-")[1]), tag=tag,
                     env=lock["env"], lock=LOCK, pins=lock["models"][tag], inputs=inputs_pin,
                     source=OBSERVER, previous_inputs=lock["inputs"], previous_observer=lock["observer"],
                     loader=lock["loader"], emitter=lock["emitter"], tf32=False, dtype="float32",
                     batch=32, n=sum(sizes.values()), files={k:sums[k] for k in files[1:]})
        check(info.keys() == fixed.keys() | {*COSTS, *MEMORY, "batches", "malformed", "start"}
              and seal.encode({k: info[k] for k in fixed}) == seal.encode(fixed), "Changed run identity")
        times = _durations(info, sizes)
        check(type(info["start"]) is str, "Invalid timestamp")
        start = datetime.fromisoformat(info["start"])
        # start follows model load, input checks and warmup. The recorded
        # batch costs give a lower bound on the end, excluding file I/O.
        begin = start-timedelta(seconds=math.fsum(times[k] for k in COSTS))
        check(start.tzinfo == timezone.utc and start.isoformat() == info["start"] and begin > end,
              "Wrong observation order or overlapping preparations")
        end = start+timedelta(seconds=times["forward"]+times["copy"])
        tables.append(inspect(root/tag, info, sizes))
        runs[tag] = dict(summary=sums["summary.json"], host=digest(host), files=info["files"], times=times)
    data = dict(source=digest(Path(__file__)), observer=OBSERVER, inputs=inputs_pin,
                counts={str(k):v for k,v in sizes.items()}, lock=LOCK, archive=ARCHIVE,
                schedule=list(TAGS), runs=runs, prior=previous.PRIOR, bounds=BOUNDS,
                portable=native.LIBRARY, ensemble=ensemble.LIBRARY, reference=replay.DECODER)
    return data, tables, sizes


def inventory(lab, inputs_pin):
    return _inventory(lab, inputs_pin)[0]


def freeze(lab, inputs_pin):
    return save(lab/"page74/emissions.lock", seal.encode(inventory(lab, inputs_pin)))


def _sealed(lab, inputs_pin, emissions_pin):
    check(_sha(emissions_pin), "Expected an emission pin")
    path = lab/"page74/emissions.lock"
    _private(path)
    raw = pilot.pinned(path, emissions_pin)
    data, tables, sizes = _inventory(lab, inputs_pin)
    check(raw == seal.encode(data), "Changed observation evidence")
    return data, tables, sizes


def _slots(sizes):
    return [(w, i) for w, n in sizes.items() for i in range(n)]


def _blocks(tables, sizes):
    """Only materialize one consecutive, same-width block at a time."""
    for w, n in sizes.items():
        for start in range(0, n, 32):
            block = np.stack([a[w][start:start+32] for a in tables], axis=1)
            ensemble.validate(block)
            yield block


def _traces(rows, runs, sizes):
    slots = _slots(sizes)
    check(len(rows) == len(slots), "Incomplete CPU observations")
    for row, slot in zip(rows, slots, strict=True):
        check(type(row) is dict and row.keys() == {"bucket", "slot", "raw"}
              and type(row["bucket"]) is type(row["slot"]) is int and (row["bucket"], row["slot"]) == slot
              and type(row["raw"]) is dict and row["raw"].keys() == set(replay.KEYS), "Changed trace slots")
        for ids in row["raw"].values():
            check(type(ids) is list and all(type(c) is int and 1 <= c <= 164 for c in ids)
                  and len(ids)+sum(i == j for i,j in zip(ids, ids[1:])) <= slot[0]//4, "Invalid CTC path")
    for seed in study.SEEDS:
        pred = previous.predictions(rows, f"logical-{seed}")
        check(sha256(pred).hexdigest() == runs[f"both-{seed}"]["files"]["predictions.jsonl"],
              "CPU logical output disagrees with GPU")


def _prior(lab):
    lm = beam.fit_lm(lab/"lines47/fit")
    table, bounded = native.Prior(lm), ensemble.Prior(lm)
    check(table.hash == bounded.hash == previous.PRIOR and bounded.bounds_sha256 == BOUNDS,
          "Unexpected language prior or extension bounds")
    return lm, table, bounded


def _crosscheck(rows, tables, sizes, prior, workers, *, review):
    """Verify raw IDs, including distinctions hidden by the logical marker map.

    The portable decoder supports 128 through 256 frames. Re-evaluate
    wider twelve-path results with Python during review. Both additional
    ensemble implementations cover every width on both passes.
    """
    lm, table, bounded = prior
    threads = 4 if workers >= 4 else 1
    with ExitStack() as stack:
        portable = stack.enter_context(native.compiled())[0] if min(sizes) <= 1024 else None
        fast = stack.enter_context(ensemble.compiled())[0]
        offset = 0
        for batch in _blocks(tables, sizes):
            answers = [x["raw"] for x in rows[offset:offset+len(batch)]]
            if batch.shape[2] <= 256:
                check(native.decode(portable, batch, table, threads) == answers, "Twelve-path disagreement")
            elif review:
                check([old.one(x, lm) for x in batch] == answers, "Wide twelve-path disagreement")
            for answer, triple in zip(answers, batch, strict=True):
                check(all(beam.greedy(x) == answer[f"logical-{s}"]
                          for s,x in zip(study.SEEDS, triple, strict=True)), "Raw marker or greedy mismatch")
            weighted = [x["beam_lm"] for x in answers]
            check(ensemble.decode(fast, batch, bounded, threads) == weighted
                  and ensemble.decode_full_scan(fast, batch, bounded, threads) == weighted,
                  "Ensemble decoder disagreement")
            offset += len(batch)
    check(offset == len(rows) and table.fingerprint() == bounded.fingerprint() == previous.PRIOR,
          "Incomplete verification or changed prior")


def _checks(sizes, workers, seconds):
    check(type(workers) is int and 1 <= workers <= 8 and seal.positive(seconds), "Invalid CPU receipt")
    return dict(reference_seconds=seconds, workers=workers, all_twelve=sum(n for w,n in sizes.items() if w <= 1024),
                ensemble=sum(sizes.values()), bounds=BOUNDS)


def decode(lab, inputs_pin, emissions_pin, workers=4):
    check(type(workers) is int and 1 <= workers <= 8, "Expected one to eight workers")
    target = lab/"page74/both"
    check(not target.exists() and not target.is_symlink(), "Expected a fresh output")
    data, tables, sizes = _sealed(lab, inputs_pin, emissions_pin)
    prior = _prior(lab)
    tick = perf_counter()
    with mp.get_context("fork").Pool(workers, initializer=old.initialize, initargs=(prior[0],)) as pool:
        results = pool.imap(old.batch_reference, _blocks(tables, sizes), chunksize=1)
        raw = [item for block in results for item in block]
    tests = _checks(sizes, workers, perf_counter()-tick)
    rows = [dict(bucket=w, slot=i, raw=x) for (w,i), x in zip(_slots(sizes), raw, strict=True)]
    _traces(rows, data["runs"], sizes)
    _crosscheck(rows, tables, sizes, prior, workers, review=False)
    target.mkdir(mode=0o700)
    pin = save(target/"traces.jsonl", replay.serialize(rows))
    return save(target/"summary.json", seal.encode(dict(pin=emissions_pin, arm="both", traces=pin,
                checks=tests, n=len(rows), python=sys.version.split()[0], numpy=np.__version__)))


def reviewed(lab, inputs_pin, emissions_pin):
    """Recheck evidence and replay every stored path before accepting its digest."""
    data, tables, sizes = _sealed(lab, inputs_pin, emissions_pin)
    folder = lab/"page74/both"
    _folder(folder, ("summary.json", "traces.jsonl"))
    path = folder/"summary.json"
    pin = digest(path)
    info = seal.document(path, pin)
    check(type(info.get("checks")) is dict and {"workers", "reference_seconds"} <= info["checks"].keys()
          and _sha(info.get("traces")), "Missing CPU checks")
    tests = info["checks"]
    expected = dict(pin=emissions_pin, arm="both", traces=info["traces"], n=sum(sizes.values()),
                    checks=_checks(sizes, tests["workers"], tests["reference_seconds"]),
                    python=sys.version.split()[0], numpy=np.__version__)
    check(seal.encode(info) == seal.encode(expected), "Changed CPU evidence")
    rows = _rows(folder/"traces.jsonl", info["traces"], info["n"])
    _traces(rows, data["runs"], sizes)
    _crosscheck(rows, tables, sizes, _prior(lab), tests["workers"], review=True)
    return dict(evidence=data, emissions=emissions_pin, results={"both": dict(summary=pin, **info)})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("freeze", "decode", "review"))
    parser.add_argument("lab", type=Path)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--pin")
    parser.add_argument("--workers", type=int, choices=range(1, 9))
    args = parser.parse_args()
    check((args.action == "freeze") == (args.pin is None)
          and (args.workers is None or args.action == "decode"), "Unexpected arguments")
    if args.action == "freeze":
        print(freeze(args.lab, args.inputs))
    elif args.action == "decode":
        print(decode(args.lab, args.inputs, args.pin, args.workers or 4))
    else:
        report = reviewed(args.lab, args.inputs, args.pin)
        print(save(args.lab/"page74/decoded.lock", seal.encode(report)))
