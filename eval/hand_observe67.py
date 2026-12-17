"""Verify blind page emissions, decode without references, and seal CPU paths for study 67."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import line_variation_decode as previous
import ensemble_search as ensemble

beam, pilot, replay, native = previous.beam, previous.pilot, previous.replay, previous.native
study, seal, check, digest, save = previous.study, previous.seal, previous.check, previous.digest, previous.save
TARGETS = ("original", "both")
TAGS = tuple(t for t in seal.TAGS if t.split("-")[0] in TARGETS)
COUNTS = {512: 562, 768: 849, 1024: 82, 1280: 5, 1536: 1}
SLOTS = tuple((w, i) for w, n in COUNTS.items() for i in range(n))
FILES = ("summary.json", "predictions.jsonl", "paths.jsonl", *(f"logits_{w}.npy" for w in COUNTS))
LOCK = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
ARCHIVE = "bf6ad38f1c6b374708f3043c2c023ec0087074baeff59597d87a92e5221fc1ab"
RESULT = "525a156b1153102bd98ac56b905feaeafa47314788ed960cb065d977ac634b5c"
LAYOUT = "c98d1d74e0fbcf12416ea0f637c00ccf8f37c58b3b566a8da58ef91740bdd185"
INPUTS = "029f6363c6e2982943ac67d9d581fa8a2a104d3d1f527c90849dbbf7f70919c6"
OBSERVER = "475266dfb4899f6367e1c57e632ec325187207bacfd8ce9b2d5ecc1ada2a8256"
SOURCES = {previous: "c5d403b8b5174be63323a69c6e2eaae3deb9b5afe47d5d7edf3d6b6610a4ee95",
           ensemble: "34acfae2f21124465ecb5bf1fa6876d1b33afd82f4a823a387105123266e46f1"}


def verify_inputs(lab):
    root = lab/"page67"
    check(root.is_dir() and not root.is_symlink() and not root.stat().st_mode & 0o077
          and not any((p/".git").exists() for p in root.resolve().parents), "Require private lab")
    check(digest(study.CODE/"emit_pages.py") == OBSERVER and len(SLOTS) == 1499
          and all(digest(Path(m.__file__)) == h for m, h in SOURCES.items())
          and ensemble.old is native, "Changed inference code")
    base = lab/"hand-layout67"
    info = json.loads(pilot.pinned(base/"summary.json", LAYOUT))
    files = json.loads(pilot.pinned(base/"inputs/hashes.json", INPUTS))
    check(files == info["inputs"] and info["inputs_sha256"] == INPUTS
          and set(files) == {f"images_{w}.npy" for w in COUNTS}
          and all(digest(base/"inputs"/name) == pin for name, pin in files.items()), "Changed crop inputs")
    return previous.input_lock(lab, LOCK)


def durations(info):
    parts = info["batches"]
    plan = [(w, min(n-i, 32)) for w, n in COUNTS.items() for i in range(0, n, 32)]
    check(len(parts) == len(plan) and all(
          set(b) == {"width", "n", "seconds", "copy_seconds"} and type(b["n"]) is type(b["width"]) is int
          and (b["width"], b["n"]) == p and seal.positive(b["seconds"]) and seal.positive(b["copy_seconds"])
          for b, p in zip(parts, plan, strict=True)), "Different batch plan")
    check(all(seal.positive(info[k]) for k in ("warmup_seconds", "load_seconds", "prep_seconds"))
          and 0 < info["peak_allocated"] <= info["peak_reserved"] <= 48*1024**3, "Invalid resource counts")
    return dict(forward=math.fsum(x["seconds"] for x in parts), copy=math.fsum(x["copy_seconds"] for x in parts),
                **{k: info[k] for k in ("warmup_seconds", "load_seconds", "prep_seconds",
                                        "peak_allocated", "peak_reserved", "malformed")})


def inspect(folder, info):
    def rows(name):
        raw = pilot.pinned(folder/name, info["files"][name])
        parsed = list(map(json.loads, raw.splitlines()))
        check(len(parsed) == len(SLOTS) and replay.serialize(parsed) == raw, "Incomplete or ambiguous paths")
        return parsed

    paths, outputs = rows("paths.jsonl"), rows("predictions.jsonl")
    tables = {}
    j = invalid = 0
    for w, n in COUNTS.items():
        file = folder/f"logits_{w}.npy"
        check(digest(file) == info["files"][file.name], "Changed emission")
        a = np.load(file, mmap_mode="r", allow_pickle=False)
        replay.verify_array(a, w, n)
        check(a.nbytes+a.offset == file.stat().st_size, "Trailing NPY data")
        for i, frames in enumerate(a):
            x, y = paths[j], outputs[j]
            check(all(type(v[k]) is int for v in (x, y) for k in ("bucket", "slot"))
                  and type(y["ids"]) is list and all(type(c) is int for c in y["ids"])
                  and frames.argmax(-1).tolist() == x["path"], "Greedy replay mismatch")
            invalid += study.trace(x, y, w, i, "logical")
            j += 1
        tables[w] = a
    check(type(info["malformed"]) is int and invalid == info["malformed"], "Changed marker count")
    return tables


def inventory(lab):
    lock = verify_inputs(lab)
    root = lab/"page67/emissions"
    check(not root.is_symlink() and {p.name for p in root.iterdir()} == set(TAGS) | {t+".hashes" for t in TAGS},
          "Incomplete observation set")
    old = seal.document(lab/"variation61/emissions.lock", ARCHIVE)
    recent = old["observations"][seal.TAGS[-1]]
    last = seal.document(lab/"variation61/emissions"/seal.TAGS[-1]/"summary.json", recent["summary"])
    end = datetime.fromisoformat(last["start"])+timedelta(seconds=sum(
        x["seconds"]+x["copy_seconds"] for x in last["batches"]))
    records = {}
    for tag in TAGS:
        sums = study.receipt(root, tag, {f: f for f in FILES})
        summary = seal.document(root/tag/"summary.json", sums["summary.json"])
        arm, seed = tag.split("-")
        fixed = dict(arm="logical", condition=arm, seed=int(seed), tag=tag, env=lock["env"], lock=LOCK,
                     pins=lock["models"][tag], inputs=INPUTS, source=OBSERVER, previous_inputs=lock["inputs"],
                     previous_observer=lock["observer"], loader=lock["loader"], emitter=lock["emitter"],
                     tf32=False, dtype="float32", batch=32, n=len(SLOTS), files={f: sums[f] for f in FILES[1:]})
        check(seal.encode({k: summary[k] for k in fixed}) == seal.encode(fixed), "Changed run evidence")
        times = durations(summary)
        start = datetime.fromisoformat(summary["start"])
        check(start.tzinfo == timezone.utc and start > end, "Wrong observation order")
        end = start+timedelta(seconds=times["forward"]+times["copy"])
        inspect(root/tag, summary)
        records[tag] = dict(summary=sums["summary.json"], host=digest(root/(tag+".hashes")),
                            files=summary["files"], times=times)
    return dict(source=digest(Path(__file__)), observer=OBSERVER, inputs=INPUTS, layout=LAYOUT,
                lock=LOCK, archive=ARCHIVE, schedule=TAGS, runs=records, prior=previous.PRIOR,
                portable=native.LIBRARY, ensemble=ensemble.LIBRARY, reference=replay.DECODER)


def one(triple, lm):
    """Apply the original reference algorithm to two additional widths without modifying it."""
    if triple.shape[1] <= 256:
        return beam.decode(list(triple), lm)
    check(triple.shape in ((3, 320, 165), (3, 384, 165)), "Unexpected long crop")
    traces = [beam.log_probs(x) for x in triple]
    combined = beam.combine(traces)
    result = {"greedy": beam.greedy(combined)}
    for seed, x in zip(beam.SEEDS, triple, strict=True):
        result[f"logical-{seed}"] = beam.greedy(x)
    for suffix, x in zip(("-1217", "-1218", "-1219", ""), [*traces, combined], strict=True):
        result["beam"+suffix] = list(beam.search(x)[0][0])
        result["beam_lm"+suffix] = list(beam.search(x, lm)[0][0])
    return result


def initialize(lm):
    global prior
    prior = lm


def batch_reference(block):
    return [one(triple, prior) for triple in block]


def solve(blocks, lm, workers):
    """Require every supported native path and every optimized ensemble to agree with Python."""
    start = perf_counter()
    with mp.get_context("fork").Pool(workers, initializer=initialize, initargs=(lm,)) as pool:
        expected = pool.map(batch_reference, blocks, chunksize=1)
    elapsed = perf_counter()-start
    table, bounded = native.Prior(lm), ensemble.Prior(lm)
    check(table.hash == bounded.hash == previous.PRIOR, "Prior has changed")
    n = total = 0
    with native.compiled() as (full, _), ensemble.compiled() as (fast, _):
        for b, answers in zip(blocks, expected, strict=True):
            if b.shape[2] <= 256:
                check(native.decode(full, b, table, 4) == answers, "Full decoder disagreement")
                n += len(b)
            target = [a["beam_lm"] for a in answers]
            check(ensemble.decode(fast, b, bounded, 4) == target
                  and ensemble.decode_full_scan(fast, b, bounded, 4) == target, "Ensemble disagreement")
            total += len(b)
    check(n == 1493 and total == 1499 and table.fingerprint() == bounded.fingerprint() == previous.PRIOR,
          "Incomplete native checks")
    return [r for block in expected for r in block], dict(reference_seconds=elapsed, workers=workers,
            all_twelve=n, ensemble=total, bounds=bounded.bounds_sha256)


def traces(rows, runs, arm):
    check(len(rows) == len(SLOTS) and all(set(r) == {"bucket", "slot", "raw"}
          and type(r["bucket"]) is type(r["slot"]) is int and (r["bucket"], r["slot"]) == pair
          and set(r["raw"]) == set(replay.KEYS) and all(type(ids) is list and len(ids) <= pair[0]//4
          and all(type(x) is int and 1 <= x <= 164 for x in ids) for ids in r["raw"].values())
          for r, pair in zip(rows, SLOTS, strict=True)), "Bad path inventory")
    for s in study.SEEDS:
        pred = previous.predictions(rows, f"logical-{s}")
        check(seal.sha256(pred).hexdigest() == runs[f"{arm}-{s}"]["files"]["predictions.jsonl"],
              "Decoded data disagree with GPU")


def decode(lab, pin, arm, workers):
    check(arm in TARGETS and 1 <= workers <= 8, "Wrong decode plan")
    verify_inputs(lab)
    root = lab/"page67"
    record = seal.document(root/"emissions.lock", pin)
    folder = root/arm
    check(not folder.exists() and not folder.is_symlink() and record["source"] == digest(Path(__file__))
          and record["schedule"] == list(TAGS) and record["lock"] == LOCK, "Expected fresh pinned run")
    arrays = [inspect(root/"emissions"/t, dict(**r, malformed=r["times"]["malformed"]))
              for t in (f"{arm}-{s}" for s in study.SEEDS) for r in [record["runs"][t]]]
    blocks = [np.stack([x[w][j:j+32] for x in arrays], axis=1)
              for w, n in COUNTS.items() for j in range(0, n, 32)]
    winning, tests = solve(blocks, beam.fit_lm(lab/"lines47/fit"), workers)
    rows = [dict(bucket=w, slot=i, raw=y) for (w, i), y in zip(SLOTS, winning, strict=True)]
    traces(rows, record["runs"], arm)
    folder.mkdir(mode=0o700)
    paths = save(folder/"traces.jsonl", replay.serialize(rows))
    return save(folder/"summary.json", seal.encode(dict(pin=pin, arm=arm, traces=paths, checks=tests,
                n=len(rows), python=sys.version.split()[0], numpy=np.__version__)))


def reviewed(lab, pin):
    data = inventory(lab)
    root = lab/"page67"
    check(pilot.pinned(root/"emissions.lock", pin) == seal.encode(data), "Inconsistent observation lock")
    records = {}
    for arm in TARGETS:
        folder = root/arm
        path = folder/"summary.json"
        sha = digest(path)
        info = seal.document(path, sha)
        tests = info["checks"]
        check(info["arm"] == arm and info["pin"] == pin and info["n"] == tests["ensemble"] == len(SLOTS)
              and tests["all_twelve"] == 1493 and seal.positive(tests["reference_seconds"])
              and not folder.is_symlink() and {x.name for x in folder.iterdir()} == {"traces.jsonl", path.name},
              "Wrong decode receipt")
        raw = pilot.pinned(folder/"traces.jsonl", info["traces"])
        rows = list(map(json.loads, raw.splitlines()))
        check(replay.serialize(rows) == raw, "Ambiguous decode file")
        traces(rows, data["runs"], arm)
        records[arm] = dict(summary=sha, **info)
    check(len({r["checks"]["bounds"] for r in records.values()}) == 1, "Different prior bounds")
    return dict(evidence=data, emissions=pin, results=records)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("freeze", "decode", "review"))
    cli.add_argument("lab", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--arm", choices=TARGETS)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    path = args.lab/"page67"
    if args.action == "decode":
        print(decode(args.lab, args.pin, args.arm, args.workers))
    else:
        check(not args.arm and (args.action == "freeze") == (args.pin is None), "Unexpected options")
        if args.action == "freeze":
            print(save(path/"emissions.lock", seal.encode(inventory(args.lab))))
        else:
            print(save(path/"decoded.lock", seal.encode(reviewed(args.lab, args.pin))))
