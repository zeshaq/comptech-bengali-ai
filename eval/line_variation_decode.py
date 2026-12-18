"""Recheck twelve GPU traces and compare native and Python decoders before revealing references."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import line_variation_seal as seal
import line_timing as timing
import line_variation_metrics as metrics

replay, native = timing.replay, timing.native
pilot, study, beam = replay.pilot, replay.study, replay.beam
check, digest = study.check, study.digest
NAMES = {"greedy": "greedy", "beam": "beam", "prior": "beam_lm",
         **{f"greedy-{s}": f"logical-{s}" for s in study.SEEDS}}
FILES = ("summary.json", "predictions.jsonl", "paths.jsonl", *(f"logits_{w}.npy" for w in pilot.BUCKETS))
PRIOR = "f1e04dc0970f91ae12280d6de238811735225911047761ffd4b3780811d27c72"
SCRIPTS = {
    seal:"59d23267b62a869d70586c88d20664dacf489f15495739b298d089a676c5b946",
    metrics:"5b6c46c5fcee307de43d69b2a4470629f476424973c0d4ce292434c3d33abd93",
    **timing.SOURCES,
}


def save(path, raw):
    with path.open("xb") as target:
        target.write(raw)
    return digest(path)


def input_lock(lab, pin):
    root = lab/"variation61"
    doc = seal.lock(lab, seal.CODE/"emit_variation.py")
    check(pilot.pinned(root/"models.lock", pin) == seal.encode(doc), "Different fit roster")
    check(all(digest(Path(m.__file__)) == h for m, h in SCRIPTS.items())
          and digest(Path(beam.__file__)) == replay.DECODER and digest(Path(replay.order.__file__)) == study.ORDERING
          and beam is native.ref and tuple(NAMES.keys()) == ("greedy", "beam", "prior", *metrics.SEEDS),
          "Unexpected decoder or scorer source")
    return doc


def batch_times(info):
    batches = info["batches"]
    plan = [(w, min(32, n-i)) for w, n in pilot.BUCKETS.items() for i in range(0, n, 32)]
    check(len(batches) == 24 and [(b["width"], b["n"]) for b in batches] == plan
          and all(set(b) == {"width", "n", "seconds", "copy_seconds"}
                  and seal.positive(b["seconds"]) and seal.positive(b["copy_seconds"]) for b in batches)
          and all(seal.positive(info[k]) for k in ("warmup_seconds", "prep_seconds", "load_seconds"))
          and 0 < info["peak_allocated"] <= info["peak_reserved"], "Invalid emission schedule or cost")
    return dict(forward_seconds=math.fsum(r["seconds"] for r in batches),
                copy_seconds=math.fsum(r["copy_seconds"] for r in batches),
                p95_seconds=sorted(r["seconds"] for r in batches)[22],
                **{k:info[k] for k in ("peak_allocated", "peak_reserved", "load_seconds", "warmup_seconds",
                                       "prep_seconds", "malformed")})


def arrays(root, tag, info):
    folder = root/"emissions"/tag
    paths, preds = ([json.loads(x, object_pairs_hook=pilot.unique) for x in
                     pilot.pinned(folder/k, info["files"][k]).splitlines()]
                    for k in ("paths.jsonl", "predictions.jsonl"))
    check(len(paths) == len(preds) == 702, "Incomplete greedy output")
    i = bad = 0
    frames = {}
    for width, n in pilot.BUCKETS.items():
        name = f"logits_{width}.npy"
        file = folder/name
        check(digest(file) == info["files"][name], "Changed emission")
        data = np.load(file, allow_pickle=False, mmap_mode="r")
        replay.verify_array(data, width, n)
        check(data.offset+data.nbytes == file.stat().st_size, "Trailing NPY bytes")
        for j, x in enumerate(data):
            check(x.argmax(-1).tolist() == paths[i]["path"], "Greedy path does not match logit frames")
            bad += study.trace(paths[i], preds[i], width, j, "logical")
            i += 1
        frames[width] = data
    check(bad == info["malformed"], "Changed malformed marker count")
    return frames


def inventory(lab, pin):
    root = lab/"variation61"
    lock = input_lock(lab, pin)
    train, reports = {}, {}
    end = None
    for tag in seal.TAGS:
        row = seal.document(root/tag/"training.json", lock["models"][tag]["training"])
        end = datetime.fromisoformat(row["start"])+timedelta(seconds=row["elapsed"]-row["prepared_seconds"])
        train[tag] = {k:row[k] for k in ("weights", "plan", "seconds", "steps", "elapsed",
                                        "lines_per_second", "peak_allocated", "peak_reserved")}
    for tag in seal.TAGS:
        arm, seed = tag.split("-")
        sums = study.receipt(root/"emissions", tag, dict(zip(FILES, FILES)))
        info = seal.document(root/"emissions"/tag/"summary.json", sums["summary.json"])
        head = dict(source=lock["observer"], lock=pin, tag=tag, pins=lock["models"][tag], env=lock["env"],
                    loader=lock["loader"], emitter=lock["emitter"], inputs=lock["inputs"], arm="logical",
                    seed=int(seed), condition=arm, dtype="float32", tf32=False, n=702, batch=32,
                    files={name:sums[name] for name in FILES[1:]})
        check(seal.encode({k:info[k] for k in head}) == seal.encode(head), "Unexpected emission metadata")
        times = batch_times(info)
        start = datetime.fromisoformat(info["start"])
        check(start.tzinfo == timezone.utc and start > end, "Observation before seal or out of order")
        end = start+timedelta(seconds=times["forward_seconds"]+times["copy_seconds"])
        arrays(root, tag, info)
        reports[tag] = dict(summary=sums["summary.json"], files=info["files"], times=times,
                            host=digest(root/"emissions"/(tag+".hashes")))
    return dict(lock=pin, source=digest(Path(__file__)), decoder=replay.DECODER, library=native.LIBRARY,
                prior=PRIOR, training=train, observations=reports)


def evidence(lab, pin, run):
    doc = seal.document(lab/"variation61"/"emissions.lock", run)
    check(doc["lock"] == pin and doc["source"] == digest(Path(__file__)), "Wrong observation seal")
    input_lock(lab, pin)
    return doc


def triples(lab, receipt, arm):
    models = []
    root = lab/"variation61"
    for seed in study.SEEDS:
        tag = f"{arm}-{seed}"
        obs = receipt["observations"][tag]
        info = seal.document(root/"emissions"/tag/"summary.json", obs["summary"])
        check(obs["files"] == info["files"], "Unexpected file set")
        models.append(arrays(root, tag, info))
    return timing.pack({w:[x[w] for x in models] for w in pilot.BUCKETS})


def predictions(rows, key):
    result = []
    for item in rows:
        values, _ = replay.order.logical(item["raw"][key])
        result.append(dict(bucket=item["bucket"], slot=item["slot"], ids=values))
    return replay.serialize(result)


def apply(lab, pin, run, arm, engine):
    check(arm in metrics.ARMS and engine in ("native", "python"), "Unknown arm or decoder")
    folder = lab/"variation61"/engine/arm
    check(not folder.exists() and not folder.is_symlink() and not any(
        (d/".git").exists() for d in folder.resolve().parents), "Fresh private directory required")
    doc = evidence(lab, pin, run)
    blocks = triples(lab, doc, arm)
    lm = beam.fit_lm(lab/"lines47/fit")
    prior = native.Prior(lm)
    check(lm.lines == 11234 and prior.hash == PRIOR, "Changed character prior")
    started = datetime.now(timezone.utc).isoformat()
    if engine == "native":
        with native.compiled() as (lib, _):
            tick = perf_counter()
            winning = [r for block in blocks for r in native.decode(lib, block, prior, 4)]
            seconds = perf_counter()-tick
    else:
        tick = perf_counter()
        winning = [beam.decode(list(x), lm) for block in blocks for x in block]
        seconds = perf_counter()-tick
    slots = [(w, j) for w, n in pilot.BUCKETS.items() for j in range(n)]
    check(len(winning) == 702 and all(set(r) == set(replay.KEYS) for r in winning), "Decoder omitted paths")
    rows = [dict(bucket=w, slot=j, raw=r) for (w, j), r in zip(slots, winning, strict=True)]
    folder.mkdir(mode=0o700, parents=True)
    files = {"traces":save(folder/"traces.jsonl", replay.serialize(rows))}
    for name, key in NAMES.items():
        files[name] = save(folder/(name+".jsonl"), predictions(rows, key))
    for seed in study.SEEDS:
        check(files[f"greedy-{seed}"] == doc["observations"][f"{arm}-{seed}"]["files"]["predictions.jsonl"],
              "Greedy data disagree with GPU")
    report = dict(pin=pin, run=run, arm=arm, engine=engine, start=started, n=len(rows), paths=len(rows)*12,
                  triples=timing.timing.fingerprint(blocks), files=files, prior=prior.hash, seconds=seconds,
                  python=sys.version.split()[0], numpy=np.__version__)
    return save(folder/"summary.json", seal.encode(report))


def compare(lab, pin, run):
    doc = inventory(lab, pin)
    root = lab/"variation61"
    check(pilot.pinned(root/"emissions.lock", run) == seal.encode(doc), "Changed observation evidence")
    pairs = {}
    for arm in metrics.ARMS:
        records = {}
        for engine in ("native", "python"):
            folder = root/engine/arm
            path = folder/"summary.json"
            record = seal.document(path, digest(path))
            check(record["pin"] == pin and record["run"] == run and record["engine"] == engine
                  and record["arm"] == arm and record["prior"] == PRIOR and record["n"] == 702
                  and record["paths"] == 8424 and seal.positive(record["seconds"])
                  and set(record["files"]) == {"traces", *NAMES}, "Unexpected decode result")
            files = record["files"]
            rows = list(map(json.loads, pilot.pinned(folder/"traces.jsonl", files["traces"]).splitlines()))
            check(len(rows) == 702 and all(set(r["raw"]) == set(replay.KEYS) for r in rows),
                  "Missing replay path")
            for name, key in NAMES.items():
                check(predictions(rows, key) == pilot.pinned(folder/(name+".jsonl"), files[name]),
                      "Output IDs not explained by stored path")
            for seed in study.SEEDS:
                check(files[f"greedy-{seed}"] == doc["observations"][f"{arm}-{seed}"]["files"]["predictions.jsonl"],
                      "Greedy answer drift")
            records[engine] = dict(summary=digest(path), **record)
        check(all(records["native"][k] == records["python"][k] for k in ("triples", "files")),
              "Native and Python path disagreement")
        pairs[arm] = records
    return doc, pairs


def score(lab, pin, run):
    doc, summaries = compare(lab, pin, run)
    previous = json.loads(pilot.pinned(lab/"scores/lines47.json", replay.PILOT))
    refs = pilot.reference(lab)
    archive = {}
    for seed in study.SEEDS:
        name = f"logical-{seed}"
        path = lab/"lines47/reads"/name/"predictions.jsonl"
        check(digest(path) == previous["runs"][name]["host"]["predictions"], "Wrong archived control")
        archive[f"greedy-{seed}"] = pilot.predictions(refs, path)
    current = {a:{k:pilot.predictions(refs, lab/"variation61/native"/a/(k+".jsonl"))
                  for k in NAMES} for a in metrics.ARMS}
    return dict(evidence=doc, emission_pin=run, decoders=summaries,
                **metrics.score(refs, current, archived=archive))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("freeze", "native", "python", "score"))
    cli.add_argument("lab", type=Path)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--run")
    cli.add_argument("--arm", choices=metrics.ARMS)
    args = cli.parse_args()
    if args.action == "freeze":
        check(not args.run and not args.arm, "Unexpected options")
        print(save(args.lab/"variation61/emissions.lock", seal.encode(inventory(args.lab, args.pin))))
    elif args.action == "score":
        check(args.run and not args.arm, "Require observation pin")
        print(json.dumps(score(args.lab, args.pin, args.run), sort_keys=True, allow_nan=False))
    else:
        check(args.arm and args.run, "Specify the arm and observation pin")
        print(apply(args.lab, args.pin, args.run, args.arm, args.action))
