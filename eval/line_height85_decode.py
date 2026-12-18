"""Seal all six blind emission sets, compare two independent decoders, then expose aggregate counts."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __package__:
    from . import line_variation_decode as old, line_height85_metrics as metrics, line_height85_seal as seal
else:
    import line_variation_decode as old
    import line_height85_metrics as metrics
    import line_height85_seal as seal

check,digest,encode = seal.check,seal.digest,seal.encode
study,replay,beam,timing,native,pilot = old.study,old.replay,old.beam,old.timing,old.native,old.pilot
OBSERVER = "636e9b4cd7adf2490bb8d95c02d810fe87f1ef5a812d2bea11b5cd90b200eb88"
RESULTS = "525a156b1153102bd98ac56b905feaeafa47314788ed960cb065d977ac634b5c"
SCRIPTS = {old:"c5d403b8b5174be63323a69c6e2eaae3deb9b5afe47d5d7edf3d6b6610a4ee95",
           metrics:"32820f24730592f00a20e5bdb71e7d639edece780fdb5902cbc1bf40934a26f3",
           seal:"250d7a161a750e3f6708978596a0ecb9b07a23fc4af8821b43ffcd06119f1eb1"}
SLOTS = [(w,i) for w,n in pilot.BUCKETS.items() for i in range(n)]
ENGINES = ("native","python")


def validate(lab,pin):
    root = lab/"height85"
    check(all(digest(Path(m.__file__)) == k for m,k in SCRIPTS.items())
          and set(old.NAMES) == set(metrics.METHODS), "Changed analysis code")
    old.input_lock(lab,seal.ARCHIVE)
    lock = seal.prior.document(root/"models.lock",pin)
    check(encode(lock) == encode(seal.lock(lab,lock["probe"],OBSERVER)), "Unbound training roster")
    return lock


def inventory(lab,pin):
    root = lab/"height85"
    lock = validate(lab,pin)
    train,reports = {},{}
    for tag in seal.TAGS:
        row = seal.prior.document(root/tag/"training.json",lock["models"][tag]["training"])
        end = datetime.fromisoformat(row["start"])+timedelta(seconds=row["elapsed"]-row["prepared_seconds"])
        train[tag] = {k:row[k] for k in ("weights","init","plan","variations","device_rng","seconds","gate_norm",
                     "steps","elapsed","lines_per_second","peak_allocated","peak_reserved")}
        train[tag]["final_loss"] = row["epochs"][-1]["loss"]
    for tag in seal.TAGS:
        arm,seed = tag.split("-")
        sums = study.receipt(root/"emissions",tag,dict(zip(old.FILES,old.FILES)))
        info = seal.prior.document(root/"emissions"/tag/"summary.json",sums["summary.json"])
        head = dict(source=OBSERVER, lock=pin, tag=tag, pins=lock["models"][tag], env=lock["env"],
                    loader=lock["loader"], emitter=lock["emitter"], inputs=lock["inputs"], arm="logical",
                    seed=int(seed), condition=arm, dtype="float32", tf32=False, n=702, batch=32,
                    files={name:sums[name] for name in old.FILES[1:]})
        check(encode({k:info[k] for k in head}) == encode(head), "Changed emission metadata")
        costs = old.batch_times(info)
        start = datetime.fromisoformat(info["start"])
        check(start.tzinfo == timezone.utc and start > end, "Unsealed or out-of-order observation")
        end = start+timedelta(seconds=costs["forward_seconds"]+costs["copy_seconds"])
        old.arrays(root,tag,info)
        reports[tag] = dict(summary=sums["summary.json"],files=info["files"],times=costs,
                            host=digest(root/"emissions"/(tag+".hashes")))
    return dict(lock=pin, source=digest(Path(__file__)), decoder=replay.DECODER, library=native.LIBRARY,
                prior=old.PRIOR, training=train, observations=reports)


def evidence(lab,pin,run):
    doc = seal.prior.document(lab/"height85/emissions.lock",run)
    check(doc["lock"] == pin and doc["source"] == digest(Path(__file__)), "Wrong emission seal")
    validate(lab,pin)
    return doc


def triples(root,doc,arm):
    models = []
    for seed in study.SEEDS:
        tag = f"{arm}-{seed}"
        obs = doc["observations"][tag]
        info = seal.prior.document(root/"emissions"/tag/"summary.json",obs["summary"])
        check(obs["files"] == info["files"], "Unexpected raw inventory")
        models.append(old.arrays(root,tag,info))
    return timing.pack({w:[x[w] for x in models] for w in pilot.BUCKETS})


def markers(rows):
    check(len(rows) == len(SLOTS) == 702, "Missing or extra paths")
    totals = dict.fromkeys(replay.KEYS,0)
    for r,(w,j) in zip(rows,SLOTS,strict=True):
        check(type(r) is dict and r.keys() == {"raw","bucket","slot"} and type(r["bucket"]) is type(r["slot"]) is int
              and (r["bucket"],r["slot"]) == (w,j) and type(r["raw"]) is dict
              and r["raw"].keys() == set(replay.KEYS), "Incorrect path order or keys")
        for k,ids in r["raw"].items():
            check(type(ids) is list and len(ids) <= w//4 and all(type(v) is int and 0 < v < 165 for v in ids),
                  "Unexpected decoded path")
            _,bad = replay.order.logical(ids)
            totals[k] += bad
    return totals


def apply(lab,pin,run,arm,engine):
    check(arm in metrics.ARMS and engine in ENGINES, "Unknown arm or decoder")
    root = lab/"height85"
    folder = root/engine/arm
    check(not os.path.lexists(folder) and folder.resolve() == folder.absolute(), "Expect fresh private output")
    doc = evidence(lab,pin,run)
    blocks = triples(root,doc,arm)
    lm = beam.fit_lm(lab/"lines47/fit")
    prior = native.Prior(lm)
    check(lm.lines == 11234 and prior.hash == old.PRIOR, "Changed character prior")
    started = datetime.now(timezone.utc).isoformat()
    if engine == "native":
        with native.compiled() as (lib,_):
            tick = perf_counter()
            winners = [r for block in blocks for r in native.decode(lib,block,prior,4)]
            seconds = perf_counter()-tick
    else:
        tick = perf_counter()
        winners = [beam.decode(list(x),lm) for block in blocks for x in block]
        seconds = perf_counter()-tick
    rows = [dict(bucket=w,slot=i,raw=r) for (w,i),r in zip(SLOTS,winners,strict=True)]
    counts = markers(rows)
    folder.mkdir(mode=0o700,parents=True)
    files = {"traces":old.save(folder/"traces.jsonl",replay.serialize(rows))}
    for name,key in old.NAMES.items():
        files[name] = old.save(folder/(name+".jsonl"),old.predictions(rows,key))
    for s in study.SEEDS:
        check(files[f"greedy-{s}"] == doc["observations"][f"{arm}-{s}"]["files"]["predictions.jsonl"],
              "Greedy paths disagree with GPU")
    report = dict(pin=pin, run=run, arm=arm, engine=engine, start=started, n=len(rows), paths=len(rows)*12,
                  triples=timing.timing.fingerprint(blocks), files=files, prior=prior.hash, seconds=seconds,
                  markers=counts,python=sys.version.split()[0],numpy=np.__version__)
    return old.save(folder/"summary.json",encode(report))


def record(root,arm,engine,receipt,doc,pin,run):
    folder = root/engine/arm
    r = seal.prior.document(folder/"summary.json",receipt)
    check(r["pin"] == pin and r["run"] == run and r["engine"] == engine and r["arm"] == arm
          and r["prior"] == old.PRIOR and r["n"] == 702 and r["paths"] == 8424
          and seal.prior.positive(r["seconds"]) and set(r["files"]) == {"traces",*old.NAMES},
          "Unexpected decode result")
    files = r["files"]
    raw = pilot.pinned(folder/"traces.jsonl",files["traces"])
    rows = [json.loads(x,object_pairs_hook=pilot.unique) for x in raw.splitlines()]
    check(raw == replay.serialize(rows) and markers(rows) == r["markers"], "Changed trace or marker count")
    for name,key in old.NAMES.items():
        check(old.predictions(rows,key) == pilot.pinned(folder/(name+".jsonl"),files[name]),
              "Output IDs do not match raw path")
    for seed in study.SEEDS:
        check(files[f"greedy-{seed}"] == doc["observations"][f"{arm}-{seed}"]["files"]["predictions.jsonl"],
              "Greedy answer drift")
    return dict(summary=receipt,**r)


def compare(lab,pin,run,pins):
    doc = inventory(lab,pin)
    root = lab/"height85"
    check(pilot.pinned(root/"emissions.lock",run) == encode(doc) and len(set(pins)) == len(pins) == 4,
          "Changed observation evidence or missing decoder pins")
    pairs = {}
    for j,arm in enumerate(metrics.ARMS):
        records = {e:record(root,arm,e,pins[2*j+k],doc,pin,run) for k,e in enumerate(ENGINES)}
        check(all(records["native"][k] == records["python"][k] for k in ("triples","files","markers"))
              and records["native"]["triples"] == timing.timing.fingerprint(triples(root,doc,arm)),
              "Native and Python path or input disagreement")
        pairs[arm] = records
    return doc,pairs


def score(lab,pin,run,pins):
    doc,decoders = compare(lab,pin,run,pins)
    previous = json.loads(pilot.pinned(lab/"scores/variation61.json",RESULTS))
    prior = previous["decoders"]["both"]["native"]
    check(prior["pin"] == seal.ARCHIVE, "Wrong archived controls")
    refs = pilot.reference(lab)
    archive = {}
    for k in old.NAMES:
        path = lab/"variation61/native/both"/(k+".jsonl")
        check(digest(path) == prior["files"][k], "Different archived stream")
        archive[k] = pilot.predictions(refs,path)
    current = {a:{k:pilot.predictions(refs,lab/"height85/native"/a/(k+".jsonl"))
                  for k in old.NAMES} for a in metrics.ARMS}
    result = metrics.score(refs,current,archived=archive)
    for scope,groups in result["archived"].items():
        for method,row in groups.items():
            check(encode(row["baseline"]) == encode(previous["scopes"][scope][method]["arms"]["both"]),
                  "Historical score mismatch")
    return dict(evidence=doc,emission_pin=run,decoders=decoders,previous=RESULTS,**result)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("action",choices=("freeze",*ENGINES,"score"))
    cli.add_argument("lab",type=Path)
    cli.add_argument("--pin",required=True)
    cli.add_argument("--run")
    cli.add_argument("--arm",choices=metrics.ARMS)
    cli.add_argument("--receipts",nargs=4,help="Uniform native, Uniform Python, Adaptive native, Adaptive Python")
    args = cli.parse_args()
    if args.action == "freeze":
        check(not any((args.arm,args.run,args.receipts)), "No decoder options at freeze")
        print(old.save(args.lab/"height85/emissions.lock",encode(inventory(args.lab,args.pin))))
    elif args.action == "score":
        check(args.run and args.receipts and not args.arm,"Missing receipts")
        print(json.dumps(score(args.lab,args.pin,args.run,args.receipts),sort_keys=True,allow_nan=False))
    else:
        check(args.arm and args.run and not args.receipts,"Missing arm or emission lock")
        print(apply(args.lab,args.pin,args.run,args.arm,args.action))
