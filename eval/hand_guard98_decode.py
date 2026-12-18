"""Seal the blind CPU observations, decode independently, then seal exact path agreement.

All actions take a private lab root and a mode. Supply three observation
summary digests to freeze, the emitted lock to native and python, and
that lock plus both decode summary digests in that order to review.
No layout links, text references or prior diagnostic answers are read.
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

from . import hand_observe74 as obs

check, digest, save, seal = obs.check, obs.digest, obs.save, obs.seal
beam, engine = obs.beam, obs.ensemble
INPUTS = "0ff8918d55bf3ba36a66d34de5c6f7498217126ed7a732da12b2bba83268e0e4"
OBSERVER = "6f60b9bc04616e3ca02fd52ad73f9cac3e67d2c62012c4ed4ac9fbced13abb3a"
PROTOCOL = "d5f8c7d5e9827f8880c6b75b21bb7c051109c22b2bb926566cc220d70c5e3a13"
SIZES = {512: 407, 768: 836, 1024: 162, 1280: 4}
ENGINES = ("native", "python")
ENV = dict(device="cpu", threads=4, interop_threads=1, deterministic=True, mkl=True, mkldnn=True,
           tf32=False, conv_tf32=False, dtype="float32", torch="2.6.0+cu124", numpy="2.5.1",
           safetensors="0.8.0", python="3.12.3")


def blind(root):
    obs._private(root, True)
    check(not any(os.path.lexists(p/".git") for p in (root, *root.parents)), "Require private lab")
    path = root/"inputs"
    obs._folder(path, ["hashes.json", *(f"images_{w}.npy" for w in SIZES)])
    # The externally pinned compact receipt fixes widths, lengths, order and image digests.
    doc = json.loads(obs.pilot.pinned(path/"hashes.json", INPUTS), object_pairs_hook=obs.pilot.unique)
    check(doc["version"] == "hand-rows74-blind-v1" and doc["n"] == sum(SIZES.values())
          and [(x["width"], x["n"]) for x in doc["buckets"]] == list(SIZES.items()), "Different blind panel")
    for row in doc["buckets"]:
        w, n = row["width"], row["n"]
        a = obs._array(path/f"images_{w}.npy", row["sha256"], (n, 48, w), "|u1")
        hashes = [sha256(img).digest() for img in a]
        check(hashes == sorted(set(hashes)) and (a[:, :, :8] == 255).all() and (a[:, :, -8:] == 255).all(),
              "Changed padding or slot order")


def history(lab):
    code = {obs: "f294bc66d9cc7fbc3256a5969853a39e9ccf5887b587e8b0f31ab8b70d44f031",
            **obs.SOURCES, **obs.previous.SCRIPTS}
    check(all(digest(Path(m.__file__)) == h for m, h in code.items())
          and digest(Path(beam.__file__)) == obs.replay.DECODER and engine.ref is beam
          and digest(engine.SOURCE) == engine.NATIVE and beam.BEAM == 16
          and beam.FIT_PIN == seal.FIT and beam.SEEDS == (1217, 1218, 1219), "Decoder drift")
    root = lab/"variation61"
    lock = seal.document(root/"models.lock", obs.LOCK)
    for tag in obs.TAGS:
        probes = {k:digest(root/tag/name) for k, name in seal.FILES.items()}
        check(probes == lock["models"][tag], "Changed Both checkpoint")
    source = {"GUARD98.md": PROTOCOL, "observe98.py": OBSERVER, "emit_rows74.py": obs.OBSERVER,
              "emit_variation.py": lock["observer"], "emit_line.py": lock["emitter"],
              "read_line.py": lock["loader"], "line_crnn.py": lock["scripts"]["line_crnn.py"],
              "order.py": lock["scripts"]["order.py"]}
    check(all(digest(seal.CODE/f) == h for f, h in source.items()), "Changed reader source")
    return lock, source


def times(info, sizes):
    rows = info["batches"]
    plan = [(w, min(32, n-i)) for w, n in sizes.items() for i in range(0, n, 32)]
    check(type(rows) is list and len(plan) == len(rows) and all(
          type(b) is dict and b.keys() == {"width","n","seconds","copy_seconds"}
          and type(b["width"]) is type(b["n"]) is int and (b["width"], b["n"]) == shape
          and seal.positive(b["seconds"]) and seal.positive(b["copy_seconds"])
          for b, shape in zip(rows, plan, strict=True)), "CPU batch schedule changed")
    costs = {k: info[k] for k in obs.COSTS}
    forward = math.fsum(b["seconds"] for b in rows)
    copy = math.fsum(b["copy_seconds"] for b in rows)
    check(all(seal.positive(v) for v in costs.values()) and seal.positive(info["elapsed_seconds"])
          and info["elapsed_seconds"] >= math.fsum(costs.values()) + forward + copy
          and type(info["max_rss_kib"]) is int and info["max_rss_kib"] > 0
          and type(info["malformed"]) is int and info["malformed"] >= 0 and obs._sha(info["probe_sha256"]),
          "Invalid CPU cost or probe")
    start = datetime.fromisoformat(info["start"])
    check(start.tzinfo == timezone.utc and start.isoformat() == info["start"], "Invalid CPU clock")
    # Also include validation and output time. Start follows the timed
    # preparation and probe. Parent process exit receipts are separate.
    begin = start-timedelta(seconds=math.fsum(costs.values()))
    span = (begin, begin+timedelta(seconds=info["elapsed_seconds"]))
    return dict(**costs, forward=forward, copy=copy, elapsed=info["elapsed_seconds"],
                max_rss_kib=info["max_rss_kib"], malformed=info["malformed"]), span


def inventory(lab, pins):
    check(len(set(pins)) == len(pins) == 3 and all(map(obs._sha, pins)), "Need three observer receipts")
    root = lab/"guard98"
    blind(root)
    lock, sources = history(lab)
    folder = root/"emissions"
    obs._private(folder, True)
    check({p.name for p in folder.iterdir()} == set(obs.TAGS), "Unexpected observer set")
    names = ["predictions.jsonl", "paths.jsonl", *(f"logits_{w}.npy" for w in SIZES)]
    runs, tables, end = {}, [], None
    for tag, pin in zip(obs.TAGS, pins, strict=True):
        path = folder/tag
        obs._folder(path, ["summary.json", *names])
        info = seal.document(path/"summary.json", pin)
        fixed = dict(arm="logical", condition="both", seed=int(tag[-4:]), tag=tag, env=ENV,
                     lock=obs.LOCK, pins=lock["models"][tag], inputs=INPUTS, sources=sources,
                     source=OBSERVER, previous_inputs=lock["inputs"], previous_observer=lock["observer"],
                     loader=lock["loader"], emitter=lock["emitter"], tf32=False, dtype="float32",
                     batch=32, n=sum(SIZES.values()))
        variable = {*obs.COSTS, "max_rss_kib", "elapsed_seconds", "batches", "malformed",
                    "probe_sha256", "start", "files"}
        check(info.keys() == fixed.keys() | variable and seal.encode({k:info[k] for k in fixed}) == seal.encode(fixed)
              and info["files"].keys() == set(names) and all(map(obs._sha, info["files"].values())),
              "Different model, code, panel or environment")
        costs, (begin, stop) = times(info, SIZES)
        check(end is None or begin > end, "Out of order CPU observation")
        end = stop
        tables.append(obs.inspect(path, info, SIZES))
        runs[tag] = dict(summary=pin, files=info["files"], times=costs, probe=info["probe_sha256"])
    check(len({v["probe"] for v in runs.values()}) == 3, "Repeated observer probe")
    return dict(source=digest(Path(__file__)), lock=obs.LOCK, sources=sources, inputs=INPUTS,
                runs=runs, order=list(obs.TAGS), counts={str(k):v for k,v in SIZES.items()},
                prior=obs.previous.PRIOR, reference=obs.replay.DECODER, compiled=engine.LIBRARY), tables


def sealed(lab, pin):
    path = lab/"guard98/emissions.lock"
    obs._private(path)
    original = seal.document(path, pin)
    data, tables = inventory(lab, [original["runs"][tag]["summary"] for tag in obs.TAGS])
    check(seal.encode(original) == seal.encode(data), "Changed observations")
    return data, tables


def unweighted():
    """An all-zero additive score for every extension, with a single root context."""
    lm = beam.CharacterLM([b"\x01"])
    lm._table = {b"": np.zeros(164, np.float64)}
    prior = engine.Prior(lm)
    check(prior.keys.tolist() == [0] and not prior.terms.any() and not prior.maxima.any(), "Nonzero prior")
    return prior


def compiled_paths(lib, batch, priors):
    """Run the fixed 384-frame full-scan engine on three components and their mixture."""
    engine.validate(batch)
    trace = [[beam.log_probs(x) for x in triple] for triple in batch]
    result = [dict() for _ in batch]
    for j, suffix in enumerate(("-1217", "-1218", "-1219", "")):
        logp = np.stack([row[j] if suffix else beam.combine(row) for row in trace])
        for i, row in enumerate(result):
            if suffix:
                row["logical"+suffix] = beam.greedy(batch[i, j])
            else:
                row["greedy"] = beam.greedy(logp[i])
        for key, prior in zip(("beam", "beam_lm"), priors, strict=True):
            ids, sizes, _ = engine.search(lib, logp, prior, 4, full_scan=True, ranks=1)
            for i, row in enumerate(result):
                row[key+suffix] = ids[i, 0, :sizes[i, 0]].tolist()
    return result


def markers(rows, runs, sizes):
    obs._traces(rows, runs, sizes)
    return {k:sum(obs.replay.order.logical(x["raw"][k])[1] for x in rows) for k in obs.replay.KEYS}


def metadata(mode, pin, seconds, traces, counts):
    check(mode in ENGINES and seal.positive(seconds) and obs._sha(traces), "Invalid decode receipt")
    n = sum(SIZES.values())
    return dict(mode=mode, pin=pin, seconds=seconds, traces=traces, malformed=counts,
                n=n, paths=n*len(obs.replay.KEYS), prior=obs.previous.PRIOR, workers=4,
                python=sys.version.split()[0], numpy=np.__version__)


def decode(lab, pin, mode):
    data, tables = sealed(lab, pin)
    blocks = obs._blocks(tables, SIZES)
    lm, _, weighted = obs._prior(lab)
    if mode == "native":
        priors = unweighted(), weighted
        with engine.compiled() as (lib, _):
            tick = perf_counter()
            answers = [x for b in blocks for x in compiled_paths(lib, b, priors)]
            seconds = perf_counter()-tick
        check(weighted.fingerprint() == obs.previous.PRIOR, "Changed character prior")
    else:
        check(mode == "python", "Wrong decoder")
        tick = perf_counter()
        with mp.get_context("fork").Pool(4, initializer=obs.old.initialize, initargs=(lm,)) as pool:
            answers = [x for group in pool.imap(obs.old.batch_reference, blocks, chunksize=1) for x in group]
        seconds = perf_counter()-tick
    rows = [dict(bucket=w, slot=i, raw=x) for (w,i),x in zip(obs._slots(SIZES), answers, strict=True)]
    counts = markers(rows, data["runs"], SIZES)
    folder = lab/"guard98"/mode
    folder.mkdir(mode=0o700)
    traces = save(folder/"traces.jsonl", obs.replay.serialize(rows))
    return save(folder/"summary.json", seal.encode(metadata(mode, pin, seconds, traces, counts)))


def review(lab, pin, receipts):
    check(len(set(receipts)) == len(receipts) == 2 and all(map(obs._sha, receipts)), "Need two decodes")
    data, _ = sealed(lab, pin)
    results = {}
    for mode, receipt in zip(ENGINES, receipts, strict=True):
        path = lab/"guard98"/mode
        obs._folder(path, ("summary.json", "traces.jsonl"))
        doc = seal.document(path/"summary.json", receipt)
        rows = obs._rows(path/"traces.jsonl", doc["traces"], sum(SIZES.values()))
        counts = markers(rows, data["runs"], SIZES)
        expected = metadata(mode, pin, doc["seconds"], doc["traces"], counts)
        check(seal.encode(expected) == seal.encode(doc), "Changed decode metadata")
        results[mode] = dict(summary=receipt, **doc)
    check(len({d["traces"] for d in results.values()}) == 1, "Decoded paths disagree")
    return dict(observations=data, emissions=pin, results=results), rows


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("mode", choices=("freeze", *ENGINES, "review"))
    cli.add_argument("pins", nargs="+")
    args = cli.parse_args()
    root = args.lab/"guard98"
    if args.mode == "freeze":
        print(save(root/"emissions.lock", seal.encode(inventory(args.lab, args.pins)[0])))
    elif args.mode == "review":
        doc, _ = review(args.lab, args.pins[0], args.pins[1:])
        print(save(root/"decoded.lock", seal.encode(doc)))
    else:
        pin, = args.pins
        print(decode(args.lab, pin, args.mode))
