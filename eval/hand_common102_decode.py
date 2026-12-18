"""Validate full replay, same-slot logits and the two blind searches before reading any labels.

freeze takes the new input digest and six observer digests (control then masked).
native and python each take the emitted lock. review takes that lock and both
decoder digests in order. All operations receive the same private lab root.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

from . import hand_guard98_decode as old

check, seal, obs, save, digest = old.check, old.seal, old.obs, old.save, old.digest
SIZES = old.SIZES
N = sum(SIZES.values())
PROTOCOL = "8fee86ed13b233d15194e5940c43c5ba64e0ae0212468b1e57b692f135703ea5"
PREVIOUS = "2b17440a146e3ad5e60e35df6f4390dce11eb7ca0db6782089f3391c06903340"
OBSERVER = "ca1ea5a8c48acb8cec7c9919899a1082f0b2a9048630ad1e37c878e3680ae3a8"
ORIGINAL = "0102d19e62cec574831a5862f006050fb52faf9fd8e2ff4675c182fc4300952a"
FOLDERS = {"control": "common102-control", "common": "common102"}


def folder(path, names):
    obs._folder(path, names)
    check(all(p.stat().st_nlink == 1 for p in path.iterdir()), "Shared files in private inventory")


def images(path, pin, version):
    """The intervention retains the original sequence, even if some new images coincide."""
    folder(path, ["hashes.json", *(f"images_{w}.npy" for w in SIZES)])
    check(obs._sha(pin) and (path/"hashes.json").stat().st_size <= 2048, "Bad input inventory")
    raw = obs.pilot.pinned(path/"hashes.json", pin)
    doc = json.loads(raw, object_pairs_hook=obs.pilot.unique)
    result, buckets = {}, []
    for (w, n), row in zip(SIZES.items(), doc["buckets"], strict=True):
        h = row["sha256"]
        check(obs._sha(h), "Invalid blind input hash")
        buckets.append(dict(width=w, n=n, sha256=h))
        a = obs._array(path/f"images_{w}.npy", h, (n, 48, w), "|u1")
        check((a[:, :, :8] == 255).all() and (a[:, :, -8:] == 255).all(), "Changed margins")
        result[w] = a
    want = dict(version=version, n=N, buckets=buckets)
    check(raw == (json.dumps(want, sort_keys=True, separators=(",", ":"))+"\n").encode(), "Wrong blind layout")
    return result


def check_summary(archived, info, arm, pin, source, sources):
    """Bind non-variable fields, including the deterministic probe, to the verified original."""
    fixed = dict(archived, inputs=pin, source=source, sources=sources)
    variable = {*obs.COSTS, "elapsed_seconds", "start", "batches", "max_rss_kib"}
    if arm == "common":
        variable.update(("files", "malformed"))
    check(info.keys() == fixed.keys() and info["files"].keys() == archived["files"].keys()
          and all(map(obs._sha, info["files"].values()))
          and seal.encode(dict(fixed, **{k:info[k] for k in variable})) == seal.encode(info),
          "Wrong model, configuration, input, probe or replay")
    return old.times(info, SIZES)


def collect(lab, arm, pins, inputs, baseline):
    root = lab/FOLDERS[arm]
    obs._private(root, True)
    path = root/"emissions"
    obs._private(path, True)
    check({p.name for p in path.iterdir()} == set(obs.TAGS), "Wrong observer set")
    sources = baseline["sources"].copy()
    source = old.OBSERVER
    if arm == "common":
        sources.update({"COMMON102.md":PROTOCOL, "observe102.py":OBSERVER})
        source = OBSERVER
    check(all(digest(seal.CODE/k) == h for k,h in sources.items()), "Changed source")
    runs, tables, end = {}, [], None
    for tag, pin in zip(obs.TAGS, pins, strict=True):
        archived = seal.document(lab/"guard98/emissions"/tag/"summary.json", baseline["runs"][tag]["summary"])
        run = path/tag
        folder(run, ("summary.json", *archived["files"]))
        doc = seal.document(run/"summary.json", pin)
        costs, (begin, stop) = check_summary(archived, doc, arm, inputs, source, sources)
        check(end is None or end < begin, "Overlapping or reordered observer runs")
        end = stop
        tables.append(obs.inspect(run, doc, SIZES))
        runs[tag] = dict(summary=pin, files=doc["files"], times=costs, probe=doc["probe_sha256"])
    return dict(runs=runs, sources=sources, inputs=inputs), tables


def parity(x, y, control, masked, sizes):
    """Compare byte strings, including signed zeroes. Repeated new pixels retain separate slots."""
    total = Counter()
    for w, n in sizes.items():
        seen = {}
        for i in range(n):
            same = x[w][i].tobytes() == y[w][i].tobytes()
            total["unchanged" if same else "changed"] += 1
            key = sha256(y[w][i]).digest()
            first = seen.setdefault(key, i)
            if first != i:
                check(y[w][first].tobytes() == y[w][i].tobytes(), "Conflicting raster bytes")
                total["repeated"] += 1
            for a, b in zip(control, masked, strict=True):
                equal = a[w][i].tobytes() == b[w][i].tobytes()
                if same:
                    check(equal, "Unmodified slot changed logits")
                    total["unchanged_bytes"] += a[w][i].nbytes
                else:
                    total["equal_after_mask"] += int(equal)
                if first != i:
                    total["repeated_logit_differences"] += int(b[w][first].tobytes() != b[w][i].tobytes())
                total["control_bytes"] += a[w][i].nbytes
                total["comparisons"] += 1
    return {key:total[key] for key in ("unchanged","changed","repeated","unchanged_bytes",
            "equal_after_mask","repeated_logit_differences","control_bytes","comparisons")}


def inventory(lab, inputs, pins):
    obs._private(lab, True)
    check(not any(os.path.lexists(p/".git") for p in (lab, *lab.parents))
          and digest(Path(old.__file__)) == PREVIOUS and len(pins) == len(set(pins)) == 6
          and all(map(obs._sha, pins)) and N == 1409, "Bad control or observation pins")
    baseline, archived = old.sealed(lab, ORIGINAL)
    check(not set(pins) & {r["summary"] for r in baseline["runs"].values()}, "Missing fresh replay")
    x = images(lab/"guard98/inputs", old.INPUTS, "hand-rows74-blind-v1")
    y = images(lab/"common102/inputs", inputs, "hand-common102-blind-v1")
    control, repeat = collect(lab, "control", pins[:3], old.INPUTS, baseline)
    for first, second in zip(archived, repeat, strict=True):
        for w in SIZES:
            check(memoryview(first[w]).cast("B") == memoryview(second[w]).cast("B"), "Control bytes changed")
    common, masked = collect(lab, "common", pins[3:], inputs, baseline)
    proof = parity(x, y, repeat, masked, SIZES)
    check(proof["comparisons"] == N*3 and proof["changed"] > 0 and proof["unchanged"] > 0,
          "Incomplete or empty intervention")
    return dict(source=digest(Path(__file__)), original=ORIGINAL, control=control, common=common,
                prior=baseline["prior"], compiled=baseline["compiled"], reference=baseline["reference"],
                protocol=PROTOCOL, previous=PREVIOUS, proof=proof), masked


def sealed(lab, pin):
    path = lab/"common102/emissions.lock"
    obs._private(path)
    original = seal.document(path, pin)
    pins = [original[arm]["runs"][tag]["summary"] for arm in FOLDERS for tag in obs.TAGS]
    data, tables = inventory(lab, original["common"]["inputs"], pins)
    check(seal.encode(data) == seal.encode(original), "Altered emissions receipt")
    return data, tables


def decode(lab, mode, pin):
    check(mode in old.ENGINES, "Wrong search")
    data, tables = sealed(lab, pin)
    blocks = obs._blocks(tables, SIZES)
    lm, _, weighted = obs._prior(lab)
    if mode == "native":
        priors = old.unweighted(), weighted
        with old.engine.compiled() as (lib, _):
            start = perf_counter()
            answers = [x for block in blocks for x in old.compiled_paths(lib, block, priors)]
            seconds = perf_counter()-start
        check(weighted.fingerprint() == data["prior"], "Modified prior")
    else:
        start = perf_counter()
        with mp.get_context("fork").Pool(4, initializer=obs.old.initialize, initargs=(lm,)) as pool:
            answers = [x for group in pool.imap(obs.old.batch_reference, blocks, chunksize=1) for x in group]
        seconds = perf_counter()-start
    rows = [dict(bucket=w, slot=i, raw=x) for (w,i),x in zip(obs._slots(SIZES), answers, strict=True)]
    counts = old.markers(rows, data["common"]["runs"], SIZES)
    path = lab/"common102"/mode
    path.mkdir(mode=0o700)
    traces = save(path/"traces.jsonl", obs.replay.serialize(rows))
    return save(path/"summary.json", seal.encode(old.metadata(mode, pin, seconds, traces, counts)))


def review(lab, pin, native, python):
    check(native != python and all(map(obs._sha, (native, python))), "Need both decoder pins")
    data, _ = sealed(lab, pin)
    results = {}
    for mode, receipt in zip(old.ENGINES, (native, python), strict=True):
        path = lab/"common102"/mode
        folder(path, ("summary.json", "traces.jsonl"))
        doc = seal.document(path/"summary.json", receipt)
        rows = obs._rows(path/"traces.jsonl", doc["traces"], N)
        counts = old.markers(rows, data["common"]["runs"], SIZES)
        expected = old.metadata(mode, pin, doc["seconds"], doc["traces"], counts)
        check(seal.encode(expected) == seal.encode(doc), "Changed search metadata")
        results[mode] = dict(summary=receipt, **doc)
    check(len({r["traces"] for r in results.values()}) == 1, "Paths disagree")
    return dict(observations=data, emissions=pin, results=results), rows


def verified(lab, pin):
    path = lab/"common102/decoded.lock"
    obs._private(path)
    data = seal.document(path, pin)
    doc, traces = review(lab, data["emissions"], *(data["results"][m]["summary"] for m in old.ENGINES))
    check(seal.encode(doc) == seal.encode(data), "Different path receipt")
    return doc, traces


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("mode", choices=("freeze", *old.ENGINES, "review"))
    cli.add_argument("pins", nargs="+")
    args = cli.parse_args()
    root = args.lab/"common102"
    if args.mode == "freeze":
        inputs, *pins = args.pins
        doc, _ = inventory(args.lab, inputs, pins)
        print(save(root/"emissions.lock", seal.encode(doc)))
    elif args.mode == "review":
        doc, _ = review(args.lab, *args.pins)
        print(save(root/"decoded.lock", seal.encode(doc)))
    else:
        pin, = args.pins
        print(decode(args.lab, args.mode, pin))
