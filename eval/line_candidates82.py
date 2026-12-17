"""Freeze all sixteen paths from the existing three-reader search. No reference text is opened."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from . import line_variation_decode as old
else:
    import line_variation_decode as old
import weights80

pilot, seal, check = old.pilot, old.seal, old.check
search, mixture = weights80.search, weights80.old.cpu
encode, digest, pinned = seal.encode, old.digest, pilot.pinned
GOLD = "ba4a1d1f1215aedc619a3faf08ec5a4a7f7b1f1b7350535f95f3e503e4ee21d7"
LOCK = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
EMIT = "bf6ad38f1c6b374708f3043c2c023ec0087074baeff59597d87a92e5221fc1ab"
TRAIN = {
    "fit_prior82.py": "9354e4979729a44d3fc94708671a845e7156a842fe683b3e9d5933d64efe3d72",
    "recurrent82.py": "4e5f39c007c8f2955f59e3e113a596b16e751477c952d606dbb0b931077525a0",
    "RERANK82.md": "f8fa9ecc7ac0295568e9821e70d5354e64ac6f468409504cfa24344c92465e1c",
    "ctc_beam.py": "424d699c057a20008ba8b4cadb8b32c51f6ca9e3089143d5353e21d5e5648a2a",
}
PINS = {old: "c5d403b8b5174be63323a69c6e2eaae3deb9b5afe47d5d7edf3d6b6610a4ee95",
        weights80: "d007a37cf808b5b27d1587810ba117293d686ff65bf07c633fbea7e36b16c01f",
        weights80.old: "89dbe50e8dcaccb9f056496a121799cf5833f828f16da4a35993ae9ba073bb24"}
SLOTS = [(w,i) for w,n in pilot.BUCKETS.items() for i in range(n)]


def sha(data):
    return sha256(data).hexdigest()


def private(path, directory=False):
    check(path.resolve() == path.absolute() and (path.is_dir() if directory else path.is_file())
          and path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077
          and not any((p/".git").exists() for p in (path, *path.resolve().parents)),
          "Expected a private path outside Git")


def model_lock(folder, pin):
    """Check all final state and code commitments before looking at any paths."""
    private(folder, True)
    manifest = seal.document(folder/"models.lock", pin)
    check(manifest["sources"] == TRAIN and manifest["seeds"] == [1217, 1218, 1219] and
          len(set(manifest["pins"])) == len(set(manifest["states"])) == 3 and
          all(digest(seal.CODE/k) == v for k,v in TRAIN.items()), "Different neural model plan")
    for seed, receipt, state in zip(manifest["seeds"], manifest["pins"], manifest["states"], strict=True):
        source = folder/str(seed)
        private(source, True)
        doc = seal.document(source/"summary.json", receipt)
        cfg = doc["config"]
        check(cfg["sources"] == TRAIN and cfg["seed"] == seed and cfg["fit"] == seal.FIT and
              cfg["steps"] == 1840 and doc["final"] == state and
              digest(source/"final.safetensors") == doc["weights"], "Changed neural fit")
    return manifest


def inspect(row, slot):
    check((row["bucket"], row["slot"]) == slot and type(row["bucket"]) is type(row["slot"]) is int
          and row.keys() == {"bucket", "slot", "paths", "scores", "logp"}, "Unexpected row")
    paths, scores, base = row["paths"], row["scores"], row["logp"]
    check(all(type(x) is list and len(x) == 16 for x in (paths,scores,base))
          and all(type(x) is float and math.isfinite(x) for x in scores), "Invalid score vector")
    for path, terms in zip(paths, base, strict=True):
        check(type(path) is list and type(terms) is list and len(path) == len(terms) <= slot[0]//4
              and all(type(x) is int and 1 <= x <= 164 for x in path)
              and all(type(x) is float and -math.inf < x <= 0 for x in terms), "Invalid path or prior")
    check(len(set(map(bytes, paths))) == 16 and sorted(range(16), key=lambda j:
          (-scores[j], len(paths[j]), paths[j])) == list(range(16)), "Repeated or unsorted candidates")


def packed(slot, ids, sizes, scores, prior):
    """Recover ln(p) from the exact four-gram extension weights, before any marker interpretation."""
    paths, logp = [], []
    for raw, length in zip(ids, sizes, strict=True):
        check(not raw[length:].any(), "Nonzero path padding")
        path = bytes(raw[:length])
        paths.append(list(path))
        logp.append([float(prior.weights(path[:j])[c-1])/.20-3 for j,c in enumerate(path)])
    row = dict(bucket=slot[0], slot=slot[1], paths=paths, scores=scores.tolist(), logp=logp)
    inspect(row, slot)
    return row


def validate(rows, gold):
    check(len(rows) == len(SLOTS) == 702, "Incomplete candidate inventory")
    for row, slot in zip(rows, SLOTS, strict=True):
        inspect(row, slot)
    winners = [r["paths"][0] for r in rows]
    data = old.replay.serialize([dict(bucket=w, slot=i, ids=old.replay.order.logical(v)[0])
                                for (w,i),v in zip(SLOTS, winners, strict=True)])
    check(old.timing.timing.pinned_output(winners) == gold["raw"] and sha(data) == gold["logical"],
          "Winning path changed")


def generate(lab, models, *, full_scan):
    folder = lab/"rerank82"
    start = perf_counter()
    model_lock(folder, models)
    check(all(digest(Path(k.__file__)) == v for k,v in PINS.items()) and search.old is old.native
          and np.__version__ == "2.5.5", "Use the original CPU decoder")
    gold = seal.document(lab/"combined77/gold.json", GOLD)
    doc = old.evidence(lab, LOCK, EMIT)
    batches = old.triples(lab, doc, "both")
    lm, _, prior = weights80.load(lab/"prior80/weights.bin", audit=True)
    check(doc["prior"] == prior.hash == old.PRIOR and gold["archive"] == EMIT and gold["lock"] == LOCK
          and old.timing.timing.fingerprint(batches) == gold["triples"], "Changed observations")
    rows, seconds = [], 0.
    with search.compiled() as (lib, _):
        setup = perf_counter()-start
        for batch in batches:
            tick = perf_counter()
            arrays = search.search(lib, mixture.mixture(batch, 4), prior, 4, full_scan=full_scan)
            seconds += perf_counter()-tick
            for ids, sizes, scores in zip(*arrays, strict=True):
                rows.append(packed(SLOTS[len(rows)], ids, sizes, scores, lm))
    validate(rows, gold)
    check(old.timing.timing.fingerprint(batches) == gold["triples"], "Changed arrays")
    raw = old.replay.serialize(rows)
    total = perf_counter()-start
    receipt = dict(source=digest(Path(__file__)), gold=GOLD, models=models, candidates=sha(raw),
                   count=len(rows), ranks=16, prior=prior.hash, archive=EMIT, binary=search.LIBRARY)
    return receipt, raw, dict(total=total, setup=setup, search=seconds)


def frozen(lab, models, pin):
    folder = lab/"rerank82"
    model_lock(folder, models)
    doc = seal.document(folder/"candidates.lock", pin)
    gold = seal.document(lab/"combined77/gold.json", GOLD)
    raw = pinned(folder/"candidates.jsonl", doc["candidates"])
    rows = [json.loads(line, object_pairs_hook=pilot.unique) for line in raw.splitlines()]
    check(raw == old.replay.serialize(rows) and doc["models"] == models and doc["source"] == digest(Path(__file__))
          and doc["count"] == 702 and doc["ranks"] == 16 and doc["gold"] == GOLD and doc["archive"] == EMIT
          and doc["prior"] == old.PRIOR and doc["binary"] == search.LIBRARY, "Changed candidates")
    validate(rows, gold)
    return rows, doc


def run(lab, models, pin=None):
    folder = lab/"rerank82"
    data = folder/"candidates.jsonl"
    lock = folder/"candidates.lock"
    if not pin:
        check(not os.path.lexists(data) and not os.path.lexists(lock), "Use a fresh candidate destination")
    receipt, raw, timing = generate(lab, models, full_scan=bool(pin))
    if pin:
        _, doc = frozen(lab, models, pin)
        check(encode(dict(receipt, seconds=doc["seconds"])) == encode(doc) and
              pinned(data, receipt["candidates"]) == raw, "Full scan disagrees with bounded search")
        return pin
    check(old.save(data, raw) == receipt["candidates"], "Candidate write failed")
    return old.save(lock, encode(dict(receipt, seconds=timing)))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--models", required=True)
    cli.add_argument("--verify")
    args = cli.parse_args()
    print(run(args.lab, args.models, args.verify))
