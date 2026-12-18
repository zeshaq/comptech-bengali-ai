"""Seal blind evidence before separately verifying and scoring the new synthetic fields."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path

if __package__:
    from . import reader_amount94_study as glyphs, print_panel96 as panel, print_verify96_metrics as metrics
else:
    import reader_amount94_study as glyphs
    import print_panel96 as panel
    import print_verify96_metrics as metrics

import verify96_data as data

old, check, encode = glyphs.previous, panel.check, glyphs.encode
HERE = Path(__file__).resolve().parent
BASE = "1e6c201738a3c6bc2e1884253c874a78f7c5a390ff0a30380328fc9af5a46c0f"
READER = "b3429df223d7deabafd235813be0b5a7d37d699ac695e886c11de7714527c2df"
PANEL = "f7876f7a93ef36425c102e2d5c9c045571b60ab95185e52aabcc9dc3a2939ba9"
INPUTS = "f69604eb074f765d53c566b9c8e3f12c9e9d69960db5b0549b3deb131b1c0091"
ARRAYS = "210be183417e3fb0152456882c3a711993d5cfac65f4849f52c9ac0774ecb7d2"
TRAIN = "49304459f9e8363e387318f8bbf1cbc4d19e6897152b24b2f2e085e47f5ccd3b"
CPU = dict(device="cpu", threads=4, interop_threads=1, deterministic=True, mkl=True, mkldnn=True,
           tf32=False, conv_tf32=False, dtype="float32", torch="2.6.0+cu124", numpy="2.5.1",
           pillow="12.3.0", safetensors="0.8.0", python="3.12.3")


def sources():
    check(glyphs.source_pin() == READER and glyphs.metrics is metrics.prev and
          data.ALPHABET == metrics.SYMBOLS, "Changed Reader protocol or alphabet")
    additional = {name+".py": data.digest(data.ROOT/(name+".py")) for name in
                  ("read_support91", "train_verify96", "verify96", "read_control96", "read_verify96")}
    fit = {**data.sources(), **{k: v for k, v in additional.items() if k not in
                              {"read_control96.py", "read_verify96.py"}}}
    control = {**old.runs.sources(), "read_control96.py": additional["read_control96.py"],
               "read_support91.py": additional["read_support91.py"]}
    observer = {**fit, **control, "read_verify96.py": additional["read_verify96.py"]}
    common = {**panel.scripts(), **glyphs.scripts(), **observer,
              **{p.name: data.digest(p) for p in (Path(__file__), Path(metrics.__file__))}}
    return dict(fit=fit, control=control, observer=observer, all=common, reader94=READER, base86=glyphs.BASE)


def source_pin():
    return sha256(encode(sources())).hexdigest()


def cost(record, batch, after):
    stamp = datetime.fromisoformat(record["timestamp"])
    times = record["batch_seconds"]
    check(stamp.tzinfo == timezone.utc and stamp.timestamp() > after and type(times) is list
          and len(times) == 8064//batch and all(type(t) is float and math.isfinite(t) and t > 0 for t in times),
          "Incomplete or premature observation")
    return math.fsum(times)


def models(root, pin, code):
    data.private(root)
    lock = data.read(root/"models.lock", pin)
    check(lock.keys() == {"train", "sources", "summaries"} and lock["train"] == TRAIN
          and lock["sources"] == code and len(lock["summaries"]) == 2
          and {p.name for p in root.iterdir()} == {"9601", "9602", "models.lock"}, "Wrong training lock")
    for seed, expected in zip(metrics.CHECKERS, lock["summaries"], strict=True):
        child = root/str(seed)
        data.private(child)
        state = child/"verifier.safetensors"
        data.private(state, False)
        receipt = data.read(child/"summary.json", expected["receipt"])
        check(receipt["train"] == TRAIN and receipt["environment"] == CPU and receipt["sources"] == code
              and receipt["steps"] == 9600 and receipt["batch"] == 64 and receipt["parameters"] == 115921
              and seed == receipt["seed"] and receipt["weights"] == data.digest(state) and
              len(receipt["epochs"]) == 20 and receipt["epochs"][-1]["steps"] == 9600
              and expected == dict(receipt=expected["receipt"], seed=seed, weights=receipt["weights"],
                                   initial=receipt["initial"], final=receipt["final"],
                                   order=receipt["epochs"][-1]["cumulative"]), "Wrong fitted model")
    return (root/"models.lock").stat().st_mtime


def two_files(root):
    data.private(root)
    check({p.name for p in root.iterdir()} == set(old.FILES), "Unexpected observation files")
    for name in old.FILES:
        data.private(root/name, False)


def controls(lab, root, items, positions, proof, pins, after, scripts):
    data.private(root)
    data.private(lab/"amount86")
    lock = lab/"amount86/models.lock"
    data.private(lock, False)
    check({p.name for p in root.iterdir()} == set(metrics.TAGS)
          and len(set(pins)) == len(metrics.TAGS) == len(pins), "Wrong set of OCR controls")
    readings = {a: {} for a in metrics.ARMS}
    costs = {}
    for tag, pin in zip(metrics.TAGS, pins, strict=True):
        folder, model = root/tag, lock.parent/tag
        two_files(folder)
        data.private(model)
        for name in old.runs.FILES:
            data.private(model/name, False)
        weights, _ = old.runs.verify(lock, BASE, tag, model)
        meta = glyphs.verified(folder/"summary.json", pin)
        train = json.loads((model/"training.json").read_bytes())
        need = dict(tag=tag, lock=BASE, model=weights, scripts=scripts, inputs=INPUTS, batch=32, n=8064,
                    reader_sha256=train["reader_sha256"], frozen_cuts=train["frozen_cuts"], **CPU, **proof)
        check(meta.keys() == {*need, "timestamp", "predictions", "batch_seconds"}
              and all(encode(meta[k]) == encode(v) for k, v in need.items())
              and (folder/"summary.json").read_bytes() == old.dump(meta), "Changed OCR observation")
        costs[tag] = cost(meta, 32, after)
        family, seed = tag.split("-")
        readings[family][int(seed)] = old.stream(folder/"predictions.jsonl", items, positions, meta["predictions"])
    return readings, costs


def learned(root, pin, lock, after, items, scripts):
    two_files(root)
    meta = data.read(root/"summary.json", pin)
    need = dict(models=lock, arrays=ARRAYS, inputs=INPUTS, sources=scripts, environment=CPU, batch=64, n=8064)
    check(meta.keys() == {*need, "timestamp", "predictions", "batch_seconds"}
          and all(encode(meta[k]) == encode(v) for k, v in need.items()), "Changed verifier observation")
    elapsed = cost(meta, 64, after)
    raw = (root/"predictions.jsonl").read_bytes()
    check(sha256(raw).hexdigest() == meta["predictions"], "Changed verifier outputs")
    rows = [json.loads(line, object_pairs_hook=glyphs.observer.unique) for line in raw.splitlines()]
    check(raw == b"".join(data.encoded(r) for r in rows), "Noncanonical verifier outputs")
    for row, item in zip(rows, items, strict=True):
        metrics.validate(row, item)
    return rows, elapsed


def observe(lab, reader, lock, control_pins, reader_pin, learned_pin, source):
    """Check the eight independent blind streams against the anonymous panel."""
    root = lab/"verify96"
    data.private(lab)
    data.private(root)
    inputs = lab/"panel96/dev/inputs"
    data.private(inputs)
    code = sources()
    check(source == source_pin() and all(data.pin(p) for p in [*control_pins, reader_pin, learned_pin, lock]),
          "Wrong study pins")
    after = models(root/"models", lock, code["fit"])
    array_info, _ = data.arrays(root/"dev", ARRAYS, "dev")
    items = panel.ink.manifest(inputs, INPUTS)
    check(array_info["inputs"] == INPUTS and len(items) == 8064 and
          [v["id"] for v in items] == sorted({v["id"] for v in items}), "Wrong anonymous samples")
    positions, proof = old.projection(inputs, items)
    classical, observations = glyphs.shapes(root/"reader", reader, reader_pin, INPUTS, items, proof)
    start = datetime.fromisoformat(classical["timing"]["start_utc"])
    check(start.tzinfo == timezone.utc and start.timestamp() > after, "Premature Reader observation")
    streams, costs = controls(lab, root/"controls", items, positions, proof, control_pins, after, code["control"])
    checker, elapsed = learned(root/"learned", learned_pin, lock, after, items, code["observer"])
    check(all(o["boxes"] == p for o, p in zip(observations, positions, strict=True))
          and source == source_pin() and data.digest(root/"models/models.lock") == lock,
          "Observation or code drift")
    evidence = dict(lock=lock, control_pins=control_pins, reader_pin=reader_pin, learned_pin=learned_pin,
                    source=source)
    seal = dict(pins=evidence, base=BASE, inputs=INPUTS, arrays=ARRAYS, train=TRAIN, proof=proof,
                reader_timing=classical["timing"], control_seconds=costs, learned_seconds=elapsed)
    return seal, items, streams, observations, checker


def freeze(lab, reader, **pins):
    seal = observe(lab, reader, **pins)[0]
    return data.write(lab/"verify96/index.json", seal)


def score(lab, reader, index):
    data.private(lab/"scores")
    expected = data.read(lab/"verify96/index.json", index)
    seal, items, streams, shapes, checker = observe(lab, reader, **expected["pins"])
    check(encode(seal) == encode(expected), "Changed blind evidence")
    refs = panel.load(lab/"panel96/dev", PANEL)
    check(all({k: row[k] for k in panel.ink.KEYS} == item for row, item in zip(refs, items, strict=True)),
          "Reference order drift")
    report = metrics.score(refs, streams, shapes, checker)
    check(source_pin() == seal["pins"]["source"] and data.digest(lab/"verify96/index.json") == index,
          "Changed scorer or index")
    return data.write(lab/"scores/verify96.json", dict(index=index, evidence=seal, panel=PANEL, **report))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("reader", type=Path)
    task = cli.add_subparsers(required=True)
    bind = task.add_parser("freeze", allow_abbrev=False)
    bind.set_defaults(action=freeze)
    for key in ("lock", "reader_pin", "learned_pin", "source"):
        bind.add_argument(key)
    bind.add_argument("control_pins", nargs=6)
    join = task.add_parser("score", allow_abbrev=False)
    join.set_defaults(action=score)
    join.add_argument("index")
    args = vars(cli.parse_args())
    print(args.pop("action")(**args))
