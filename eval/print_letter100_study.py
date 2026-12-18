"""Choose cutoffs after fit observations, freeze development, then join references separately."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import print_panel100 as panel, print_verify96_study as prior
    from . import print_letter100_metrics as metrics, print_letter100_prepare as prepare
else:
    import print_panel100 as panel
    import print_verify96_study as prior
    import print_letter100_metrics as metrics
    import print_letter100_prepare as prepare

data, store, check = prior.data, prepare.store, prior.check
PREVIOUS = "8a9afbc075ed3bbc1338a0fb7f033fd13d79a460f908ab2e599b1baeb9ba69e0"
PANEL = dict(fit="02d87d229cb39a864bb7ec7281a7560f8e764b7c02ed59496e656e6418fde01a",
             dev="0e00a21f7049b67f06886c97f360052a8b201966e52ea99bd31932c82cad8b41")
INPUTS = dict(fit="c4d21b5e8fa5e119f90a5e92b368b1e8e7b16b4ed7dc0f74538ee1a913161c1d",
              dev="82f31ba2fe37f65c1fe93333ebcc4a2ab7f14c9e0cdbd0a71b3c13e072b21233")
FILES = dict(local="scores.f32", pooled="scores.f64")


def source_pin():
    check(prior.source_pin() == PREVIOUS and prior.metrics is metrics.base and panel.ink is prepare.ink
          and prepare.data is data and store.PROTOCOL == panel.scripts()["LETTER100.md"],
          "Changed dependencies")
    paths = [data.ROOT/(name+".py") for name in
             ("letter100", "train_letter100", "train_pooled100", "seal_letter100")]
    paths.extend([Path(__file__), Path(metrics.__file__), Path(prepare.__file__)])
    fixed = dict(previous=PREVIOUS, **panel.scripts(), **{p.name:data.digest(p) for p in paths})
    return sha256(data.encoded({**store.sources(), **fixed})).hexdigest()


def file_scores(folder, pin, expected, method):
    """Check the score bytes against the externally authenticated, blind Torch seal."""
    data.private(folder)
    doc = data.read(folder/"summary.json", pin)
    name, dtype = FILES[method], ("<f4" if method == "local" else "<f8")
    check({p.name for p in folder.iterdir()} == {name, "summary.json"} and doc["files"].keys() == {name}
          and data.encoded({k:doc[k] for k in expected}) == data.encoded(expected)
          and doc["method"] == method+"100", "Wrong observation binding")
    values = store.array(folder/name, doc["files"][name], doc["n"], dtype)
    check(np.isfinite(values).all(), "Nonfinite scores")
    return values


def launches(root, stage, pin):
    """Check the workstation receipts written *before* any decoder opens the input images."""
    parent = root/"launches"
    data.private(parent)
    prior_file = root/("cutoffs.json" if stage == "dev" else "models/models.lock")
    data.private(prior_file, False)
    check(data.digest(prior_file) == pin, "Different prerequisite")
    tasks = {"prepare-"+stage:root/"arrays"/stage}
    tasks.update({m+"-"+stage:root/stage/m for m in FILES})
    if stage == "dev":
        tasks.update({"prepare-legacy":root/"dev96", "learned":root/"learned"})
        tasks.update({tag:root/"controls"/tag for tag in prior.metrics.TAGS})
    times = {}
    for label, folder in tasks.items():
        marker = parent/label
        data.private(marker, False)
        receipt = folder/"summary.json"
        data.private(receipt, False)
        stamp = marker.read_text("ascii").split()[0]
        tick = datetime.fromisoformat(stamp)
        limit = receipt.stat().st_mtime
        if not label.startswith("prepare-"):
            limit = min(limit, datetime.fromisoformat(json.loads(receipt.read_bytes())["timestamp"]).timestamp())
        check(marker.read_bytes() == f"{stamp} {pin}\n".encode("ascii") and tick.tzinfo == timezone.utc
              and prior_file.stat().st_mtime < tick.timestamp() <= limit, "Early or unbound job launch")
        times[label] = stamp
    return times


def readings(root, stage, pin, cutoffs=None):
    data.private(root)
    data.private(root/stage)
    data.private(root/"models")
    sealed = data.read(root/stage/"readings.lock", pin)
    fitted = data.read(root/"models/models.lock", sealed["model_lock"])
    check(sealed["inputs"] == INPUTS[stage] and sealed["split"] == stage
          and sealed["cutoffs"] == cutoffs and (stage == "dev") == (cutoffs is not None)
          and sealed["seal"] == fitted["seal"] == data.digest(data.ROOT/"seal_letter100.py")
          and fitted["frozen"] == store.FROZEN and sealed["scores"].keys() == fitted["models"].keys()
          == FILES.keys(), "Wrong observation stage")
    arrays = store.read(root/"arrays"/stage, sealed["arrays"], stage)[0]
    check(arrays["inputs"] == INPUTS[stage], "Wrong observation order")
    expected = dict(arrays=sealed["arrays"], inputs=INPUTS[stage], n=store.COUNT[stage], split=stage,
                    train=fitted["arrays"], batch=store.BATCH)
    scores = {}
    for method, model in fitted["models"].items():
        folder = root/"models"/method
        data.private(folder)
        doc = data.read(folder/"summary.json", model)
        name = "local.safetensors" if method == "local" else "model.json"
        data.private(folder/name, False)
        check(doc["arrays"] == fitted["arrays"] and doc["inputs"] == fitted["inputs"]
              and doc["files"] == {name:data.digest(folder/name)}, "Changed fitted model")
        scores[method] = file_scores(root/stage/method, sealed["scores"][method],
                                     dict(expected, model=model), method)
    return sealed, scores, arrays


def fit(lab, pin, source):
    data.private(lab)
    root = lab/"letter100"
    check(source == source_pin(), "Wrong study source")
    seal, scores, _ = readings(root, "fit", pin)
    started = launches(root, "fit", seal["model_lock"])
    items = prepare.roster(lab/"panel100/fit/inputs", INPUTS["fit"], "fit")
    refs = panel.load(lab/"panel100/fit", PANEL["fit"])
    check(all({k:r[k] for k in panel.ink.KEYS} == item for r,item in zip(refs, items, strict=True)),
          "Wrong cutoff order")
    tuning = metrics.calibrate([r["view"] for r in refs], scores)
    check(data.digest(root/"fit/readings.lock") == pin and source_pin() == source, "Changed fit evidence")
    return dict(panel=PANEL["fit"], readings=pin, source=source, model_lock=seal["model_lock"],
                started=started, **tuning)


def cutoff(lab, pin, source):
    return data.write(lab/"letter100/cutoffs.json", fit(lab, pin, source))


def verify_cutoffs(lab, pin, source):
    saved = data.read(lab/"letter100/cutoffs.json", pin)
    expected = fit(lab, saved["readings"], source)
    check(data.encoded(saved) == data.encoded(expected), "Changed fit thresholds")
    return saved


def verify(lab, pin, source):
    """Check the authenticated thresholds before dispatching any development job."""
    verify_cutoffs(lab, pin, source)
    return pin


def controls(lab, root, items, positions, proof, pins, after, scripts):
    """Apply the original reader checks to the new anonymous input manifest."""
    data.private(root)
    data.private(lab/"amount86")
    lock, old = lab/"amount86/models.lock", prior.old
    data.private(lock, False)
    tags = prior.metrics.TAGS
    check({p.name for p in root.iterdir()} == set(tags) and len(set(pins)) == len(tags) == len(pins),
          "Wrong set of OCR controls")
    streams, costs = {a:{} for a in prior.metrics.ARMS}, {}
    for tag, pin in zip(tags, pins, strict=True):
        folder, model = root/tag, lock.parent/tag
        prior.two_files(folder)
        data.private(model)
        for name in old.runs.FILES:
            data.private(model/name, False)
        weights, _ = old.runs.verify(lock, prior.BASE, tag, model)
        meta = prior.glyphs.verified(folder/"summary.json", pin)
        train = json.loads((model/"training.json").read_bytes())
        need = dict(tag=tag, lock=prior.BASE, model=weights, scripts=scripts, inputs=INPUTS["dev"],
                    batch=32, n=8064, reader_sha256=train["reader_sha256"],
                    frozen_cuts=train["frozen_cuts"], **prior.CPU, **proof)
        check(meta.keys() == {*need, "timestamp", "predictions", "batch_seconds"}
              and data.encoded({k:meta[k] for k in need}) == data.encoded(need)
              and (folder/"summary.json").read_bytes() == old.dump(meta), "Changed control")
        costs[tag] = prior.cost(meta, 32, after)
        family, seed = tag.split("-")
        streams[family][int(seed)] = old.stream(folder/"predictions.jsonl", items, positions, meta["predictions"])
    return streams, costs


def original(root, pin, legacy, after, items, scripts):
    prior.two_files(root)
    meta = data.read(root/"summary.json", pin)
    need = dict(models=store.FROZEN, arrays=legacy, inputs=INPUTS["dev"], sources=scripts,
                environment=prior.CPU, batch=64, n=8064)
    check(meta.keys() == {*need, "timestamp", "predictions", "batch_seconds"}
          and data.encoded({k:meta[k] for k in need}) == data.encoded(need), "Changed study 96 observation")
    elapsed = prior.cost(meta, 64, after)
    raw = (root/"predictions.jsonl").read_bytes()
    check(sha256(raw).hexdigest() == meta["predictions"], "Changed checker bytes")
    rows = [json.loads(line, object_pairs_hook=prior.glyphs.observer.unique) for line in raw.splitlines()]
    check(raw == b"".join(data.encoded(r) for r in rows), "Noncanonical checker outputs")
    for row, item in zip(rows, items, strict=True):
        prior.metrics.validate(row, item)
    return rows, elapsed


def observe(lab, pins):
    data.private(lab)
    root = lab/"letter100"
    data.private(root)
    check(pins["source"] == source_pin() and all(data.pin(v) for v in
          [*pins["control_pins"], *(v for k,v in pins.items() if k != "control_pins")]), "Wrong pins")
    saved = verify_cutoffs(lab, pins["cutoffs"], pins["source"])
    sealed, scores, info = readings(root, "dev", pins["readings"], pins["cutoffs"])
    check(saved["model_lock"] == sealed["model_lock"], "Different fitted models")
    started = launches(root, "dev", pins["cutoffs"])
    code = prior.sources()
    after = max((root/"cutoffs.json").stat().st_mtime,
                prior.models(lab/"verify96/models", store.FROZEN, code["fit"]))
    legacy, _ = data.arrays(root/"dev96", pins["legacy"], "dev")
    check(legacy["inputs"] == info["inputs"] and legacy["files"] == info["files"], "Changed normalization")
    inputs = lab/"panel100/dev/inputs"
    items = prepare.roster(inputs, INPUTS["dev"], "dev")
    positions, proof = prior.old.projection(inputs, items)
    streams, costs = controls(lab, root/"controls", items, positions, proof, pins["control_pins"],
                              after, code["control"])
    checker, elapsed = original(root/"learned", pins["learned_pin"], pins["legacy"],
                                after, items, code["observer"])
    check(pins["source"] == source_pin() and data.digest(root/"cutoffs.json") == pins["cutoffs"]
          and data.digest(root/"dev/readings.lock") == pins["readings"], "Changed observation")
    index = dict(pins=pins, fit=saved, dev=sealed, started=started, base=prior.BASE, frozen=store.FROZEN, proof=proof,
                 control_seconds=costs, learned_seconds=elapsed)
    return index, items, streams, checker, scores


def freeze(lab, **pins):
    return data.write(lab/"letter100/index.json", observe(lab, pins)[0])


def score(lab, index):
    data.private(lab/"scores")
    expected = data.read(lab/"letter100/index.json", index)
    actual, items, streams, checker, scores = observe(lab, expected["pins"])
    check(data.encoded(expected) == data.encoded(actual), "Changed blind index")
    refs = panel.load(lab/"panel100/dev", PANEL["dev"])
    check(all({k:r[k] for k in panel.ink.KEYS} == item for r,item in zip(refs, items, strict=True)),
          "Wrong development order")
    stats = metrics.score(refs, streams, checker, scores, actual["fit"]["thresholds"])
    check(source_pin() == actual["pins"]["source"] and data.digest(lab/"letter100/index.json") == index,
          "Changed scorer or index")
    return data.write(lab/"scores/letter100.json", dict(index=index, evidence=actual, panel=PANEL["dev"], **stats))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    tasks = cli.add_subparsers(required=True)
    for fn, fields in ((cutoff, ("pin", "source")), (verify, ("pin", "source")), (score, ("index",)),
                       (freeze, ("cutoffs", "readings", "learned_pin", "legacy", "source"))):
        cmd = tasks.add_parser(fn.__name__, allow_abbrev=False)
        cmd.set_defaults(action=fn)
        for arg in fields:
            cmd.add_argument(arg)
        if fn is freeze:
            cmd.add_argument("control_pins", nargs=6)
    args = vars(cli.parse_args())
    print(args.pop("action")(**args))
