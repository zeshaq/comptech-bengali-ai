"""Authenticate all printed retention runs before calculating aggregate-only development results."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import retention_metrics as metrics
else:
    import retention_metrics as metrics

CODE = Path(__file__).resolve().parents[1] / "finetune/printed_words"
sys.path.insert(0, str(CODE))
import read_retention as reader

LOCK = "93b559f7ff25801687b21533761f3b875ed646ff9575c14d9141f74864a07731"
OLD = "b730c7a0629f5ae465eb6f127e06169a93857160bab4411b267a9634a592f487"
SOURCES = {**reader.observer.PINS, "read_fields.py": reader.OBSERVER,
           "read_retention.py": "d339c86bec4ef34dec82d17dfff88c5de2c80b5588a3cee0f289a2c0631a87db"}
check = reader.require
ev = metrics.ev


def receipt(folder, name, split, tag, model, old):
    mode, n, inputs = reader.SPLITS[split]
    root = folder / name
    pred = root / "predictions.jsonl"
    report = root / "summary.json"
    check(not root.is_symlink() and {p.name for p in root.iterdir()} == {pred.name, report.name},
          "Unexpected run files")
    hashes = {p.name: ev.digest(ev.read(p)) for p in (report, pred)}
    check(ev.read(folder / (name+".hashes")) == "".join(
        f"{v}  {k}\n" for k, v in hashes.items()).encode(), "Transfer mismatch")
    d = json.loads(ev.read(report), object_pairs_hook=reader.observer.unique)
    fields = dict(tag=tag, model_sha256=model, input_sha256=inputs, score_kind="ctc",
                  n=n, torch="2.8.0+cu128", gpu=reader.GPU, cuda="12.8", batch=32,
                  predictions_sha256=hashes[pred.name])
    if old:
        fields.update(script_sha256=SOURCES["read_scratch.py"])
    else:
        fields.update(lock_sha256=LOCK, mode=mode, split=split, scripts=SOURCES)
    check(all(d[k] == v for k, v in fields.items()) and len(d["batch_seconds"]) == n//32
          and all(math.isfinite(t) and t > 0 for t in d["batch_seconds"])
          and 0 < d["peak_allocated_mib"] <= d["peak_reserved_mib"]
          and math.isfinite(d["seconds"]) and math.fsum(d["batch_seconds"]) <= d["seconds"] + 1e-6,
          "Changed settings or invalid timings")
    return pred, dict(hashes=hashes, start=d["timestamp"], seconds=d["seconds"],
                      peak_allocated_mib=d["peak_allocated_mib"], peak_reserved_mib=d["peak_reserved_mib"],
                      regions=d["regions"])


def extra_counts(refs, path):
    """Report unmatched digits and distinguish blank observations from invented text."""
    rows, _ = metrics.predictions(refs, path, None, False)
    blank_boxes = blank_text = extra_boxes = extras_with_digits = 0
    for ref, words in zip(refs, rows, strict=True):
        if not ref["words"]:
            blank_boxes += int(bool(words))
            blank_text += int(any(word["text"] for word in words))
            continue
        matched = {j for j, _ in ev.match(ref["words"], words)}
        for j, word in enumerate(words):
            if j not in matched:
                extra_boxes += 1
                extras_with_digits += int(bool(ev.digits(word["text"])))
    return dict(blank_regions=blank_boxes, blank_text=blank_text, extra_regions=extra_boxes,
                extra_regions_with_digits=extras_with_digits)


def score(root):
    base = root / "keep48"
    historical = root / "numbers42"
    check(all(reader.digest(CODE/k) == v for k, v in SOURCES.items())
          and reader.digest(historical/"models.lock") == OLD, "Wrong historical inputs or inference code")
    prior = ev.parse(ev.read(historical/"models.lock"))["models"]
    training, inventory, outputs = {}, {}, {}
    for tag in reader.TAGS:
        directory = base/tag if tag != "parent" else root/"printed-scratch01/syllable-27"
        model = reader.verify(base/"models.lock", LOCK, tag, directory)
        if tag != "parent":
            training[tag] = json.loads(ev.read(directory/"training.json"), object_pairs_hook=reader.observer.unique)
        for split in reader.SPLITS:
            name = f"{split}-{tag}"
            outputs[name], inventory[name] = receipt(base/"reads", name, split, tag, model, False)
    reader.validate(training)
    finished = max(datetime.fromisoformat(row["timestamp"]).timestamp()+row["fit_seconds"]
                   for row in training.values())
    check(all(datetime.fromisoformat(r["start"]).timestamp() > finished for r in inventory.values()),
          "Prediction before freeze")

    def panel(split):
        return dict(parent=outputs[f"{split}-parent"], **{
            arm: {s: outputs[f"{split}-{arm}-{s}"] for s in metrics.SEEDS} for arm in metrics.ARMS})

    old = {a: {} for a in ("mixed", "homogeneous", "replay")}
    for tag, cfg in prior.items():
        name = "dev-"+tag
        path, inventory[name] = receipt(historical, name, "dev", tag, cfg["model_sha256"], True)
        if tag == "syllable-27":
            check(ev.digest(ev.read(path)) == inventory["dev-parent"]["hashes"]["predictions.jsonl"],
                  "Historical baseline changed")
            continue
        _, arm, seed = tag.split("-")
        old[arm][int(seed)] = path
        if arm == "mixed":
            control = training["control-"+seed]
            check(cfg["reader"] == control["reader_sha256"] and ev.digest(ev.read(path))
                  == inventory["dev-control-"+seed]["hashes"]["predictions.jsonl"], "Control replication failed")
    dev_path = root/"printed-scratch01/full/dev/manifest.jsonl"
    refs = metrics.references(dev_path, metrics.DEV)
    extra = {name: extra_counts(refs, path) for name, path in outputs.items() if name.startswith("dev-")}
    result = metrics.score(dev_path, root/"retention48/manifest.jsonl", panel("dev"), panel("probe"), old)
    return dict(**result, inventory=inventory, lock=LOCK, old=OLD, extras=extra,
                training={tag: {k: r[k] for k in ("fit_seconds", "peak_allocated_mib", "peak_reserved_mib",
                                                 "order_sha256", "rng_sha256", "reader_sha256")}
                          for tag, r in training.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("lab", type=Path)
    print(json.dumps(score(p.parse_args().lab), sort_keys=True, indent=2, allow_nan=False))
