"""Check blinded reader receipts, pair all fitted models and report aggregate-only typography results."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import type63_metrics as field, type63_seal as seal, alpha_study as prior
else:
    import type63_metrics as field, type63_seal as seal, alpha_study as prior

runs = seal.runs
check, metrics, history = seal.require, prior.metrics, prior.historical
BASE = dict(dev="22cb3a0f45cbf7112e78822b9fcde6702273da2e7f444f23f1194981c9ce67eb",
            probe="43ec7640797f4b4e20ca2b78388a9579701b3839df48198ba02ec811a35f52b2")


def timing(block, split, pin):
    mode, n, source = runs.SPLITS[split]
    expected = dict(mode=mode, n=n, input_sha256=source, predictions_sha256=pin)
    times = block["batch_seconds"]
    check(block.keys() == {*expected, "batch_seconds", "seconds", "regions", "peak_allocated_mib",
                           "peak_reserved_mib", "max_frame_regions", "wide_fields", "wide_regions"}
          and all(block[k] == v for k, v in expected.items()) and len(times) == n//32 and n % 32 == 0
          and all(type(t) is float and 0 < t < math.inf for t in times)
          and math.fsum(times) <= block["seconds"]+1e-6 < math.inf
          and 0 < block["peak_allocated_mib"] <= block["peak_reserved_mib"] < math.inf,
          "Unexpected reading or timing")
    return dict(batches=len(times), p95=sorted(times)[math.ceil(.95*len(times))-1],
                **{k:v for k, v in block.items() if k != "batch_seconds"})


def receipts(lab, pin):
    root = lab/"type63b"
    lock, fits = seal.pack(lab)
    check(seal.pinned(root/"models.lock", pin) == runs.encoded(lock), "Models no longer sealed")
    reports, files = {}, {k:{} for k in runs.SPLITS}
    end = max(datetime.fromisoformat(r["timestamp"]).timestamp()+r["fit_seconds"] for r in fits.values())
    for tag in runs.FITS:
        folder = root/"reads"/tag
        names = ["summary.json", *(k+".jsonl" for k in runs.SPLITS)]
        check(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(names),
              "Wrong reading inventory")
        hashes = {name:history.ev.digest(history.ev.read(folder/name)) for name in names}
        check(history.ev.read(folder.with_suffix(".hashes")) == "".join(
            f"{h}  {k}\n" for k, h in hashes.items()).encode(), "Transfer mismatch")
        summary = json.loads(history.ev.read(folder/"summary.json"), object_pairs_hook=runs.observer.unique)
        head = dict(tag=tag, model_sha256=lock["states"][tag][runs.FILES[0]], scripts=lock["sources"],
                    lock_sha256=pin, score_kind="ctc", batch=32, gpu=runs.GPU, torch="2.8.0+cu128",
                    cuda="12.8", tf32=False, conv_tf32=True)
        stamp = datetime.fromisoformat(summary["timestamp"])
        check(stamp.utcoffset() is not None and not stamp.utcoffset() and stamp.timestamp() > end
              and set(summary) == {*head, "timestamp", "results"}
              and all(runs.encoded(summary[k]) == runs.encoded(v) for k, v in head.items())
              and set(summary["results"]) == set(runs.SPLITS), "Unexpected observer, model or schedule")
        panels = {k:timing(summary["results"][k], k, hashes[k+".jsonl"]) for k in runs.SPLITS}
        reports[tag] = dict(summary=hashes["summary.json"], panels=panels)
        end = stamp.timestamp()+math.fsum(b["seconds"] for b in panels.values())
        for key in runs.SPLITS:
            files[key][tag] = folder/(key+".jsonl")
    selected = ("steps", "weight_sha256", "order_sha256", "rng_sha256", "fit_seconds", "total_seconds",
                "peak_allocated_mib", "peak_reserved_mib", "reader_sha256", "model_sha256")
    return files, reports, {tag:{k:r[k] for k in selected} for tag, r in fits.items()}


def diagnostic(lab, split, files, reports):
    probe = split == "probe"
    refs = (metrics.references(lab/"retention48/manifest.jsonl", metrics.PROBE) if probe else
            metrics.references(lab/"printed-scratch01/full/dev/manifest.jsonl", metrics.DEV))
    grids = metrics.probe_groups(refs) if probe else None
    root = lab/"keep48/reads"
    seal.pinned(root/(split+"-parent.hashes"), BASE[split])
    parent, proof = history.receipt(root, split+"-parent", split, "parent", runs.old.PARENT, False)
    data, vectors, boxes = {}, {}, None
    for tag, path in {"parent":parent, **files}.items():
        rows, boxes = metrics.predictions(refs, path, boxes, probe)
        if tag != "parent":
            prior.validate_geometry(rows, reports[tag]["panels"][split])
        if probe:
            data[tag], vectors[tag] = metrics.probe_scores(refs, rows, grids)
        else:
            data[tag], vectors[tag] = metrics.ordinary(refs, rows, vectors.get("parent"))
            data[tag].update(history.extra_counts(refs, path))
            check(data[tag]["lines"] == 2048 and data[tag]["blanks"] == 128, "Dropped control")
    draws = np.random.default_rng(1217).integers(256, size=(2000, 256)) if probe else None
    paired = {}
    for a, b in (("parent", "noto"), ("parent", "diverse"), ("noto", "diverse")):
        left, right = ([vectors[f"{arm}-{s}" if arm != "parent" else arm] for s in runs.SEEDS] for arm in (a, b))
        paired[b+"_minus_"+a] = metrics.probe_pairs(left, right, draws) if probe else {
            k:metrics.paired([r[k] for r in left], [r[k] for r in right]) for k in vectors["parent"]}
    return dict(parent_receipt=proof, runs=data, paired=paired)


def nested(func):
    return {arm:{s:func(f"{arm}-{s}") for s in runs.SEEDS} for arm in runs.ARMS}


def score(lab, pin):
    files, reports, fits = receipts(lab, pin)
    stage = lab/"type63-dev"
    refs = field.references(stage, field.PACK)
    boxes = None
    for tag in runs.FITS:
        rows, boxes = metrics.predictions(refs, files["fields"][tag], boxes, True)
        prior.validate_geometry(rows, reports[tag]["panels"]["fields"])
    drift = sum(b != [r["extent"]] for b, r in zip(boxes, refs, strict=True))
    paths = nested(lambda tag:files["fields"][tag])
    hashes = nested(lambda tag:reports[tag]["panels"]["fields"]["predictions_sha256"])
    result = field.score(stage, field.PACK, paths, pins=hashes, arms=runs.ARMS)
    primary = result["scopes"][result["primary"]]
    positive = primary["exact"]["interval_pp"][0] > 0 and all(
        v["delta_pp"] > 0 for v in primary["seeds"].values())
    return dict(lock=pin, supplement=seal.EXTRA, source=seal.digest(Path(__file__)),
                metrics_sha256=seal.digest(Path(field.__file__)), training=fits, inventory=reports,
                extent_disagreements_per_reader=drift, consistently_positive=positive, fields=result,
                **{k:diagnostic(lab, k, files[k], reports) for k in BASE})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--pin", required=True)
    print(json.dumps(score(**vars(cli.parse_args())), sort_keys=True, allow_nan=False))
