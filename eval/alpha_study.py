"""Verify the matched alphanumeric experiment and compare final fits on development data."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import alpha2_fields as fields, retention_study as historical
else:
    import alpha2_fields as fields, retention_study as historical
import read_alpha as runs

LOCK = "7339bc131ec5b11054f76c87e0407683ce484c84f8f7e55cc22c2687da874589"
DATA = "d5a27003bc145fcc0c6f203a176840167344465f141718fe49e56df6f7fa06a8"
WEIGHTS = "e9b35bae27016ddc83fee944322ac7110bfe5bfc37cde01d7fa15d327cbe5043"
DRAWS, SEED = 5000, 5402
check, metrics, ev = runs.require, historical.metrics, historical.ev
SEEDS = runs.SEEDS
ARMS = ("number", "alpha", "latin", "parent")
CONTRASTS = (("number", "alpha"), ("latin", "alpha"), ("parent", "alpha"))


def tags(arm):
    return [f"{arm}-{s}" if arm != "parent" else arm for s in SEEDS]


def timing(meta, split, raw_hash):
    mode, n, inputs = runs.SPLITS[split]
    expected = dict(mode=mode, n=n, input_sha256=inputs, predictions_sha256=raw_hash)
    times = meta["batch_seconds"]
    check(meta.keys() == {*expected, "batch_seconds", "seconds", "regions", "peak_allocated_mib",
                          "peak_reserved_mib", "max_frame_regions", "wide_fields", "wide_regions"}
          and all(meta[k] == v for k, v in expected.items()) and len(times) == math.ceil(n/32)
          and all(type(t) is float and 0 < t < math.inf for t in times)
          and math.fsum(times) <= meta["seconds"] + 1e-6 < math.inf
          and 0 < meta["peak_allocated_mib"] <= meta["peak_reserved_mib"] < math.inf,
          "Changed plan or missing batch")
    return dict(batches=len(times), tail=(n-1)%32+1, p95=sorted(times)[math.ceil(.95*len(times))-1],
                **{k:meta[k] for k in meta if k != "batch_seconds"})


def receipts(root):
    folder = root/"alpha54"
    source = root/"alpha54b-train"
    doc, fits = runs.pack(root)
    check(ev.read(folder/"models.lock") == runs.encoded(doc) and runs.digest(folder/"models.lock") == LOCK
          and runs.digest(source/"summary.json") == runs.EXTRA and all(
              runs.digest(source/name) == pin for name,pin in ev.parse(ev.read(source/"summary.json"))["files"].items())
          and all(fit["weight_sha256"] == WEIGHTS for fit in fits.values()), "Changed models, training weights or data")
    end = max(datetime.fromisoformat(row["timestamp"]).timestamp()+row["fit_seconds"] for row in fits.values())
    reports, files = {}, {split:{} for split in runs.SPLITS}
    for tag in runs.TAGS:
        path = folder/"reads"/tag
        splits = tuple(runs.SPLITS) if tag in fits else ("fields",)
        names = ["summary.json", *(k+".jsonl" for k in splits)]
        check(not path.is_symlink() and {f.name for f in path.iterdir()} == set(names), "Wrong observation set")
        hashes = {k:ev.digest(ev.read(path/k)) for k in names}
        check(ev.read(path.with_suffix(".hashes")) == "".join(f"{v}  {k}\n" for k,v in hashes.items()).encode(),
              "Observation transfer mismatch")
        d = json.loads(ev.read(path/"summary.json"), object_pairs_hook=runs.observer.unique)
        model = doc["states"][tag][runs.FILES[0]]
        head = dict(tag=tag, model_sha256=model, scripts=doc["sources"], lock_sha256=LOCK,
                    score_kind="ctc", batch=32, gpu=runs.GPU, torch="2.8.0+cu128", cuda="12.8",
                    tf32=False, conv_tf32=True)
        stamp = datetime.fromisoformat(d["timestamp"]).timestamp()
        check(set(d) == {*head, "timestamp", "results"} and all(
            runs.encoded(d[k]) == runs.encoded(v) for k,v in head.items()) and
            set(d["results"]) == set(splits) and stamp > end, "Changed observer, order or settings")
        meta = {k:timing(d["results"][k], k, hashes[k+".jsonl"]) for k in splits}
        end = stamp+sum(r["seconds"] for r in meta.values())
        reports[tag] = dict(summary=hashes["summary.json"], model=model, panels=meta)
        for split in runs.SPLITS:
            if split in splits:
                files[split][tag] = path/(split+".jsonl")
            else:
                old, archive = historical.receipt(root/"keep48/reads", f"{split}-{tag}", split, tag, model, False)
                files[split][tag] = old
                reports[tag].setdefault("archive", {})[split] = archive
    selected = ("steps", "order_sha256", "rng_sha256", "fit_seconds", "total_seconds",
                "peak_allocated_mib", "peak_reserved_mib", "reader_sha256", "model_sha256")
    return files, reports, {tag:{k:fit[k] for k in selected} for tag, fit in fits.items()}


def validate_geometry(rows, meta):
    widths = runs.observer.widths([dict(words=items) for items in rows])
    check(all(meta[k] == v for k,v in widths.items()) and sum(map(len, rows)) == meta["regions"],
          "Recorded geometry differs from actual predictions")


def summarize(arrays):
    return {scope:dict(n=len(flags["exact"]), **{k:int(x.sum()) for k,x in flags.items()})
            for scope,flags in arrays.items()}


def pool(observed, arm):
    # Parent has one state. Never report its repetitions as additional observations.
    group = [observed[tag][0] for tag in dict.fromkeys(tags(arm))]
    return summarize({s:{k:np.concatenate([r[s][k] for r in group]) for k in flags}
                      for s,flags in group[0].items()})


def changes(vectors, draws=None):
    """Rows are seeds. Resample columns (entire source groups) after averaging over seeds."""
    values = np.stack(vectors)
    check(values.ndim == 2 and len(values) == len(SEEDS) and values.shape[1] and
          np.all(np.isin(values, [-1, 0, 1])), "Unpaired differences")
    rises, falls = (values > 0).sum(1), (values < 0).sum(1)
    result = dict(groups=values.shape[1], gains=rises.tolist(), losses=falls.tolist(),
                  delta_pp=float(values.mean()*100))
    if draws is not None:
        check(draws.shape == (DRAWS, values.shape[1]), "Unpaired group resample")
        samples = values.mean(axis=0)[draws].mean(axis=1)*100
        result["paired_95_pp"] = np.percentile(samples, (2.5, 97.5)).tolist()
    return result


def contrast(obs, before, after, draws):
    delta = [fields.old.differences(obs[r], obs[l]) for l,r in zip(tags(before), tags(after), strict=True)]
    out = {}
    for scope, flags in delta[0].items():
        estimates = {}
        for key, values in flags.items():
            arrays = [d[scope][key] for d in delta]
            if key in ("changed", "changed_wrong"):
                estimates[key] = [int(x.sum()) for x in arrays]
            else:
                sampled = draws[len(values)] if key in ("exact", "value", "position") else None
                estimates[key] = changes(arrays, sampled)
        out[scope] = estimates
    return out


def strata(refs, observed, kind):
    source = {row["group"]:row for row in refs if row["kind"] == kind}
    order = [source[k] for k in fields.groups(refs,kind)]
    scopes = ("number","one","two","four","multi","code") if kind == "code" else ("a","b","latin")
    meta = dict(role=[r["role"] for r in order], script=[r["script"] for r in order],
                face=[r["face"].split("-")[0] for r in order], weight=[r["face"].split("-")[1] for r in order],
                size=[str(r["size"]) for r in order], ink=[str(r["ink"]) for r in order])
    out = {}
    for name, labels in meta.items():
        out[name] = {}
        for label in sorted(set(labels)):
            mask = np.asarray(labels) == label
            comparisons = {}
            for scope in scopes:
                left, right = (np.stack([observed[t][0][scope]["exact"][mask] for t in tags(a)]) for a in runs.ARMS)
                comparisons[scope] = dict(groups=int(mask.sum()), number=int(left.sum()), alpha=int(right.sum()),
                                          gains=int((right & ~left).sum()), losses=int((left & ~right).sum()))
            out[name][label] = comparisons
    return out


def field_panel(refs, paths, receipts):
    obs, boxes = {}, None
    for tag, path in paths.items():
        rows, boxes = metrics.predictions(refs, path, boxes, True)
        validate_geometry(rows, receipts[tag]["panels"]["fields"])
        obs[tag] = fields.old.observations(refs, path)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = {n:rng.integers(n, size=(DRAWS,n)) for n in (1248,312)}
    return dict(runs={t:summarize(r[0]) for t,r in obs.items()},
                pooled={arm:pool(obs,arm) for arm in ARMS},
                paired={b+"_minus_"+a:contrast(obs,a,b,draws) for a,b in CONTRASTS},
                by_group={kind:strata(refs,obs,kind) for kind in fields.old.VIEWS})


def diagnostic(refs, split, paths, reports):
    """Historical panels retain their original definitions and parent-correct Latin cohort."""
    probe = split == "probe"
    grids = metrics.probe_groups(refs) if probe else None
    data, vectors, boxes = {}, {}, None
    for tag in (*runs.CONTROLS, *runs.FITS):
        rows, boxes = metrics.predictions(refs, paths[tag], boxes, probe)
        if tag in runs.FITS:
            validate_geometry(rows, reports[tag]["panels"][split])
        if probe:
            data[tag], vectors[tag] = metrics.probe_scores(refs, rows, grids)
        else:
            data[tag], vectors[tag] = metrics.ordinary(refs, rows, vectors.get("parent"))
            data[tag].update(historical.extra_counts(refs, paths[tag]))
            check(data[tag]["lines"] == 2048 and data[tag]["blanks"] == 128, "Dropped line or blank")
    comparisons = {}
    draws = np.random.default_rng(1217).integers(256, size=(2000,256)) if probe else None
    for a,b in CONTRASTS:
        left, right = ([vectors[t] for t in tags(arm)] for arm in (a,b))
        comparisons[b+"_minus_"+a] = metrics.probe_pairs(left,right,draws) if probe else {
            k:metrics.paired([r[k] for r in left], [r[k] for r in right]) for k in vectors["parent"]}
    return dict(runs=data,paired=comparisons)


def score(root):
    files, inventory, training = receipts(root)
    refs = fields.verify(root/"alpha54b-dev", DATA, root, runs.EXTRA)
    dev = metrics.references(root/"printed-scratch01/full/dev/manifest.jsonl", metrics.DEV)
    probe = metrics.references(root/"retention48/manifest.jsonl", metrics.PROBE)
    return dict(lock=LOCK, development=DATA, seeds=SEEDS, draws=DRAWS, seed=SEED, inventory=inventory,
                training=training, fields=field_panel(refs, files["fields"], inventory),
                dev=diagnostic(dev, "dev", files["dev"], inventory),
                probe=diagnostic(probe, "probe", files["probe"], inventory))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    print(json.dumps(score(parser.parse_args().lab), sort_keys=True, allow_nan=False))
