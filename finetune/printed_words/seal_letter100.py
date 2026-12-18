"""Seal training, threshold-fit or development evidence without opening any references."""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
                      MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_DYNAMIC="FALSE",
                      OMP_DYNAMIC="FALSE", ONEDNN_DEFAULT_FPMATH_MODE="STRICT",
                      DNNL_DEFAULT_FPMATH_MODE="STRICT", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import train_letter100 as local
import train_pooled100 as pooled

data, store, require = pooled.data, pooled.store, pooled.require
INPUTS = dict(train="276861635e8f8f759760e20e5cfacd5c98cac5ad8a1283a2d2fa642f306ea8be",
              fit="c4d21b5e8fa5e119f90a5e92b368b1e8e7b16b4ed7dc0f74538ee1a913161c1d",
              dev="82f31ba2fe37f65c1fe93333ebcc4a2ab7f14c9e0cdbd0a71b3c13e072b21233")


def chronology(meta, after):
    start, end = [datetime.fromisoformat(meta[k]) for k in ("timestamp", "finished")]
    require(start.tzinfo == end.tzinfo == timezone.utc and start <= end
            and start.timestamp() > after and type(meta["max_rss_kib"]) is int and meta["max_rss_kib"] > 0,
            "Incomplete or premature run")


def pooled_scores(root, pin, arrays, model, training, stage):
    data.private(root)
    meta = data.read(root/"summary.json", pin)
    n, batch, name = store.COUNT[stage], store.BATCH, "scores.f64"
    fixed = dict(method=pooled.METHOD, split=stage, n=n, batch=batch, inputs=INPUTS[stage],
                 model=model, arrays=arrays, train=training, frozen=store.FROZEN,
                 sources=pooled.sources(), environment=pooled.settings())
    times = meta["batch_seconds"]
    require({f.name for f in root.iterdir()} == {name, "summary.json"} and meta["files"].keys() == {name}
            and meta.keys() == {*fixed, "timestamp", "finished", "max_rss_kib", "files", "features",
                                "seconds", "process_seconds", "linear_seconds", "batch_seconds"}
            and data.encoded({k:meta[k] for k in fixed}) == data.encoded(fixed) and data.pin(meta["features"])
            and type(times) is list and len(times)*batch == n and all(map(pooled.positive, times))
            and all(pooled.positive(meta[k]) for k in ("linear_seconds", "seconds", "process_seconds"))
            and math.fsum(times)+meta["linear_seconds"] <= meta["seconds"], "Wrong pooled evidence")
    values = store.array(root/name, meta["files"][name], n, "<f8")
    require(np.isfinite(values).all(), "Invalid pooled score")
    return meta


def trained(root, frozen, arrays, models):
    """Restore both models and check the source of each coordinate in the pooled fit."""
    data.private(root/"models")
    meta = store.read(root/"arrays/train", arrays, "train")[0]
    require(meta["inputs"] == INPUTS["train"], "Wrong training order")
    pooled.prior.load(frozen, store.FROZEN)
    a = local.restore(root/"models/local", models["local"])[1]
    b = pooled.restore(root/"models/pooled", models["pooled"])[1]
    for run in (a, b):
        chronology(run, (root/"arrays/train/summary.json").stat().st_mtime)
        require(run["arrays"] == arrays and run["inputs"] == meta["inputs"], "Different training data")
    return dict(arrays=arrays, inputs=meta["inputs"], models=models, frozen=store.FROZEN,
                seal=data.digest(Path(__file__))), a["final"]


def seal(root, frozen, stage, arrays, local_pin, pooled_pin, model_lock=None, cutoffs=None):
    local.cpu.configure()
    data.private(root)
    data.private(root/"arrays")
    pins = dict(local=local_pin, pooled=pooled_pin)
    path = root/"models/models.lock"
    require((stage == "train") == (model_lock is None) and (stage == "dev") == (cutoffs is not None)
            and all(data.pin(p) for p in (arrays, *pins.values())), "Wrong arguments")
    if stage == "train":
        result, _ = trained(root, frozen, arrays, pins)
        return data.write(path, result)
    data.private(root/stage)
    record = data.read(path, model_lock)
    train, models = record["arrays"], record["models"]
    expected, final = trained(root, frozen, train, models)
    require(record == expected and arrays != train, "Different fitted models")
    after = path.stat().st_mtime
    if stage == "dev":
        fit = data.read(root/"cutoffs.json", cutoffs)
        prior = data.read(root/"fit/readings.lock", fit["readings"])
        require(prior["model_lock"] == fit["model_lock"] == model_lock and prior["split"] == "fit"
                and prior["inputs"] == INPUTS["fit"] and prior["arrays"] != arrays
                and fit["thresholds"].keys() == pins.keys() and all(type(v) is float and math.isfinite(v)
                for v in fit["thresholds"].values()), "Unbound cutoffs")
        after = max(after, (root/"cutoffs.json").stat().st_mtime)
    meta = store.read(root/"arrays"/stage, arrays, stage)[0]
    a, _ = local.verify_scores(root/stage/"local", local_pin, arrays, models["local"])
    b = pooled_scores(root/stage/"pooled", pooled_pin, arrays, models["pooled"], train, stage)
    require(meta["inputs"] == a["inputs"] == INPUTS[stage] and a["train"] == train
            and a["split"] == stage and a["final"] == final, "Wrong score binding")
    for run in (a, b):
        chronology(run, max(after, (root/"arrays"/stage/"summary.json").stat().st_mtime))
    evidence = dict(model_lock=model_lock, split=stage, inputs=meta["inputs"], arrays=arrays,
                    scores=pins, cutoffs=cutoffs, seal=record["seal"])
    return data.write(root/stage/"readings.lock", evidence)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("root", type=Path)
    cli.add_argument("frozen", type=Path)
    cli.add_argument("stage", choices=store.COUNT)
    for arg in ("arrays", "local_pin", "pooled_pin"):
        cli.add_argument(arg)
    cli.add_argument("model_lock", nargs="?")
    cli.add_argument("cutoffs", nargs="?")
    print(seal(**vars(cli.parse_args())))
