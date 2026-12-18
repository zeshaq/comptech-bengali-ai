"""Study 100 secondary diagnostic. Fit a linear classifier to two frozen readers' pooled activations.

Use -IB and a private array receipt. The train action takes arrays, pin,
the original study 96 model folder and a fresh output directory. Score
takes the same inputs plus the classifier folder and training receipt.
No serialized Python objects are loaded. Preserve scores in digest order.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import resource
import sys
from time import monotonic, process_time
import warnings

if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MKL_NUM_THREADS="4", OMP_NUM_THREADS="4",
                      MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1",
                      ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT",
                      TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__" or __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

import train_verify96 as prior
import letter100_storage as store

data, require = store.data, store.require
DIM = 256
METHOD = "pooled100"
PARAMS = dict(C=1., fit_intercept=True, solver="lbfgs", tol=1e-8, max_iter=2000, class_weight=None)


def sources():
    return {**prior.sources(), **store.sources(), "train_pooled100.py":data.digest(Path(__file__))}


def settings():
    require((sklearn.__version__, scipy.__version__) == ("1.9.0", "1.18.0"), "Unexpected classifier libraries")
    return dict(prior.cpu.settings(), sklearn=sklearn.__version__, scipy=scipy.__version__)


@torch.inference_mode()
def features(models, bands):
    """Read the exact pre-judge vector without recalculating or changing the network."""
    require(len(models) == 2 and models[0] is not models[1] and all(not m.training
            and not any(p.requires_grad for p in m.parameters()) for m in models), "Require two fixed readers")
    require(bands.dtype == np.uint8 and bands.ndim == 3 and bands.shape[1:] == (80,512)
            and len(bands) > 0 and len(bands) % store.BATCH == 0, "Require full ordered batches")
    matrix = np.empty((len(bands), DIM), dtype=np.float64)
    times = []
    for start in range(0, len(bands), store.BATCH):
        tick = monotonic()
        block = torch.from_numpy(bands[start:start+store.BATCH])
        for i, model in enumerate(models):
            pending = []

            def record(layer, inputs):
                require(layer is model.judge and len(inputs) == 1, "Wrong feature tap")
                pending.append(inputs[0].clone())

            hook = model.judge.register_forward_pre_hook(record)
            try:
                _, logits = model(block)
            finally:
                hook.remove()
            require(len(pending) == 1 and pending[0].shape == (store.BATCH, 128)
                    and pending[0].dtype == torch.float32 and pending[0].is_cpu
                    and torch.equal(model.judge(pending[0]).squeeze(1), logits), "Changed eligibility input")
            matrix[start:start+store.BATCH, 128*i:128*(i+1)] = pending[0].numpy()
        times.append(monotonic()-tick)
    require(np.isfinite(matrix).all() and all(positive(x) for x in times), "Invalid features or time")
    return matrix, times


def positive(v):
    return type(v) is float and math.isfinite(v) and v > 0


def model_check(doc):
    require(doc.keys() == {"mean", "scale", "coef", "intercept", "iterations", "converged", "params"}
            and data.encoded(doc["params"]) == data.encoded(PARAMS)
            and type(doc["iterations"]) is int and 0 < doc["iterations"] <= PARAMS["max_iter"]
            and type(doc["converged"]) is bool and type(doc["intercept"]) is float
            and math.isfinite(doc["intercept"]), "Invalid linear fit")
    for key in ("mean", "scale", "coef"):
        values = doc[key]
        require(type(values) is list and len(values) == DIM
                and all(type(x) is float and math.isfinite(x) for x in values), "Invalid coefficient")
    require(min(doc["scale"]) > 0 and any(doc["coef"]), "Degenerate scaling or fit")


def predict(doc, matrix):
    model_check(doc)
    require(matrix.ndim == 2 and matrix.shape[1] == DIM and matrix.dtype == np.float64
            and np.isfinite(matrix).all(), "Invalid feature input")
    # Keep the fitted scaler and regression as finite numbers. Reproduce
    # StandardScaler and the two-class linear decision without a pickle.
    scaled = (matrix-np.asarray(doc["mean"]))/np.asarray(doc["scale"])
    values = scaled @ np.asarray(doc["coef"])+doc["intercept"]
    require(values.shape == (len(matrix),) and np.isfinite(values).all(), "Invalid score")
    return values


def fit(matrix, labels):
    require(matrix.ndim == 2 and matrix.shape[1] == DIM and matrix.dtype == np.float64
            and np.isfinite(matrix).all() and labels.shape == (len(matrix),) and labels.dtype == np.bool_
            and 0 < labels.sum() < len(matrix), "Expected both letter statuses")
    transform = StandardScaler()
    scaled = transform.fit_transform(matrix)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", ConvergenceWarning)
        model = LogisticRegression(**PARAMS).fit(scaled, labels)
    require(model.classes_.tolist() == [False, True] and model.coef_.shape == (1, DIM)
            and all(issubclass(w.category, ConvergenceWarning) for w in notices), "Wrong regression setup")
    doc = dict(mean=transform.mean_.tolist(), scale=transform.scale_.tolist(), coef=model.coef_[0].tolist(),
               intercept=float(model.intercept_[0]), iterations=int(model.n_iter_[0]),
               converged=not notices, params=PARAMS)
    require(np.array_equal(predict(doc, matrix), model.decision_function(scaled)), "Classifier round trip failed")
    return doc


def restore(root, pin):
    data.private(root)
    require({x.name for x in root.iterdir()} == {"summary.json", "model.json"}, "Unexpected classifier files")
    meta = data.read(root/"summary.json", pin)
    require(meta["method"] == METHOD and meta["split"] == "train" and meta["n"] == store.COUNT["train"]
            and meta["positives"] == 12288 and meta["batch"] == store.BATCH and meta["files"].keys() == {"model.json"}
            and meta["sources"] == sources() and meta["environment"] == settings()
            and meta["frozen"] == store.FROZEN and all(data.pin(meta[k]) for k in ("arrays", "inputs", "features"))
            and len(meta["batch_seconds"]) == meta["n"]//store.BATCH and all(map(positive, meta["batch_seconds"]))
            and all(positive(meta[k]) for k in ("seconds", "process_seconds", "linear_seconds"))
            and meta["seconds"] >= math.fsum(meta["batch_seconds"])+meta["linear_seconds"],
            "Wrong classifier receipt")
    model = data.read(root/"model.json", meta["files"]["model.json"])
    model_check(model)
    require(meta["converged"] is model["converged"] and meta["iterations"] == model["iterations"],
            "Changed convergence status")
    return model, meta


def run(split, arrays, pin, frozen, out, model=None, model_pin=None):
    prior.cpu.configure()
    tick, cpu_tick = monotonic(), process_time()
    stamp = datetime.now(timezone.utc).isoformat()
    code, environment = sources(), settings()
    data.private(out.parent)
    train = split == "train"
    require(split in store.COUNT and train == (model is None) == (model_pin is None)
            and not os.path.lexists(out) and out.absolute() == out.resolve()
            and not any(p and out.resolve().is_relative_to(p.resolve()) for p in (arrays, frozen, model)),
            "Use a separate fresh output")
    receipt, bands, labels = store.read(arrays, pin, split)
    readers, pair = prior.load(frozen, store.FROZEN)
    if not train:
        classifier, fit_record = restore(model, model_pin)
        require(fit_record["inputs"] != receipt["inputs"] and (model/"summary.json").stat().st_mtime
                < datetime.fromisoformat(stamp).timestamp(), "Training not sealed before observation")
    matrix, times = features(readers, bands)
    signature = sha256(matrix.astype("<f8", copy=False).tobytes()).hexdigest()
    begin = monotonic()
    if train:
        result = fit(matrix, labels >= 0)
        raw, name = data.encoded(result), "model.json"
        more = dict(positives=int((labels >= 0).sum()), iterations=result["iterations"], converged=result["converged"])
    else:
        raw, name = predict(classifier, matrix).astype("<f8", copy=False).tobytes(), "scores.f64"
        more = dict(model=model_pin, train=fit_record["arrays"])
    elapsed = monotonic()-begin
    require(all(prior.state(m, prior.net.STEPS) == saved["final"]
                for m,saved in zip(readers,pair["summaries"],strict=True))
            and data.read(frozen/"models.lock", store.FROZEN) == pair and store.read(arrays,pin,split)[0] == receipt
            and sources() == code and settings() == environment and positive(elapsed)
            and (train or data.digest(model/"summary.json") == model_pin), "Changed observations")
    out.mkdir(mode=0o700)
    with (out/name).open("xb") as stream:
        stream.write(raw)
    require(data.digest(out/name) == sha256(raw).hexdigest(), "Output changed during write")
    payload = dict(method=METHOD, split=split, n=len(matrix), inputs=receipt["inputs"], arrays=pin,
                   frozen=store.FROZEN, sources=code, environment=environment, features=signature,
                   batch=store.BATCH, batch_seconds=times, linear_seconds=elapsed, files={name:data.digest(out/name)},
                   timestamp=stamp, finished=datetime.now(timezone.utc).isoformat(),
                   max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   seconds=monotonic()-tick, process_seconds=process_time()-cpu_tick,
                   **more)
    result_pin = data.write(out/"summary.json", payload)
    if train:
        restore(out, result_pin)
    return result_pin


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = p.add_subparsers(required=True)
    for stage in store.COUNT:
        proc = stages.add_parser(stage, allow_abbrev=False)
        proc.set_defaults(split=stage)
        proc.add_argument("arrays", type=Path)
        proc.add_argument("pin")
        proc.add_argument("frozen", type=Path)
        if stage != "train":
            proc.add_argument("model", type=Path)
            proc.add_argument("model_pin")
        proc.add_argument("out", type=Path)
    print(run(**vars(p.parse_args())))
