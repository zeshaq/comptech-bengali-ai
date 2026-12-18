"""Fit the frozen compact line readers using only training-author data, on the workstation CPU."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

if __package__:
    from . import role71_model as model, role71_train_data as data
else:
    import role71_model as model, role71_train_data as data

check, digest, write = model.check, model.digest, model.write
PIN = "784de0b0df9bed24b83d0521efb4775686d2d40fa4ac4a18ac7549611d084b2d"
SOURCES = {"role71_model.py": "d386320aba53bd0c093d6b957c8474a84221f4235eabd185b3097ce7b4b8a71d",
           "role71_train_data.py": "ebf5bbb0cdd793937cb989e81657c15b56bf5299aec2f134632c7c7ec908ff0e",
           "ROLE71-METHOD.md": "4f7fb3551985d4c1d1397c53a6faa2ec979154a97381ed2d3e3004367698d312",
           "line_roles_control.py": model.SYNTAX}


def plan():
    model.setup()
    root = Path(__file__).resolve().parent
    check(all(digest(root/k) == v for k, v in SOURCES.items()) and data.syntax is model.syntax
          and list(data.FIELDS) == list(model.FIELD) and model.EPOCHS == 60 and model.BATCH == 32,
          "Changed training procedure")
    return dict(stage=PIN, code=digest(Path(__file__)), dependencies=SOURCES, seeds=list(model.SEEDS),
                cpu_threads=torch.get_num_threads(), python=sys.version.split()[0],
                packages={k: version(k) for k in ("torch", "safetensors", "numpy", "scikit-learn", "scipy")})


def lexicon(train):
    """A second span check on aligned training candidates. Never load the development targets here."""
    data.sealed(train, PIN)
    with (train/"train.jsonl").open("rb") as x, (train/"train.annotations.jsonl").open("rb") as y:
        pairs = ((json.loads(a), json.loads(b)) for a, b in zip(x, y, strict=True))
        keys, counts = model.collect(pairs)
    check(sum(map(sum, counts)) == 40320*6 and len(keys) == 2707 and
          sum(bool(a and b) for a, b in counts) == 0, "Changed training lexicon")
    return keys, counts


def fit(train, folder):
    recipe = plan()
    data.private(folder.parent)
    check(folder.resolve() == folder.absolute() and not folder.exists() and not folder.is_symlink()
          and not folder.resolve().is_relative_to(train.resolve()), "New output outside training source required")
    keys, counts = lexicon(train)
    alphabet = "".join(sorted({c for _, label in keys for c in label}))
    targets = np.array([b/(a+b) for a, b in counts], dtype=np.float64)
    ids = model.symbols(keys, alphabet)
    y = torch.from_numpy(targets).float()
    start = datetime.now(timezone.utc).isoformat()
    folder.mkdir(mode=0o700)
    anchor = dict(plan=recipe, alphabet=alphabet, forms=len(keys), active=int(targets.sum()),
                  lexicon=sha256(model.encode([keys, counts])).hexdigest(),
                  ids=sha256(ids.numpy()).hexdigest(), targets=sha256(y.numpy()).hexdigest())
    config = write(folder/"config.json", anchor)
    tick = perf_counter()
    linear, iterations = model.fit_linear(keys, targets)
    seconds = perf_counter()-tick
    logistic = dict(seconds=seconds, terms=len(linear["terms"]), iterations=iterations,
                    weights=write(folder/"logistic.json", linear))
    neural = {}
    for seed in model.SEEDS:
        tag = f"cnn-{seed}"
        report = model.fit_neural(seed, ids, y, len(alphabet), folder/(tag+".safetensors"))
        neural[tag] = dict(**report, receipt=write(folder/(tag+".json"), report))
        print(tag, report["steps"], round(report["seconds"], 3), report["weights"], flush=True)
    check(plan() == recipe and digest(folder/"config.json") == config and
          len({r["weights"] for r in neural.values()}) == 3, "Incomplete fit or changed procedure")
    return write(folder/"models.lock", dict(config=config, logistic=logistic, neural=neural, start=start,
                 finished=datetime.now(timezone.utc).isoformat()))


def document(path, pin):
    check(digest(path) == pin, "Wrong receipt")
    raw = path.read_bytes()
    d = json.loads(raw)
    check(sha256(raw).hexdigest() == pin and model.encode(d) == raw, "Noncanonical receipt")
    return d


def restore(folder, pin):
    recipe = plan()
    data.private(folder)
    files = {"config.json", "models.lock", "logistic.json"}
    files.update(f"cnn-{s}.{ext}" for s in model.SEEDS for ext in ("safetensors", "json"))
    check({f.name for f in folder.iterdir()} == files, "Incomplete or unexpected package")
    info = document(folder/"models.lock", pin)
    anchor = document(folder/"config.json", info["config"])
    check(anchor["plan"] == recipe and anchor["forms"] == 2707 and anchor["active"] == 1239
          and set(info["neural"]) == set(model.MODELS[1:]), "Different training recipe")
    linear = document(folder/"logistic.json", info["logistic"]["weights"])
    nets = {}
    for seed in model.SEEDS:
        tag = f"cnn-{seed}"
        record = info["neural"][tag]
        trained = document(folder/(tag+".json"), record["receipt"])
        path = folder/(tag+".safetensors")
        check(record == dict(trained, receipt=record["receipt"]) and record["seed"] == seed
              and record["steps"] == 5100 and len(record["losses"]) == record["epochs"] == model.EPOCHS
              and digest(path) == record["weights"], "Unrecognized final fit")
        net = model.Role(len(anchor["alphabet"]))
        params = model.load_file(path, device="cpu")
        check(all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in params.values())
              and digest(path) == record["weights"], "Changed state")
        net.load_state_dict(params, strict=True)
        nets[tag] = net.eval()
    return anchor["alphabet"], linear, nets


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    pin = fit(args.source, args.folder)
    restore(args.folder, pin)
    print(pin)
