"""Read every blind field using the locked pair, retaining both raw strings and logits."""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
from time import monotonic

if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4",
                      MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_DYNAMIC="FALSE",
                      OMP_DYNAMIC="FALSE", ONEDNN_DEFAULT_FPMATH_MODE="STRICT",
                      DNNL_DEFAULT_FPMATH_MODE="STRICT")

import torch
import numpy as np

import ink
from ink import require
import read_control96 as control
import train_verify96 as train

net, cpu, data = train.net, train.cpu, train.data


def sources():
    return {**train.sources(), **control.sources(), Path(__file__).name: data.digest(Path(__file__))}


def inventory(folder, arrays, pin):
    data.private(folder)
    meta, (values,) = data.arrays(arrays, pin, "dev")
    items = control.manifest(folder, meta["inputs"])
    for item, normalized in zip(items, values, strict=True):
        raw = ink.load_image(folder, item)
        require(np.array_equal(data.normalize(raw), normalized), "Changed field pixels or order")
    return meta, items, torch.from_numpy(values)


def readings(items, batch, models):
    require(len(items) == len(batch) == net.BATCH and len(models) == 2 and torch.is_inference_mode_enabled()
            and all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in models),
            "Expected a fixed blind batch")
    outputs = []
    for model in models:
        frame, logit = model(batch)
        require(logit.shape == (net.BATCH,) and logit.dtype == torch.float32 and torch.isfinite(logit).all(),
                "Invalid suitability scores")
        outputs.append(list(zip(net.decode(frame), logit.tolist(), strict=True)))
    for item, a, b in zip(items, *outputs, strict=True):
        texts, logits = [a[0], b[0]], [a[1], b[1]]
        token, reason = net.offer(texts, logits)
        yield dict(item, texts=texts, logits=logits, offer=token, reason=reason)


def observe(items, pixels, models):
    require(len(items) == len(pixels) == data.COUNT["dev"] and len(items) % net.BATCH == 0,
            "Unexpected blind batch count")
    rows, times = [], []
    with torch.inference_mode():
        for lo in range(0, len(items), net.BATCH):
            end = lo+net.BATCH
            start = monotonic()
            rows.extend(readings(items[lo:end], pixels[lo:end], models))
            times.append(monotonic()-start)
    require(len(rows) == len(items) and all(math.isfinite(t) and t > 0 for t in times),
            "Incomplete blind predictions")
    return rows, times


def run(folder, arrays, pin, root, lock, out):
    environment = cpu.configure()
    code = sources()
    data.private(out.parent)
    require(not os.path.lexists(out) and out.absolute() == out.resolve()
            and not any(out.resolve().is_relative_to(p.resolve()) for p in (root, folder.parent, arrays)),
            "Keep predictions separate from inputs and models")
    models, frozen = train.load(root, lock)
    meta, items, pixels = inventory(folder, arrays, pin)
    timestamp = datetime.now(timezone.utc).isoformat()
    rows, times = observe(items, pixels, models)
    require(inventory(folder, arrays, pin)[:2] == (meta, items)
            and all(train.state(m, net.STEPS) == rec["final"]
                    for m, rec in zip(models, frozen["summaries"], strict=True))
            and data.read(root/"models.lock", lock) == frozen and sources() == code
            and cpu.settings() == environment, "Observation drift")
    out.mkdir(mode=0o700)
    path = out/"predictions.jsonl"
    with path.open("xb") as file:
        for row in rows:
            file.write(data.encoded(row))
    result = dict(timestamp=timestamp, n=len(rows), batch=net.BATCH, batch_seconds=times,
                  models=lock, arrays=pin, inputs=meta["inputs"], sources=code, environment=environment,
                  predictions=data.digest(path))
    return data.write(out/"summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("folder", "arrays", "pin", "root", "lock", "out"):
        cli.add_argument(name, type=str if name in ("lock", "pin") else Path)
    print(run(**vars(cli.parse_args())))
