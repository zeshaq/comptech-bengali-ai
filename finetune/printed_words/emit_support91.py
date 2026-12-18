"""Emit anonymous numeric occupancy, start and end evidence in original input order."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import time

if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4",
                      MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_DYNAMIC="FALSE",
                      OMP_DYNAMIC="FALSE", ONEDNN_DEFAULT_FPMATH_MODE="STRICT")

import torch

from train_support91 import cpu, data, net, require, restore, sources, state


@torch.inference_mode()
def maps(models, bands):
    require(len(models) == 2 and all(not m.training for m in models), "Expected two frozen models")
    first, second = (net.probabilities(m(bands)) for m in models)
    return ((first + second) * .5).numpy().astype("<f4", copy=False)


def run(split, root, arrays, train, models, pins, out):
    stamp = datetime.now(timezone.utc).isoformat()
    environment = cpu.configure()
    data.private(out.parent)
    require(split in ("fit", "dev") and data.pin(train) and len(set(pins)) == 2,
            "Use blind observations with both frozen receipts")
    source = {**sources(), Path(__file__).name: data.digest(Path(__file__))}
    inputs, (bands,) = data.arrays(root, arrays, split)
    frozen, metadata = zip(*(restore(path, pin, seed, train) for path, pin, seed in
                            zip(models, pins, net.SEEDS, strict=True)))
    states = [m["final"] for m in metadata]
    require(len(set(states)) == 2, "Duplicate detector")
    out.mkdir(mode=0o700)
    path = out/"maps.f32"
    started = time.monotonic()
    with path.open("xb") as f:
        for i in range(0, len(bands), net.BATCH):
            values = maps(frozen, torch.from_numpy(bands[i:i+net.BATCH]))
            require(values.shape == (net.BATCH, 3, 512) and 0 <= values.min() <= values.max() <= 1,
                    "Invalid numeric evidence")
            f.write(values.tobytes())
    seconds = time.monotonic() - started
    require(source == {**sources(), Path(__file__).name: data.digest(Path(__file__))}
            and environment == cpu.settings() and [state(m) for m in frozen] == states
            and inputs == data.arrays(root, arrays, split)[0], "Inputs, code, models or settings changed")
    meta = dict(split=split, train=train, pins=pins, states=states, timestamp=stamp, sources=source,
                environment=environment, inputs=inputs["inputs"], arrays=arrays, n=len(bands),
                batch=net.BATCH, maps=data.digest(path), seconds=seconds,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return data.write(out/"summary.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("split", choices=("fit", "dev"))
    parser.add_argument("root", type=Path)
    parser.add_argument("arrays")
    parser.add_argument("train")
    parser.add_argument("--models", nargs=2, type=Path, required=True)
    parser.add_argument("--pins", nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(run(**vars(parser.parse_args())))
