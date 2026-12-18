"""One fixed CPU fit of the independent detector from the train-only byte arrays."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import math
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
from safetensors.torch import load_file, save_file

import read_support91 as cpu
import support91 as net
import support91_data as data
from ink import require


def sources():
    return {**data.sources(), **{p.name: data.digest(p) for p in
            (Path(__file__), Path(net.__file__), Path(cpu.__file__))}}


def state(model):
    h = sha256()
    for k, t in sorted(model.state_dict().items()):
        require(t.dtype == torch.float32 and t.device.type == "cpu" and torch.isfinite(t).all(),
                "Invalid detector tensor")
        h.update(k.encode() + b"\0")
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def initial(seed):
    require(seed in net.SEEDS, "Unexpected seed")
    model = net.initialize(seed)
    require(sum(p.numel() for p in model.parameters() if p.requires_grad) == 37403, "Changed detector")
    return model


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=net.rate(1), weight_decay=.01, foreach=False)


def permutation(rng):
    indices = torch.randperm(net.WARMUP * net.BATCH, generator=rng)
    pin = sha256(indices.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
    return indices.view(net.WARMUP, net.BATCH), pin


def optimize(model, seed, bands, labels):
    model.train()
    opt = optimizer(model)
    rng = torch.Generator().manual_seed(seed)
    history = []
    step = 0
    for i in range(net.STEPS // net.WARMUP):
        started = time.monotonic()
        order, pin = permutation(rng)
        losses, norms = [], []
        for indices in order:
            step += 1
            loss, norm = net.update(model, opt, bands[indices], labels[indices], step)
            require(math.isfinite(loss), "Nonfinite training objective")
            losses.append(loss)
            norms.append(norm)
        record = dict(epoch=i+1, steps=step, order=pin, loss=math.fsum(losses)/len(losses),
                      max_norm=max(norms), clipped=sum(n > 5 for n in norms),
                      rate=net.rate(step), seconds=time.monotonic()-started)
        history.append(record)
        print(data.encoded(record).decode().strip(), flush=True)
    require(step == net.STEPS, "Incomplete fit")
    return history


def restore(root, receipt, seed, train):
    data.private(root)
    meta = data.read(root/"summary.json", receipt)
    path = root/"detector.safetensors"
    data.private(path, False)
    require({p.name for p in root.iterdir()} == {path.name, "summary.json"}
            and meta["weights"] == data.digest(path) and meta["sources"] == sources()
            and meta["environment"] == cpu.settings() and meta["train"] == train
            and meta["seed"] == seed and meta["parameters"] == 37403
            and meta["batch"] == net.BATCH and meta["steps"] == net.STEPS
            and len(meta["epochs"]) == net.STEPS // net.WARMUP, "Changed detector protocol")
    rng = torch.Generator().manual_seed(seed)
    for i, epoch in enumerate(meta["epochs"], 1):
        require(epoch["epoch"] == i and epoch["steps"] == i * net.WARMUP
                and epoch["order"] == permutation(rng)[1] and epoch["rate"] == net.rate(epoch["steps"])
                and 0 <= epoch["clipped"] <= net.WARMUP and epoch["seconds"] > 0
                and epoch["max_norm"] >= 0 and epoch["loss"] >= 0, "Wrong epoch schedule")
    model = initial(seed)
    require(meta["initial"] == state(model), "Wrong initialization")
    saved = load_file(path, device="cpu")
    require(all(v.dtype == torch.float32 for v in saved.values()), "Unexpected precision")
    model.load_state_dict(saved, strict=True)
    require(state(model) == meta["final"] != meta["initial"], "Wrong detector state")
    return model.eval().requires_grad_(False), meta


def fit(root, train, seed, out):
    timestamp = datetime.now(timezone.utc).isoformat()
    environment = cpu.configure()
    data.private(out.parent)
    inputs, (bands, labels) = data.arrays(root, train, "train")
    src = sources()
    out.mkdir(mode=0o700)
    model = initial(seed)
    start = state(model)
    began = time.monotonic()
    epochs = optimize(model, seed, torch.from_numpy(bands), torch.from_numpy(labels))
    seconds = time.monotonic() - began
    final = state(model)
    require(inputs == data.arrays(root, train, "train")[0] and sources() == src
            and cpu.settings() == environment, "Inputs, code or settings changed during training")
    path = out/"detector.safetensors"
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)
    result = dict(timestamp=timestamp, seed=seed, parameters=37403, batch=net.BATCH,
                  steps=net.STEPS, epochs=epochs, seconds=seconds, train=train, environment=environment,
                  sources=src, initial=start, final=final, weights=data.digest(path),
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    receipt = data.write(out/"summary.json", result)
    restore(out, receipt, seed, train)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("train")
    parser.add_argument("seed", type=int, choices=net.SEEDS)
    parser.add_argument("out", type=Path)
    print(fit(**vars(parser.parse_args())))
