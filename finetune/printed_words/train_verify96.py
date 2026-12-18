"""Fit and seal the two fixed whole-field checkers on training arrays alone."""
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
                      OMP_DYNAMIC="FALSE", ONEDNN_DEFAULT_FPMATH_MODE="STRICT",
                      DNNL_DEFAULT_FPMATH_MODE="STRICT")

import torch
from safetensors.torch import load_file, save_file

import read_support91 as cpu
import verify96 as net
import verify96_data as data
from ink import require

PARAMETERS = 115921
WEIGHTS = "verifier.safetensors"


def sources():
    extra = [Path(path) for path in (__file__, net.__file__, cpu.__file__)]
    require(net.SYMBOLS == data.ALPHABET and net.COUNT == data.COUNT["train"]
            and all(path.resolve().parent == data.ROOT for path in extra), "Wrong training dependencies")
    return {**data.sources(), **{p.name: data.digest(p) for p in extra}}


def initial(seed):
    model = net.initialize(seed)
    require(sum(t.numel() for t in model.parameters() if t.requires_grad) == PARAMETERS,
            "Wrong number of parameters")
    return model


def state(model, steps):
    digest = sha256()
    counters = 0
    for key, value in sorted(model.state_dict().items()):
        require(value.device.type == "cpu", "Unexpected device")
        if key.endswith("num_batches_tracked"):
            require(value.dtype == torch.long and value.shape == () and value.item() == steps,
                    "Wrong batch normalization count")
            counters += 1
        else:
            require(value.dtype == torch.float32 and torch.isfinite(value).all()
                    and (not key.endswith("running_var") or value.min() >= 0), "Invalid tensor")
        digest.update(key.encode()+b"\0")
        digest.update(value.contiguous().numpy().tobytes())
    require(counters == 13, "Missing batch counters")
    return digest.hexdigest()


def schedule(seed):
    stream = torch.Generator().manual_seed(96000+seed)
    total = sha256()
    for i in range(net.EPOCHS):
        order = torch.randperm(net.COUNT, generator=stream)
        raw = order.numpy().astype("<i8", copy=False).tobytes()
        total.update(raw)
        params = dict(epoch=i+1, steps=(i+1)*net.WARMUP, order=sha256(raw).hexdigest(),
                      cumulative=total.hexdigest(), rate=net.rate((i+1)*net.WARMUP))
        yield params, order.view(net.WARMUP, net.BATCH)


def step(model, optimizer, inputs, targets, lengths, number):
    optimizer.param_groups[0]["lr"] = net.rate(number)
    optimizer.zero_grad(set_to_none=True)
    total, alignment, decision = net.loss(*model(inputs), targets, lengths)
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True, foreach=False)
    optimizer.step()
    return total.item(), alignment.item(), decision.item(), norm.item()


def optimize(model, seed, bands, targets, lengths):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=net.rate(1), weight_decay=.01, foreach=False)
    history = []
    number = 0
    for params, order in schedule(seed):
        started = time.monotonic()
        metrics = []
        for rows in order:
            number += 1
            metrics.append(step(model, optimizer, bands[rows], targets[rows], lengths[rows], number))
        require(number == params["steps"], "Wrong step count")
        loss, alignment, decision, norms = zip(*metrics)
        record = dict(params, loss=math.fsum(loss)/len(loss), ctc=math.fsum(alignment)/len(loss),
                      bce=math.fsum(decision)/len(loss), clipped=sum(n > 5 for n in norms),
                      max_norm=max(norms), seconds=time.monotonic()-started)
        history.append(record)
        print(data.encoded(record).decode().strip(), flush=True)
    require(number == net.STEPS, "Incomplete training")
    return history


def restore(root, receipt, seed, train):
    data.private(root)
    path = root/WEIGHTS
    data.private(path, False)
    record = data.read(root/"summary.json", receipt)
    require(data.pin(train) and record["train"] == train and record["seed"] == seed
            and record["environment"] == cpu.settings() and record["sources"] == sources()
            and record["parameters"] == PARAMETERS and record["batch"] == net.BATCH
            and record["steps"] == net.STEPS and len(record["epochs"]) == net.EPOCHS
            and record["weights"] == data.digest(path)
            and {p.name for p in root.iterdir()} == {WEIGHTS, "summary.json"}, "Wrong training receipt")
    for epoch, (params, _) in zip(record["epochs"], schedule(seed), strict=True):
        require(all(epoch[k] == v for k, v in params.items()) and 0 <= epoch["clipped"] <= net.WARMUP
                and epoch["seconds"] > 0 and epoch["max_norm"] >= 0 and epoch["loss"] >= 0
                and epoch["ctc"] >= 0 and epoch["bce"] >= 0
                and math.isclose(epoch["loss"], epoch["ctc"]+.5*epoch["bce"], rel_tol=1e-6),
                "Changed schedule or invalid loss")
    model = initial(seed)
    require(state(model, 0) == record["initial"], "Wrong initial state")
    saved = load_file(path, device="cpu")
    template = model.state_dict()
    require(saved.keys() == template.keys() and all(t.dtype == template[k].dtype and
            t.shape == template[k].shape for k, t in saved.items()), "Wrong tensor format")
    model.load_state_dict(saved, strict=True)
    require(record["initial"] != state(model, net.STEPS) == record["final"], "Wrong final state")
    return model.eval().requires_grad_(False), record


def fit(root, train, seed, out):
    timestamp = datetime.now(timezone.utc).isoformat()
    environment = cpu.configure()
    data.private(out.parent)
    require(out.name == str(seed) and not out.resolve().is_relative_to(root.resolve()),
            "Keep weights separate from the training inputs")
    inputs, arrays = data.arrays(root, train, "train")
    bands, labels, lengths = map(torch.from_numpy, arrays)
    code = sources()
    out.mkdir(mode=0o700)
    model = initial(seed)
    start = state(model, 0)
    began = time.monotonic()
    epochs = optimize(model, seed, bands, labels.long(), lengths.long())
    seconds = time.monotonic()-began
    final = state(model, net.STEPS)
    require(inputs == data.arrays(root, train, "train")[0] and sources() == code
            and cpu.settings() == environment, "Training dependencies changed")
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out/WEIGHTS)
    result = dict(timestamp=timestamp, seed=seed, parameters=PARAMETERS, batch=net.BATCH,
                  steps=net.STEPS, epochs=epochs, seconds=seconds, train=train, environment=environment,
                  sources=code, initial=start, final=final, weights=data.digest(out/WEIGHTS),
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    receipt = data.write(out/"summary.json", result)
    restore(out, receipt, seed, train)
    return receipt


def pair(root, train, pins):
    data.private(root)
    require(len(set(pins)) == len(net.SEEDS) == len(pins) and {p.name for p in root.iterdir()}
            <= {"models.lock", *map(str, net.SEEDS)}, "Unexpected pair contents")
    models, summaries = [], []
    for seed, pin in zip(net.SEEDS, pins, strict=True):
        model, meta = restore(root/str(seed), pin, seed, train)
        models.append(model)
        summaries.append(dict(seed=seed, receipt=pin, weights=meta["weights"], final=meta["final"],
                              initial=meta["initial"], order=meta["epochs"][-1]["cumulative"]))
    require(all(a != b for a, b in zip(*[r.values() for r in summaries], strict=True)),
            "Duplicate model identity")
    return models, dict(train=train, sources=sources(), summaries=summaries)


def seal(root, train, pins):
    cpu.configure()
    _, record = pair(root, train, pins)
    return data.write(root/"models.lock", record)


def load(root, lock):
    data.private(root)
    frozen = data.read(root/"models.lock", lock)
    models, record = pair(root, frozen["train"], [r["receipt"] for r in frozen["summaries"]])
    require(record == frozen, "Wrong model lock")
    return models, record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(required=True)
    run = sub.add_parser("fit", allow_abbrev=False)
    run.set_defaults(action=fit)
    run.add_argument("root", type=Path)
    run.add_argument("train")
    run.add_argument("seed", type=int, choices=net.SEEDS)
    run.add_argument("out", type=Path)
    check = sub.add_parser("seal", allow_abbrev=False)
    check.set_defaults(action=seal)
    check.add_argument("root", type=Path)
    check.add_argument("train")
    check.add_argument("pins", nargs=2)
    args = vars(cli.parse_args())
    print(args.pop("action")(**args))
