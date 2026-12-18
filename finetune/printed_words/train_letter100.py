"""Fit Local only on training arrays or record its frozen maximum logits on unlabeled arrays."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import resource
import sys
import time


ROOT = Path(__file__).resolve().parent
PINS = {
    "LETTER100.md": "1ef59ad1903c7e96901d2f7c8381cfe320e6da7a01f18c2c8a99aaaab2d8fde3",
    "read_support91.py": "57f1e57b1e6152bd9a545ca24ed3cf28e1860db4eb62554f38d95f1120604b68",
    "support91_data.py": "2eb060f834867f8c06f95a359a3870cdc2186a6c6d95ddd7dbc190dc4b861f8c",
    "ink.py": "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172",
}


def authenticate():
    for name, pin in PINS.items():
        path = ROOT/name
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("Changed protocol or study 96 dependency")


authenticate()
if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MKL_NUM_THREADS="4", OMP_NUM_THREADS="4",
                      MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1",
                      ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT",
                      TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from safetensors.torch import load, save
import torch

import ink
import letter100 as net
import read_support91 as cpu
import support91_data as data

require = net.require
WEIGHTS, SCORES = "local.safetensors", "scores.f32"
PARAMETERS = 51961
INITIAL = "0994e4c9dfd58b513155ae0c3715d0fa9a9881b3426b04ae9bcd69b89b8fbede"
VERSIONS = dict(python="3.12.3", torch="2.6.0+cu124", numpy="2.5.1", pillow="12.3.0", safetensors="0.8.0")


def sources():
    authenticate()
    for module in (ink, cpu, data, net):
        path = Path(module.__file__).absolute()
        require(path == ROOT/(module.__name__+".py") and not path.is_symlink(), "Unexpected import origin")
    return PINS | {p.name: data.digest(p) for p in (Path(__file__), Path(net.__file__))}


def environment():
    settings = cpu.settings()
    require(all(settings[k] == v for k, v in VERSIONS.items()), "Use the fixed study 96 CPU runtime")
    return settings


def arrays(root, pin, training):
    """The receipt binds row order through its manifest digest. No manifest or references are opened."""
    data.private(root)
    meta = data.read(root/"summary.json", pin)
    split, n = meta["split"], meta["n"]
    require(meta.keys() == {"split", "n", "inputs", "files"} and data.pin(meta["inputs"])
            and split in (("train",) if training else ("fit", "dev")) and type(n) is int
            and n == net.COUNT[split] and n % net.BATCH == 0, "Wrong array stage or count")
    specs = {"bands.u8": ("u1", (n, 80, 512))}
    if training:
        specs["targets.i16"] = ("<i2", (n,))
    require(meta["files"].keys() == specs.keys() and {p.name for p in root.iterdir()} == {*specs, "summary.json"},
            "Unexpected array contents")
    tensors = []
    for name, (dtype, shape) in specs.items():
        path = root/name
        data.private(path, False)
        require(path.stat().st_size == math.prod(shape)*np.dtype(dtype).itemsize
                and data.digest(path) == meta["files"][name], "Changed field arrays")
        tensors.append(torch.from_numpy(np.memmap(path, mode="c", dtype=dtype, shape=shape)))
    if training:
        centers = tensors[1]
        positive = (centers >= 1) & (centers <= net.FRAMES-2)
        require(positive.sum() == net.POSITIVES and (positive | (centers == -1)).all(), "Wrong center roster")
    return meta, tensors


def state(model, steps):
    """Study 96 fingerprint, including affine parameters, running statistics and update counters."""
    require(sum(t.numel() for t in model.parameters()) == PARAMETERS, "Unexpected parameter count")
    fingerprint = sha256()
    counters = 0
    for key, tensor in sorted(model.state_dict().items()):
        require(tensor.device.type == "cpu", "Unexpected device")
        if key.endswith("num_batches_tracked"):
            require(tensor.dtype == torch.long and tensor.shape == () and tensor.item() == steps,
                    "Wrong normalization update count")
            counters += 1
        else:
            require(tensor.dtype == torch.float32 and torch.isfinite(tensor).all()
                    and (not key.endswith("running_var") or tensor.min() >= 0), "Invalid model values")
        fingerprint.update(key.encode()+b"\0")
        fingerprint.update(tensor.contiguous().numpy().tobytes())
    require(counters == 6, "Wrong normalization depth")
    return fingerprint.hexdigest()


def schedule():
    rng = torch.Generator(device="cpu").manual_seed(net.SHUFFLE_SEED)
    cumulative = sha256()
    for epoch in range(1, net.EPOCHS+1):
        order = torch.randperm(net.COUNT["train"], generator=rng, device="cpu")
        raw = order.numpy().astype("<i8", copy=False).tobytes()
        cumulative.update(raw)
        steps = epoch*net.WARMUP
        yield (dict(epoch=epoch, steps=steps, rate=net.rate(steps), order=sha256(raw).hexdigest(),
                    cumulative=cumulative.hexdigest()), order.view(net.WARMUP, net.BATCH))


def step(model, optimizer, bands, centers, number):
    optimizer.param_groups[0]["lr"] = net.rate(number)
    optimizer.zero_grad(set_to_none=True)
    loss = net.loss(model(bands), centers)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True, foreach=False)
    optimizer.step()
    return loss.item(), norm.item()


def optimize(model, bands, centers):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=net.rate(1), weight_decay=.01, foreach=False)
    epochs = []
    number = 0
    for history, order in schedule():
        begin = time.monotonic()
        metrics = []
        for rows in order:
            number += 1
            metrics.append(step(model, optimizer, bands[rows], centers[rows], number))
        require(number == history["steps"], "Wrong update count")
        losses, norms = zip(*metrics)
        history.update(loss=math.fsum(losses)/len(losses), clipped=sum(n > 5 for n in norms),
                       max_norm=max(norms), seconds=time.monotonic()-begin)
        epochs.append(history)
    require(number == net.STEPS, "Incomplete training")
    return epochs


def start(out, *roots):
    data.private(out.parent)
    require(not os.path.lexists(out) and out.absolute() == out.resolve()
            and all(not out.resolve().is_relative_to(root.resolve()) for root in roots),
            "Keep output fresh and separate from arrays and models")
    cpu.configure()
    record = dict(method="local100", batch=net.BATCH, sources=sources(), environment=environment(),
                  timestamp=datetime.now(timezone.utc).isoformat())
    return record, (time.monotonic(), time.process_time())


def finish(out, record, started, root, pin, meta, name, blob):
    training = name == WEIGHTS
    require(arrays(root, pin, training)[0] == meta and record["sources"] == sources()
            and record["environment"] == environment(), "Input or runtime drift")
    out.mkdir(mode=0o700)
    with (out/name).open("xb") as stream:
        stream.write(blob)
    require(data.digest(out/name) == sha256(blob).hexdigest(), "Output changed during write")
    record.update(split=meta["split"], n=meta["n"], inputs=meta["inputs"], arrays=pin,
                  files={name: sha256(blob).hexdigest()}, seconds=time.monotonic()-started[0],
                  process_seconds=time.process_time()-started[1], finished=datetime.now(timezone.utc).isoformat(),
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return data.write(out/"summary.json", record)


def positive(value):
    return type(value) is float and math.isfinite(value) and value > 0


def artifact(root, pin, name, extra):
    """Require a complete package with the exact runtime, source identities, and canonical receipt."""
    data.private(root)
    record = data.read(root/"summary.json", pin)
    keys = {"method", "batch", "sources", "environment", "split", "n", "inputs", "arrays", "order", "files",
            "timestamp", "finished", "seconds", "process_seconds", "max_rss_kib", "final"}
    require(record.keys() == keys | extra and record["method"] == "local100"
            and {p.name for p in root.iterdir()} == {name, "summary.json"} and record["files"].keys() == {name}
            and record["sources"] == sources() and data.encoded(record["environment"]) == data.encoded(environment())
            and type(record["batch"]) is int and record["batch"] == net.BATCH
            and all(data.pin(record[k]) for k in ("arrays", "inputs", "order", "final")), "Wrong artifact identity")
    begin, end = [datetime.fromisoformat(record[k]) for k in ("timestamp", "finished")]
    require(begin.tzinfo == end.tzinfo == timezone.utc and begin <= end and positive(record["seconds"])
            and positive(record["process_seconds"]) and type(record["max_rss_kib"]) is int
            and record["max_rss_kib"] > 0, "Invalid timing")
    path = root/name
    data.private(path, False)
    require(0 < path.stat().st_size <= 1 << 20, "Wrong artifact size")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == record["files"][name], "Changed artifact bytes")
    return record, raw


def restore(root, pin):
    """Call cpu.configure() first. Return a frozen model without opening any training inputs."""
    fixed = dict(split="train", n=net.COUNT["train"], steps=net.STEPS, positives=net.POSITIVES,
                 parameters=PARAMETERS, seed=net.SEED, shuffle_seed=net.SHUFFLE_SEED, initial=INITIAL)
    extra = {"steps", "positives", "parameters", "seed", "shuffle_seed", "initial", "epochs"}
    record, blob = artifact(root, pin, WEIGHTS, extra)
    require(data.encoded({k: record[k] for k in fixed}) == data.encoded(fixed)
            and type(record["epochs"]) is list and len(record["epochs"]) == net.EPOCHS, "Wrong training recipe")
    for row, (expected, _) in zip(record["epochs"], schedule(), strict=True):
        require(row.keys() == expected.keys() | {"loss", "max_norm", "seconds", "clipped"}
                and data.encoded({k: row[k] for k in expected}) == data.encoded(expected)
                and positive(row["seconds"]) and type(row["clipped"]) is int and 0 <= row["clipped"] <= net.WARMUP
                and all(type(row[k]) is float and math.isfinite(row[k]) and row[k] >= 0 for k in ("loss", "max_norm"))
                and (row["clipped"] > 0) == (row["max_norm"] > 5), "Changed epoch evidence")
    require(record["order"] == record["epochs"][-1]["cumulative"]
            and math.fsum(r["seconds"] for r in record["epochs"]) <= record["seconds"], "Wrong training order")
    model = net.initial()
    require(state(model, 0) == INITIAL, "Wrong initialization")
    saved, expected = load(blob), model.state_dict()
    require(saved.keys() == expected.keys() and all(t.dtype == expected[k].dtype
            and t.shape == expected[k].shape for k, t in saved.items()), "Wrong weight format")
    model.load_state_dict(saved, strict=True)
    require(INITIAL != state(model, net.STEPS) == record["final"], "Wrong trained state")
    return model.eval().requires_grad_(False), record


def train(root, pin, out):
    record, started = start(out, root)
    meta, (bands, centers) = arrays(root, pin, True)
    model = net.initial()
    require(state(model, 0) == INITIAL and all(p.requires_grad for p in model.parameters()), "Wrong initial state")
    epochs = optimize(model, bands, centers)
    record.update(steps=net.STEPS, positives=net.POSITIVES, parameters=PARAMETERS, seed=net.SEED,
                  shuffle_seed=net.SHUFFLE_SEED, initial=INITIAL, final=state(model, net.STEPS),
                  epochs=epochs, order=epochs[-1]["cumulative"])
    blob = save({k: v.contiguous() for k, v in model.state_dict().items()})
    receipt = finish(out, record, started, root, pin, meta, WEIGHTS, blob)
    restore(out, receipt)
    return receipt


def verify_scores(root, pin, arrays_pin, model_pin):
    record, raw = artifact(root, pin, SCORES, {"train", "model", "batch_seconds"})
    n = record["n"]
    times = record["batch_seconds"]
    require(record["split"] in ("fit", "dev") and type(n) is int and n == net.COUNT[record["split"]]
            and record["arrays"] == arrays_pin and data.pin(model_pin) and record["model"] == model_pin
            and data.pin(record["train"]) and record["train"] != arrays_pin and len(raw) == n*4
            and record["order"] == sha256(np.arange(n, dtype="<i8").tobytes()).hexdigest()
            and type(times) is list and len(times)*net.BATCH == n and all(positive(t) for t in times)
            and math.fsum(times) <= record["seconds"], "Wrong recording identity, length or order")
    values = np.frombuffer(raw, "<f4")
    require(np.isfinite(values).all(), "Nonfinite recorded logits")
    return record, values


def score(root, pin, model_root, model_pin, out):
    record, started = start(out, root, model_root)
    model, training = restore(model_root, model_pin)
    meta, (bands,) = arrays(root, pin, False)
    require(training["inputs"] != meta["inputs"] and training["arrays"] != pin, "Reused training input")
    order = sha256()
    values, times = [], []
    with torch.inference_mode():
        for first in range(0, len(bands), net.BATCH):
            stop = first+net.BATCH
            begin = time.monotonic()
            scores = net.maxima(model, bands[first:stop])
            values.append(scores.numpy().astype("<f4", copy=False).tobytes())
            times.append(time.monotonic()-begin)
            order.update(np.arange(first, stop, dtype="<i8").tobytes())
    require(state(model, net.STEPS) == training["final"] and restore(model_root, model_pin)[1] == training,
            "Changed model during inference")
    record.update(model=model_pin, train=training["arrays"], final=training["final"],
                  batch_seconds=times, order=order.hexdigest())
    receipt = finish(out, record, started, root, pin, meta, SCORES, b"".join(values))
    verify_scores(out, receipt, pin, model_pin)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(required=True)
    for command in (train, score):
        cli = actions.add_parser(command.__name__, allow_abbrev=False)
        cli.set_defaults(action=command)
        cli.add_argument("root", type=Path, metavar="ARRAYS")
        cli.add_argument("pin", metavar="ARRAYS_PIN")
        if command is score:
            cli.add_argument("model_root", type=Path, metavar="MODEL")
            cli.add_argument("model_pin", metavar="MODEL_PIN")
        cli.add_argument("out", type=Path, metavar="OUT")
    args = vars(parser.parse_args())
    print(args.pop("action")(**args))
