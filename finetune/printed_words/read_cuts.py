"""Evaluate one locked boundary head and foreground method with a frozen word recognizer."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from adaptive_ink import AdaptiveLine
from ink import digest, load_image, require
import observe_adaptive as adaptive
import observe_confidence as observer

HEADS = {
    "replay": ("5c295b1f3f8d15070baecccf955ca49552966f768322a5a94a6cd18da8561d3f",
               "fd5e851752d1d82e9171e96bcf8e1bc75bbd0e5aaccde7cbb7f6365a7e956d12"),
    "narrow": ("d19af3715fa808c87c1b257d373f1ef19cda75bbe81dc3574ae5d79a704e9f3a",
               "e51e6a77ccdbbdf9cff079504941f39e45f2993918957a35f8b2c2526ec99040"),
}
READER = "0d82cd008c23f7f1b89fa72ef5fb5df00ac5c79caf9831a4b50fd1ad80f55dc0"
INITIAL = "3c279d26e6dcd80bfcb5c1819f88500fc31b8ed9146a996bc407c4d9d963edb7"
MASKS = ("mask", "robust")


def fingerprint(module):
    h = sha256()
    for key, value in sorted(module.state_dict().items()):
        h.update(key.encode() + b"\0")
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def attach(model, name, folder):
    require(fingerprint(model.reader) == READER and fingerprint(model.cuts) == INITIAL,
            "Start with the reviewed unmodified model")
    if name == "parent":
        require(folder is None, "Unexpected head mount")
        return None
    require(name in HEADS and folder is not None and not folder.is_symlink(), "Unknown head")
    train, weights = HEADS[name]
    path = folder / "cuts.safetensors"
    cfg = folder / "config.json"
    report = folder / "training.json"
    require(all(p.is_file() and not p.is_symlink() for p in (path, cfg, report))
            and digest(report) == train and digest(path) == weights, "Changed head or report")
    info = json.loads(report.read_bytes())
    config = json.loads(cfg.read_bytes())
    require(info["arm"] == name and info["parent"] == observer.MODEL and info["reader_sha256"] == READER
            and info["initial_cuts_sha256"] == INITIAL and info["cuts_sha256"] == weights
            and all(info.get(k) == v for k, v in config.items()), "Changed training evidence")
    schema = model.cuts.state_dict()
    with safe_open(path, framework="pt", device="cpu") as f:
        require(f.metadata() == dict(parent=observer.MODEL, config_sha256=digest(cfg))
                and set(f.keys()) == set(schema), "Incompatible head metadata")
        params = {name: f.get_tensor(name) for name in schema}
    require(all(v.shape == schema[k].shape and v.dtype == schema[k].dtype and torch.isfinite(v).all()
                for k, v in params.items()), "Invalid head tensor")
    model.cuts.load_state_dict(params, strict=True)
    require(fingerprint(model.cuts) == info["final_state_sha256"] and fingerprint(model.reader) == READER,
            "Change outside the selected head")
    return dict(report=train, weights=weights, state=info["final_state_sha256"])


def source_files():
    sources = adaptive.scripts(observer)
    for name in ("read_cuts.py", "robust_ink.py"):
        path = Path(__file__).with_name(name)
        require(path.is_file() and not path.is_symlink(), "Use a single reviewed bundle")
        sources[name] = digest(path)
    return sources


def factory(mask):
    require(mask in MASKS, "Unrecognized foreground")
    if mask == "mask":
        return lambda image: AdaptiveLine.observe(image, mode="mask")
    import robust_ink
    require(Path(robust_ink.__file__).resolve() == Path(__file__).resolve().with_name("robust_ink.py"),
            "Changed source directory")
    return robust_ink.RobustLine.observe


def initialize(args):
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8", "Use a reserved L40S")
    require(digest(args.model / "config.json") == adaptive.CONFIG
            and digest(args.model / "training.json") == adaptive.TRAINING, "Unreviewed parent")
    device = torch.device("cuda")
    torch.manual_seed(observer.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.backends.cudnn.allow_tf32, "Changed convolution settings")
    model, _ = observer.read.load(args.model, observer.MODEL, device)
    proof = attach(model, args.head, args.weights)
    line = factory(args.mask)
    pattern = np.full((48, 130), 238, dtype=np.uint8)
    pattern[12:37, 10:55] = 36
    pattern[19:37, 73:118] = 32
    observer.read.predict(model, [line(pattern)], device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return model, device, proof, line


def run(args):
    # Reuse the existing five-key input gate without changing either old observation script.
    profile = argparse.Namespace(**vars(args), tag=adaptive.TAG, batch=32, mode="mask",
                                 model_sha256=observer.MODEL)
    items = adaptive.validate(profile)
    sources = source_files()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    stamp = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    model, device, proof, factory_fn = initialize(args)
    setup = time.monotonic() - start
    times, rows = [], []
    for i in range(0, len(items), 32):
        tick = time.monotonic()
        batch = items[i:i+32]
        lines = [factory_fn(load_image(args.input, r)) for r in batch]
        observations = observer.observe(model, lines, device)
        rows.extend(dict(r, **v) for r, v in zip(batch, observations, strict=True))
        torch.cuda.synchronize()
        times.append(time.monotonic() - tick)
    file = args.out / "observations.jsonl"
    projection = observer.write_observations(file, rows)
    seconds = math.fsum(times)
    summary = dict(tag="printed-cuts-1", parent=observer.MODEL, reader=READER, head=args.head, proof=proof,
                   mask=args.mask, scripts=sources, input_sha256=args.input_sha256, timestamp=stamp,
                   predictions_sha256=projection, observations_sha256=digest(file), n=len(items),
                   regions=sum(len(r["words"]) for r in rows), gaps=sum(len(r["gaps"]) for r in rows),
                   batch=32, batch_seconds=times, seconds=seconds, lines_s=len(items)/seconds,
                   batch_p50=sorted(times)[math.ceil(.5*len(times))-1],
                   batch_p95=sorted(times)[math.ceil(.95*len(times))-1], setup_seconds=setup,
                   seed=observer.SEED, score_kind="ctc", cut_threshold=0, gap_batch=1024, word_batch=192,
                   torch=torch.__version__, cuda=torch.version.cuda, gpu=str(torch.cuda.get_device_properties(0).uuid),
                   gpu_name=torch.cuda.get_device_name(), cudnn_benchmark=torch.backends.cudnn.benchmark,
                   cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with (args.out / "summary.json").open("xb") as out:
        out.write(observer.encode(summary))
    print("observed", args.mask, args.head, len(rows), "seconds", seconds)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("model", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--head", choices=("parent", *HEADS), required=True)
    parser.add_argument("--mask", choices=MASKS, required=True)
    parser.add_argument("--input-sha256", required=True)
    run(parser.parse_args())
