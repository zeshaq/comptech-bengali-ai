"""Offline study 63 observation only. Fit verification and sealing run separately.

Each invocation reads one of six paired checkpoints and all three pinned
blind inputs. Only the new prediction directory is writable. The observer
uses the study 54 warm-up, batch plan, original ink and unmodified greedy
CTC decoder. No references, trainer import or service are needed here.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

import ink
from ink import digest, require
import read_retention as old
from read_retention import observer, FILES, GPU, SEEDS

ARMS = ("noto", "diverse")
FITS = ("noto-1217", "diverse-1217", "diverse-1218", "noto-1218", "noto-1219", "diverse-1219")
TAGS = FITS
SPLITS = dict(fields=("field", 25440, "7bf8de58bac34057a355185e99036f9fd57670bbd6ad2650c68d5197c41bd1a1"),
              **old.SPLITS)
ALPHA = "46281b7f3d1b83ef65048db073a0eb59e6558448100cd32043245fa6726f872e"


def sources():
    files = {**observer.PINS, "read_fields.py": old.OBSERVER,
             "read_retention.py": "d339c86bec4ef34dec82d17dfff88c5de2c80b5588a3cee0f289a2c0631a87db",
             "read_type63.py": digest(Path(__file__))}
    for k, pin in files.items():
        path = Path(__file__).with_name(k)
        require(path.is_file() and not path.is_symlink() and digest(path) == pin, "Changed observation code")
    require(all(Path(m.__file__).resolve() == Path(__file__).resolve().with_name(k)
                for m, k in ((ink, "ink.py"), (old, "read_retention.py"), (observer, "read_fields.py"))),
            "Expected local observation modules")
    return files


def encoded(x):
    return (json.dumps(x, allow_nan=False, sort_keys=True)+"\n").encode()


def verify(path, pin, tag, model):
    """Bind the selected final state to the CPU lock without reading any other fit."""
    require(path.is_file() and not path.is_symlink(), "Missing state list")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "Wrong state list")
    doc = json.loads(raw, object_pairs_hook=observer.unique)
    states = doc["states"]
    require(tag in FITS and set(states) == set(FITS)
            and all(set(s) == set(FILES) and all(re.fullmatch("[0-9a-f]{64}", h) for h in s.values())
                    for s in states.values())
            and len({s[FILES[0]] for s in states.values()}) == len(FITS)
            and doc["sources"] == sources() and encoded(doc["inputs"]) == encoded(SPLITS)
            and re.fullmatch("[0-9a-f]{64}", doc["trainer"]), "Unexpected states, sources or inputs")
    require(states[tag] == old.bundle(model), "Changed checkpoint bundle")
    cfg, report = (json.loads((model/k).read_bytes(), object_pairs_hook=observer.unique)
                   for k in ("config.json", "training.json"))
    arm, seed = tag.split("-")
    expected = states[tag][FILES[0]]
    require(report["arm"] == arm and report["seed"] == int(seed) and report["gpu"] == GPU
            and report["model_sha256"] == expected and all(report[k] == v for k, v in cfg.items())
            and report["scripts"]["train_type63.py"] == doc["trainer"]
            and report["scripts"]["train_alpha.py"] == ALPHA
            and report["scripts"]["train_retention.py"] == old.TRAIN, "Incompatible selected fit")
    return expected


def blind(root, split):
    mode, n, pin = SPLITS[split]
    items = ink.manifest(root, pin)
    require(len(items) == n and all(item.keys() == ink.KEYS for item in items), "Changed blind panel")
    return items


def evaluate(root, out, split, items, predict, sync, torch):
    mode, n, pin = SPLITS[split]
    image = np.full((48, 130), 238, dtype=np.uint8)
    image[12:37, 10:55], image[19:37, 73:118] = 36, 32
    predict([observer.observe(image, mode)])
    sync()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    rows, times, rgb = observer.collect(root, items, mode, predict, sync)
    elapsed = time.monotonic()-start
    require(len(rows) == n and not rgb and len(times) == math.ceil(n/observer.BATCH), "Changed batch plan")
    path = out/(split+".jsonl")
    observer.write(path, rows)
    return dict(mode=mode, n=n, input_sha256=pin, predictions_sha256=digest(path), batch_seconds=times,
                seconds=elapsed, regions=sum(len(r["words"]) for r in rows), **observer.widths(rows),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def run(args):
    old.fresh(args.out)
    require(all(p.resolve() not in args.out.resolve().parents
                for p in [args.model, *(getattr(args, k) for k in SPLITS)]), "Output inside a frozen input")
    pin = verify(args.lock, args.pin, args.tag, args.model)
    inputs = {k: blind(getattr(args, k), k) for k in SPLITS}

    import read_scratch as read
    import scratch_net
    import torch
    require(observer.sources(read, scratch_net)["read_fields.py"] == old.OBSERVER, "Wrong observer")
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == "NVIDIA L40S" and str(torch.cuda.get_device_properties(0).uuid) == GPU
            and torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8"
            and torch.backends.cudnn.allow_tf32, "Use the matched offline GPU")
    torch.manual_seed(observer.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    stamp = datetime.now(timezone.utc).isoformat()
    model, _ = read.load(args.model, pin, "cuda")
    args.out.mkdir(mode=0o700)

    def predict(lines):
        return read.predict(model, lines, "cuda")

    results = {k: evaluate(getattr(args, k), args.out, k, inputs[k], predict, torch.cuda.synchronize, torch)
               for k in SPLITS}
    info = dict(tag=args.tag, lock_sha256=args.pin, model_sha256=pin, scripts=sources(), score_kind="ctc",
                batch=observer.BATCH, timestamp=stamp, gpu=GPU, torch=torch.__version__, cuda=torch.version.cuda,
                tf32=torch.backends.cuda.matmul.allow_tf32, conv_tf32=torch.backends.cudnn.allow_tf32, results=results)
    observer.write(args.out/"summary.json", [info])


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    read = cli.add_subparsers(dest="action", required=True).add_parser("read", allow_abbrev=False)
    for name in ("model", "lock", "out", *SPLITS):
        read.add_argument("--"+name, type=Path, required=True)
    read.add_argument("--pin", required=True)
    read.add_argument("--tag", choices=FITS, required=True)
    return cli.parse_args(argv)


if __name__ == "__main__":
    os.umask(0o077)
    run(parse())
