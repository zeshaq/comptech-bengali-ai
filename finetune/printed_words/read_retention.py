"""Seal the paired numeral retention fits and observe two blind development sets."""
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
import read_fields as observer

ARMS = dict(control=(1, 0), latin=(4, 0), preserve=(1, .2), both=(4, .2))
SEEDS = (1217, 1218, 1219)
TAGS = ("parent", *(f"{arm}-{seed}" for arm in ARMS for seed in SEEDS))
SPLITS = {
    "dev": ("standard", 2176, "b0acc543d2e4aeabcae85178b4ad13e64fcd1a1d8b165757b7e23fd6bf23a1a6"),
    "probe": ("field", 3072, "4aa03e13ecc89ca41d3e4a37c6cf3bb911f7c8f490851d352c20e1a1544b80ad"),
}
PARENT = "ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2"
GPU = "480c1357-07d4-73b0-fb63-e9b6b214bea3"
OBSERVER = "e2eee4279e89cbc42db1ce6e595ba8cc4abc9a4cb6c4bbe1c7881f46b81ce686"
TRAIN = "92b5185f1f2513ed175eb3414f3dc9cbf8506a0f97de774ea18a02a4f21025c4"
FILES = ("printed.safetensors", "training.json", "config.json")


def bundle(root):
    require(root.is_dir() and not root.is_symlink() and {f.name for f in root.iterdir()} == set(FILES)
            and all((root / name).is_file() and not (root / name).is_symlink() for name in FILES),
            "Expected exactly the final checkpoint, report and configuration")
    return {name: digest(root / name) for name in FILES}


def validate(rows):
    require(set(rows) == set(TAGS[1:]), "Incomplete fit panel")
    for name, row in rows.items():
        arm, seed = name.split("-")
        scale, coef = ARMS[arm]
        cfg = dict(arm=arm, seed=int(seed), parent=PARENT, gpu=GPU, batch=192, steps=2304, epochs=6,
                   peak_lr=.00015, boundary_epochs=0, rows=73728, latin_count=9177, protected_count=49152,
                   panel="6de39accd247cf8a333708e9326ad5e4f81421ca4a31258e94a574725c49bafa",
                   initial="0d82cd008c23f7f1b89fa72ef5fb5df00ac5c79caf9831a4b50fd1ad80f55dc0",
                   frozen_cuts="3c279d26e6dcd80bfcb5c1819f88500fc31b8ed9146a996bc407c4d9d963edb7",
                   latin_multiplier=scale, coefficient=coef, temperature=2., torch="2.8.0+cu128", cuda="12.8")
        require(all(row[k] == v for k, v in cfg.items()) and row["scripts"]["train_retention.py"] == TRAIN
                and len(row["recognition"]) == 6 and all(x["epoch"] == i and math.isfinite(x["loss"])
                    for i, x in enumerate(row["recognition"], 1)), "Training configuration or epochs changed")
    for key in ("order_sha256", "rng_sha256"):
        require(all(re.fullmatch("[0-9a-f]{64}", r[key]) for r in rows.values())
                and len({r[key] for r in rows.values()}) == len(SEEDS)
                and all(len({rows[f"{arm}-{s}"][key] for arm in ARMS}) == 1 for s in SEEDS),
                "Unpaired training streams")


def fresh(path):
    require(not path.exists() and not path.is_symlink() and
            all(not (p / ".git").exists() for p in path.resolve().parents), "Expected new private output")


def seal(root):
    base = root / "keep48"
    target = base / "models.lock"
    fresh(target)
    states = {"parent": bundle(root / "printed-scratch01/syllable-27")}
    require(states["parent"][FILES[0]] == PARENT, "Changed baseline")
    rows = {}
    for tag in TAGS[1:]:
        folder = base / tag
        digests = bundle(folder)
        require((base / f"{tag}.hashes").read_text() == "".join(f"{d}  {k}\n" for k, d in digests.items()),
                "Changed transfer")
        report = json.loads((folder / "training.json").read_bytes(), object_pairs_hook=observer.unique)
        cfg = json.loads((folder / "config.json").read_bytes(), object_pairs_hook=observer.unique)
        require(report["model_sha256"] == digests[FILES[0]] and all(report[k] == v for k, v in cfg.items())
                and all(digest(Path(__file__).with_name(k)) == v for k, v in report["scripts"].items()),
                "Changed source, checkpoint or configuration")
        states[tag], rows[tag] = digests, report
    validate(rows)
    with target.open("x", encoding="ascii") as stream:
        print(json.dumps(states, sort_keys=True, separators=(",", ":")), file=stream)
    print(digest(target))


def verify(lock, pin, tag, model):
    require(lock.is_file() and not lock.is_symlink(), "Missing checkpoint lock")
    raw = lock.read_bytes()
    require(sha256(raw).hexdigest() == pin, "Changed checkpoint lock")
    states = json.loads(raw, object_pairs_hook=observer.unique)
    require(set(states) == set(TAGS) and states["parent"][FILES[0]] == PARENT and tag in TAGS
            and states[tag] == bundle(model), "Unexpected checkpoint")
    return states[tag][FILES[0]]


def run(args):
    import read_scratch as read
    import scratch_net
    import torch

    fresh(args.out)
    scripts = observer.sources(read, scratch_net)
    require(scripts["read_fields.py"] == OBSERVER, "Changed field observer")
    scripts["read_retention.py"] = digest(Path(__file__))
    model_sha = verify(args.lock, args.pin, args.tag, args.model)
    mode, n, expected = SPLITS[args.split]
    items = ink.manifest(args.input, expected)
    require(len(items) == n and args.input.resolve() not in args.out.resolve().parents, "Changed blind set")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and str(torch.cuda.get_device_properties(0).uuid) == GPU and torch.__version__ == "2.8.0+cu128"
            and torch.version.cuda == "12.8" and torch.backends.cudnn.allow_tf32, "Use the matched device")
    torch.manual_seed(observer.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    started = datetime.now(timezone.utc).isoformat()
    model, _ = read.load(args.model, model_sha, "cuda")

    def predict(lines):
        return read.predict(model, lines, "cuda")

    pattern = np.full((48, 130), 238, dtype=np.uint8)
    pattern[12:37, 10:55] = 36
    pattern[19:37, 73:118] = 32
    predict([observer.observe(pattern, mode)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    rows, times, rgb = observer.collect(args.input, items, mode, predict, torch.cuda.synchronize)
    seconds = time.monotonic() - start
    require(len(rows) == n and rgb == 0, "Unexpected output or color mode")
    args.out.mkdir(mode=0o700, parents=True)
    path = args.out / "predictions.jsonl"
    observer.write(path, rows)
    info = dict(tag=args.tag, split=args.split, mode=mode, n=n, lock_sha256=args.pin, model_sha256=model_sha,
                input_sha256=expected, predictions_sha256=digest(path), scripts=scripts, score_kind="ctc",
                timestamp=started, gpu=GPU, torch=torch.__version__, cuda=torch.version.cuda,
                batch=observer.BATCH, batch_seconds=times, seconds=seconds, regions=sum(len(r["words"]) for r in rows),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, **observer.widths(rows))
    observer.write(args.out / "summary.json", [info])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("seal").add_argument("root", type=Path)
    infer = sub.add_parser("read", allow_abbrev=False)
    for key in ("model", "lock", "input", "out"):
        infer.add_argument("--" + key, type=Path, required=True)
    infer.add_argument("--pin", required=True)
    infer.add_argument("--tag", required=True, choices=TAGS)
    infer.add_argument("--split", required=True, choices=SPLITS)
    options = cli.parse_args()
    if options.action == "seal":
        seal(options.root)
    else:
        run(options)
