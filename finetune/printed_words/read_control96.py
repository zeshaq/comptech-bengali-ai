"""Study 96. Frozen study 86 field control on a separately pinned blind panel, CPU only."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.umask(0o077)
    if __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    # read_support91 imports Torch before isolate() is callable from another module.
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MKL_NUM_THREADS="4", OMP_NUM_THREADS="4",
                      MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1",
                      ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT",
                      TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")

import numpy as np
import torch

import ink
from ink import digest, require
import read_amounts86 as frozen
import read_scratch as read
import read_support91 as cpu
import scratch_net

LOCK = "1e6c201738a3c6bc2e1884253c874a78f7c5a390ff0a30380328fc9af5a46c0f"
TAGS = tuple(f"{arm}-{seed}" for arm in ("marks", "joint") for seed in (1217, 1218, 1219))
ROOT = Path(__file__).resolve().parent
PINS = {
    "read_amounts86.py": "54fb8c45074242be6d31bc82b0ee94f46ee1cda9c0d108b89a045476c815c055",
    "read_support91.py": "57f1e57b1e6152bd9a545ca24ed3cf28e1860db4eb62554f38d95f1120604b68",
}
DEVICE = torch.device("cpu")


def sources():
    modules = (ink, frozen, frozen.old, frozen.observer, read, scratch_net, cpu)
    require(all(Path(m.__file__).absolute() == ROOT/(m.__name__+".py") for m in modules)
            and Path(__file__).absolute() == ROOT/"read_control96.py"
            and not any(Path(m.__file__).is_symlink() for m in modules) and not Path(__file__).is_symlink(),
            "Indirect control sources")
    files = frozen.sources()
    files.update(frozen.observer.sources(read, scratch_net))
    files["read_support91.py"] = digest(ROOT/"read_support91.py")
    files["read_control96.py"] = digest(ROOT/"read_control96.py")
    require(all(files[name] == pin for name, pin in PINS.items()), "Changed control sources")
    return files


def roster(args):
    """Check every eligible bundle, even when the changed one would not be loaded."""
    cpu.private(args.out.parent)
    cpu.private(args.data)
    cpu.private(args.lock.parent)
    cpu.regular(args.lock)
    require(args.tag in TAGS and args.model.absolute() == (args.lock.parent/args.tag).absolute()
            and not os.path.lexists(args.out) and args.out.resolve() == args.out.absolute()
            and all(p.resolve() not in args.out.resolve().parents for p in (args.data, args.lock.parent))
            and args.lock.parent.resolve() not in args.data.resolve().parents,
            "Require a frozen model and separate fresh output")
    weights = {}
    for tag in TAGS:
        folder = args.lock.parent/tag
        cpu.private(folder)
        for name in frozen.FILES:
            cpu.regular(folder/name)
        # The lock's historical input digest belongs to study 86 only.
        weights[tag], _ = frozen.verify(args.lock, LOCK, tag, folder)
    return weights


def manifest(folder, pin):
    path = folder/"manifest.jsonl"
    cpu.regular(path)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "Wrong blind inventory digest")
    items = [json.loads(b, object_pairs_hook=frozen.observer.unique) for b in raw.splitlines()]
    require(len(items) == frozen.COUNT and all(
            type(r) is dict and r.keys() == ink.KEYS and type(r["id"]) is str
            and re.fullmatch("[0-9a-f]{64}", r["id"]) and r["id"] == r["image_sha256"]
            and r["img"] == r["id"]+".png" and type(r["width"]) is type(r["height"]) is int
            and (r["width"], r["height"]) == (512, 80) for r in items), "Invalid blind item")
    require([r["id"] for r in items] == sorted({r["id"] for r in items})
            and {p.name for p in folder.iterdir()} == {path.name, *(r["img"] for r in items)},
            "Repeated, unordered or unexpected blind files")
    for r in items:
        cpu.regular(folder/r["img"])
    return items


def project(folder, items):
    """Independently check the full uncut extent before loading the recognizer."""
    proof = sha256()
    for item in items:
        pixels, rgb = frozen.observer.load_image(folder, item)
        require(not rgb, "Require opaque grayscale PNG")
        line = ink.Line.observe(pixels)
        boxes = line.regions([False]*len(line.gaps))
        proof.update(frozen.encoded(dict(id=item["id"], extent=list(line.extent), boxes=boxes)))
    return proof.hexdigest()


def fingerprint(module):
    """Same ordered parameter and buffer bytes as train_cuts.fingerprint."""
    h = sha256()
    for name, tensor in sorted(module.state_dict().items()):
        require(tensor.device == DEVICE and (not tensor.is_floating_point() or tensor.dtype == torch.float32),
                "Unexpected device or precision")
        h.update(name.encode()+b"\0")
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def state(model):
    require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()),
            "Expected a frozen recognizer")
    return dict(frozen_cuts=fingerprint(model.cuts), reader_sha256=fingerprint(model.reader))


def observe(folder, items, model):
    def predict(lines):
        require(all(not line.gaps for line in lines), "Unexpected cut candidates")
        return read.predict(model, lines, DEVICE)

    sample = np.full((80, 512), 242, dtype=np.uint8)
    sample[19:53, 112:178], sample[22:53, 208:390] = 31, 35
    with torch.inference_mode():
        predict([frozen.field(sample)])
        rows, times, geometry = frozen.collect(folder, items, predict, lambda: None)
    require(len(times) == frozen.COUNT//frozen.BATCH and all(math.isfinite(t) and t > 0 for t in times)
            and len(rows) == len(items), "Incomplete observation")
    for item, row in zip(items, rows, strict=True):
        words = row["words"]
        require(row == dict(item, words=words) and type(words) is list and len(words) <= 1
                and all(w.keys() == {"box", "text", "score"} and type(w["text"]) is str
                        and type(w["score"]) is float and 0 <= w["score"] <= 1
                        and all(type(v) is int for v in w["box"]) for w in words),
                "Invalid raw observation")
    return rows, times, geometry


def run(args):
    runtime = cpu.configure()
    scripts = sources()
    weights = roster(args)
    items = manifest(args.data, args.pin)
    expected = project(args.data, items)
    stamp = datetime.now(timezone.utc).isoformat()
    model, _ = read.load(args.model, weights[args.tag], DEVICE)
    model.requires_grad_(False)
    hashes = state(model)
    training = json.loads((args.model/"training.json").read_bytes(), object_pairs_hook=frozen.observer.unique)
    require(all(training[k] == v for k, v in hashes.items()), "Restored state differs from training")
    rows, times, geometry = observe(args.data, items, model)
    require(expected == geometry and state(model) == hashes and cpu.settings() == runtime
            and sources() == scripts and roster(args) == weights and manifest(args.data, args.pin) == items
            and all(digest(args.data/r["img"]) == r["id"] for r in items), "Control drift")
    args.out.mkdir(mode=0o700)
    predictions = args.out/"predictions.jsonl"
    frozen.observer.write(predictions, rows)
    report = dict(tag=args.tag, lock=LOCK, model=weights[args.tag], scripts=scripts, inputs=args.pin,
                  batch=frozen.BATCH, timestamp=stamp, n=len(rows), predictions=digest(predictions),
                  geometry=geometry, batch_seconds=times, regions=sum(len(r["words"]) for r in rows),
                  **frozen.observer.widths(rows), **hashes, **runtime)
    receipt = args.out/"summary.json"
    with receipt.open("xb") as f:
        f.write(frozen.encoded(report))
    return digest(receipt)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model", "lock", "data", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--tag", choices=TAGS, required=True)
    cli.add_argument("--pin", required=True)
    print(run(cli.parse_args()))


if __name__ == "__main__":
    main()
