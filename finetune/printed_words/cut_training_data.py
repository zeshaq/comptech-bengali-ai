"""Build two position-paired sets of classifier views from the original training split only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import __version__ as pillow

from ink import KEYS, Line, digest, load_image, manifest, require, runs

LABELS = "d4d88da2a2e772ebf8c4faafdfb23925a73d16da36c20ca63cbd138a1760b322"
BLIND = "0875e0fe8c700e56f60595b21aa1e3a785facd0f2f15250383fc0aca4931b090"
INK = "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172"
SEED = 1217
N = 309747
VIEWS = ("original", "shortened")
SCHEMA = {"masks": ("uint8", (2, N, 32, 64)), "widths": ("float32", (2, N)), "targets": ("uint8", (N,))}


def shorten(line, flags, rng):
    """Drop only blank columns within supervised interword spaces. Retain all ink exactly."""
    require(len(line.gaps) == len(flags), "Incomplete gap labels")
    if not any(flags):
        return line
    height = line.extent[3] - line.extent[1]
    keep = np.ones(line.ink.shape[1], dtype=bool)
    widths = []
    scale = rng.uniform(.025, .21)
    for (a, b), boundary in zip(line.gaps, flags, strict=True):
        width = b - a
        if boundary:
            width = min(width, max(1, round(height * scale * rng.uniform(.75, 1.25))))
            keep[a + width:b] = False
        widths.append(width)
    require(not line.ink[:, ~keep].any(), "Cannot remove foreground")
    mask = np.ascontiguousarray(line.ink[:, keep])
    cols = runs(mask.any(axis=0))
    gaps = [(a[1], b[0]) for a, b in zip(cols, cols[1:])]
    require([b - a for a, b in gaps] == widths and mask.sum() == line.ink.sum(), "Lost ink or gap")
    bounds = (cols[0][0], line.extent[1], cols[-1][1], line.extent[3])
    return Line(line.pixels[:, keep], mask, gaps, bounds)


def allocate(out):
    return {name: np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)
            for name, (dtype, shape) in SCHEMA.items()}


def file_sha(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def prepare(train, out):
    require(not out.is_symlink() and not out.exists() and
            not any((p / ".git").exists() for p in out.resolve().parents), "Fresh private destination required")
    require(digest(Path(__file__).with_name("ink.py")) == INK and digest(train / "manifest.jsonl") == LABELS,
            "Original ink and training labels required")
    inputs = train / "inputs"
    items = manifest(inputs, BLIND)
    require(len(items) == 33792, "Unexpected training population")
    out.mkdir(mode=0o700)
    arrays = allocate(out)
    start = time.monotonic()
    i = blank = positive = changed = 0
    rng = random.Random(SEED)
    with (train / "manifest.jsonl").open("rb") as records:
        for item, raw in zip(items, records, strict=True):
            record = json.loads(raw)
            require({k: record[k] for k in KEYS} == item and record["blank"] is (not record["words"]),
                    "Training image or target mismatch")
            blank += int(record["blank"])
            line = Line.observe(load_image(inputs, item))
            flags = line.targets(record["words"])
            other = shorten(line, flags, rng)
            for original, altered, target in zip(line.contexts(), other.contexts(), flags, strict=True):
                require(0 < altered[1] <= original[1] and (target or original[1] == altered[1]),
                        "Intraword gap width changed")
                for view, (mask, width) in enumerate((original, altered)):
                    arrays["masks"][view, i] = mask
                    arrays["widths"][view, i] = width
                arrays["targets"][i] = target
                i += 1
                changed += int(original[1] != altered[1])
                positive += int(target)
    require((i, positive, blank) == (N, 43008, 1024) and 0 < changed <= positive, "Wrong training totals")
    for value in arrays.values():
        value.flush()
    info = dict(views=VIEWS, positive=positive, gaps=i, changed=changed, lines=len(items), blanks=blank,
                seed=SEED, labels=LABELS, inputs=BLIND, ink=INK, pillow=pillow, numpy=np.__version__,
                builder=digest(Path(__file__)), seconds=time.monotonic() - start,
                files={name: file_sha(out / (name + ".npy")) for name in SCHEMA})
    path = out / "info.json"
    with path.open("x") as f:
        print(json.dumps(info, sort_keys=True, allow_nan=False), file=f)
    print("gaps", i, "shortened", changed, "receipt", digest(path))


def load(directory, expected):
    """Review the producer receipt before opening exact packed arrays. No Python object arrays."""
    path = directory / "info.json"
    require(not directory.is_symlink() and not path.is_symlink() and digest(path) == expected,
            "Unreviewed gap data")
    info = json.loads(path.read_bytes())
    require(info["builder"] == digest(Path(__file__)) and info["views"] == list(VIEWS)
            and info["ink"] == INK and info["inputs"] == BLIND and info["labels"] == LABELS
            and info["gaps"] == N and info["positive"] == 43008 and info["lines"] == 33792
            and info["blanks"] == 1024 and info["seed"] == SEED, "Unrecognized data producer")
    arrays = {}
    for name, (dtype, shape) in SCHEMA.items():
        file = directory / (name + ".npy")
        require(not file.is_symlink() and file_sha(file) == info["files"][name], "Changed training arrays")
        a = np.load(file, allow_pickle=False)
        require(a.dtype == np.dtype(dtype) and a.shape == shape and a.flags.c_contiguous,
                "Wrong type or shape")
        arrays[name] = a
    y, (base, shorter) = arrays["targets"], arrays["widths"]
    require(np.isin(y, [0, 1]).all() and int(y.sum()) == info["positive"]
            and np.isfinite(base).all() and (shorter > 0).all() and (shorter <= base).all()
            and np.all((base == shorter) | y.astype(bool))
            and int((base != shorter).sum()) == info["changed"], "Unexpected boundary training data")
    return arrays


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("out", type=Path)
    prepare(**vars(parser.parse_args()))
