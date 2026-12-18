"""Pack four gap treatments by line. Use original invented training images only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import __version__ as PILLOW

import cut_training_data as previous
import ink
from ink import require


BUILDER = "5ddb11bb21d80ba8e0f1e4b551c3b57fa7b9d49dca1e77b36c31b869bdc356ae"
REPLAY = dict(masks="71fca1da4ab8703b4d5f9cc7dc5751385f7b6a6b6793b63b89da5ab55297c371",
              widths="3628b0d35eaf1256036fff99558dd88ab42e6e516471e1e9d8a5f2e537d08944",
              targets="fb4e876a836f6920d86df048ff2279c8f4eb9cadf05d6ad7153945e84901cf5b")
VIEWS = ("original", "shortened", "middle", "uneven")
LINES, GAPS = 33792, previous.N
SCHEMA = dict(masks=("uint8", (4, GAPS, 32, 64)), geometry=("float32", (4, GAPS, 5)),
              offsets=("int32", (LINES+1,)), targets=("uint8", (GAPS,)))


def geometry(line):
    """Only local geometry available from the original foreground at inference."""
    if not line.gaps:
        return
    start, top, stop, bottom = line.extent
    h = bottom-top
    for i, (a, b) in enumerate(line.gaps):
        first, last = i == 0, i == len(line.gaps)-1
        left = start if first else line.gaps[i-1][1]
        right = stop if last else line.gaps[i+1][0]
        require(left < a < b < right and h > 0, "Invalid ink run or gap")
        yield (b-a)/h, (a-left)/h, (right-b)/h, float(first), float(last)


def compress(line, flags, mode, rng):
    """Vary only the columns between supervised words. Keep every positive mask pixel."""
    require(mode in VIEWS[2:] and len(flags) == len(line.gaps), "Unknown treatment or labels")
    n = sum(flags)
    if not n:
        return line
    if mode == "middle":
        base = rng.uniform(.14, .32)
        widths = [base * rng.uniform(.8, 1.2) for _ in range(n)]
    else:
        # When possible, include one of each. Never condition on script or text.
        types = ([0, 1] + [rng.randrange(2) for _ in range(n-2)]) if n >= 2 else [rng.randrange(2)]
        rng.shuffle(types)
        widths = [rng.uniform(.025, .16) if k == 0 else rng.uniform(.25, .50) for k in types]
    h = line.extent[3] - line.extent[1]
    keep = np.ones(line.ink.shape[1], dtype=bool)
    for ((left, right), target) in zip(line.gaps, flags, strict=True):
        if target:
            w = min(right-left, max(1, round(h * widths.pop())))
            keep[left+w:right] = False
    require(not widths and not line.ink[:, ~keep].any(), "Lost mask ink or boundary")
    mask = np.ascontiguousarray(line.ink[:, keep])
    runs = ink.runs(mask.any(axis=0))
    gaps = [(a[1], b[0]) for a, b in zip(runs, runs[1:])]
    bounds = (runs[0][0], line.extent[1], runs[-1][1], line.extent[3])
    return ink.Line(line.pixels[:, keep], mask, gaps, bounds)


def sources():
    require(ink.digest(Path(ink.__file__)) == previous.INK and ink.digest(Path(previous.__file__)) == BUILDER,
            "Unexpected training inputs or helpers")
    return dict(script=ink.digest(Path(__file__)), previous=BUILDER, ink=previous.INK,
                labels=previous.LABELS, images=previous.BLIND, views=list(VIEWS), seed=previous.SEED)


def sequence_ids(offsets, targets):
    """Use a single presentation of each unmodified singleton. Skip lines without candidates."""
    lengths = np.diff(offsets)
    require(int(offsets[0]) == 0 and int(offsets[-1]) == len(targets) and np.all(lengths >= 0),
            "Broken line offsets")
    positive = np.diff(np.concatenate(([0], np.cumsum(targets, dtype=np.int64)))[offsets])
    used, multi = np.flatnonzero(lengths), np.flatnonzero(positive)
    return np.concatenate([used] + [multi + v * len(lengths) for v in range(1, 4)])


def prepare(train, out):
    meta = sources()
    require(not out.is_symlink() and not out.exists() and
            not any((d / ".git").exists() for d in out.resolve().parents), "Fresh private destination required")
    require(ink.digest(train / "manifest.jsonl") == previous.LABELS, "Original training labels required")
    folder = train / "inputs"
    items = ink.manifest(folder, previous.BLIND)
    require(len(items) == LINES, "Wrong training split")
    out.mkdir(mode=0o700)
    arrays = {k: np.lib.format.open_memmap(out/(k+".npy"), mode="w+", dtype=d, shape=s)
              for k, (d, s) in SCHEMA.items()}
    rng = random.Random(previous.SEED)
    alternate = random.Random("line-context-1")
    arrays["offsets"][0] = 0
    start = time.monotonic()
    index = multi = 0
    with (train / "manifest.jsonl").open("rb") as f:
        for i, (item, label) in enumerate(zip(items, f, strict=True), 1):
            ref = json.loads(label)
            require({k: ref[k] for k in ink.KEYS} == item and ref["blank"] is (not ref["words"]),
                    "Invalid training alignment")
            line = ink.Line.observe(ink.load_image(folder, item))
            flags = line.targets(ref["words"])
            multi += int(any(flags))
            end = index + len(flags)
            arrays["offsets"][i], arrays["targets"][index:end] = end, flags
            lines = [line, previous.shorten(line, flags, rng),
                     *(compress(line, flags, view, alternate) for view in VIEWS[2:])]
            for v, other in enumerate(lines):
                require(len(other.gaps) == len(flags), "Changed candidate count")
                if v and other is line:
                    for name in ("masks", "geometry"):
                        arrays[name][v, index:end] = arrays[name][0, index:end]
                    continue
                for j, ((mask, ratio), geom) in enumerate(zip(other.contexts(), geometry(other), strict=True), index):
                    require(geom[0] == ratio, "Inconsistent gap width")
                    arrays["masks"][v, j] = mask
                    arrays["geometry"][v, j] = geom
            index = end
    require(index == GAPS and multi == 12288, "Unexpected population")
    for x in arrays.values():
        x.flush()
    widths = arrays["geometry"][:, :, 0]
    labels = arrays["targets"]
    require(int(labels.sum()) == 43008 and np.all(widths > 0) and np.all(widths <= widths[:1])
            and np.all((widths == widths[:1]) | labels.astype(bool)) and
            np.all(arrays["geometry"][:, :, 1:] == arrays["geometry"][:1, :, 1:]), "Changed other geometry")
    # Hash the first two views with the original NPY shapes and headers.
    class Sink:
        def __init__(self):
            self.h = hashlib.sha256()

        def write(self, data):
            self.h.update(data)
            return len(data)

    for key, a in dict(masks=arrays["masks"][:2], widths=widths[:2], targets=labels).items():
        sink = Sink()
        np.lib.format.write_array(sink, np.ascontiguousarray(a), allow_pickle=False)
        require(sink.h.hexdigest() == REPLAY[key], "Original paired arrays differ")
    offsets = arrays["offsets"]
    sequence = sequence_ids(offsets, labels)
    meta.update(lines=LINES, multi=multi, gaps=index, max_length=int(np.diff(offsets).max()),
                views_used=len(sequence), tokens=int(np.diff(offsets)[sequence % LINES].sum()),
                reduced=np.count_nonzero(widths != widths[:1], axis=1).tolist(), original_arrays=REPLAY,
                files={name: previous.file_sha(out/(name+".npy")) for name in SCHEMA},
                seconds=time.monotonic()-start, numpy=np.__version__, pillow=PILLOW)
    with (out/"info.json").open("x") as f:
        print(json.dumps(meta, sort_keys=True, allow_nan=False), file=f)
    print("receipt", ink.digest(out/"info.json"), "views", meta["views_used"], "tokens", meta["tokens"])


def load(folder, expected):
    path = folder/"info.json"
    require(not folder.is_symlink() and not path.is_symlink() and ink.digest(path) == expected, "Review receipt")
    info = json.loads(path.read_bytes())
    require(all(info[k] == v for k, v in sources().items()) and info["original_arrays"] == REPLAY,
            "Unreviewed training recipe")
    arrays = {}
    for key, (dtype, shape) in SCHEMA.items():
        path = folder/(key+".npy")
        require(not path.is_symlink() and previous.file_sha(path) == info["files"][key], "Changed packed data")
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        require(data.shape == shape and data.dtype == np.dtype(dtype) and data.flags.c_contiguous,
                "Invalid packed training data")
        arrays[key] = data
    seq = sequence_ids(arrays["offsets"], arrays["targets"])
    lens = np.diff(arrays["offsets"])
    require(len(seq) == info["views_used"] and int(lens.max()) == info["max_length"]
            and int(lens[seq % LINES].sum()) == info["tokens"], "Line sequence mismatch")
    return info, arrays, seq


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("out", type=Path)
    prepare(**vars(parser.parse_args()))
