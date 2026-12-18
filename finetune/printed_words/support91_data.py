"""Shared data format and geometry for the independent numeric detector."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image

from ink import require


COUNT = {"train": 21504, "fit": 10752, "dev": 10752}
PROTOCOL = "0fd2403206b43efc5735a622657f10bb6be94a4f80c5dd3d34606702d24dbada"
PREPARE = Path(__file__).resolve().parents[2]/"eval"/"print_support91_prepare.py"


def encoded(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def digest(file):
    with file.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def private(path, directory=True):
    require(path.absolute() == path.resolve() and path.stat().st_uid == os.getuid()
            and not path.stat().st_mode & 0o077 and (path.is_dir() if directory else
            path.is_file() and path.stat().st_nlink == 1)
            and not any(os.path.lexists(p/".git") for p in path.parents),
            "Use direct private storage outside repositories")
    if directory:
        require(not os.path.lexists(path/".git"), "Refuse repository output")


def read(file, expected):
    private(file, False)
    raw = file.read_bytes()
    require(pin(expected) and sha256(raw).hexdigest() == expected, "Wrong receipt")
    obj = json.loads(raw)
    require(raw == encoded(obj), "Noncanonical receipt")
    return obj


def write(file, obj):
    with file.open("xb") as stream:
        stream.write(encoded(obj))
    return digest(file)


def sources():
    local = Path(__file__).resolve()
    require(digest(local.with_name("SUPPORT91.md")) == PROTOCOL, "Changed protocol")
    return {p.name: digest(p) for p in (local, PREPARE, local.with_name("ink.py"),
            local.with_name("SUPPORT91.md"))}


def normalize(pixels):
    """Use integer round-half-up before Pillow bilinear resizing of the whole band."""
    require(pixels.dtype == np.uint8 and pixels.ndim == 2 and pixels.size, "Expected grayscale")
    paper = int(pixels.max())
    scale = max(paper - int(pixels.min()), 16)
    ink = paper - pixels.astype(np.uint16)
    levels = (255 * ink + scale//2) // scale
    return np.asarray(Image.fromarray(levels.astype(np.uint8)).resize((1024, 64), Image.Resampling.BILINEAR))


def spans(words, width):
    require(type(width) is int and 4 <= width <= 2048, "Invalid band width")
    for word in words:
        if any(ch.isdecimal() for ch in word["text"]):
            x, _, u, _ = word["box"]
            require(type(x) is type(u) is int and 0 <= x < u <= width, "Invalid numeric word")
            yield x*512//width, (u*512-1)//width


def targets(words, width):
    labels = np.zeros((3, 512), dtype=np.uint8)
    count = 0
    for start, end in spans(words, width):
        labels[0, start:end+1] = 1
        labels[1, start] = labels[2, end] = 1
        count += 1
    return labels, count


def arrays(root, receipt, split):
    """Verify all files before opening. No labels or page information for either observation stage."""
    private(root)
    meta = read(root/"summary.json", receipt)
    n = COUNT[split]
    shapes = {"bands.u8": (n, 64, 1024)}
    if split == "train":
        shapes["targets.u8"] = (n, 3, 512)
    require(meta["split"] == split and meta["n"] == n and pin(meta["inputs"])
            and meta["sources"] == sources() and meta["files"].keys() == shapes.keys()
            and (split == "train") == ("targets" in meta) and (split == "train") == ("panel" in meta)
            and {p.name for p in root.iterdir()} == {"summary.json", *shapes}, "Wrong array archive")
    values = []
    for name, shape in shapes.items():
        path = root/name
        private(path, False)
        require(path.stat().st_size == np.prod(shape) and digest(path) == meta["files"][name],
                "Changed prepared array")
        values.append(np.memmap(path, mode="c", dtype=np.uint8, shape=shape))
    if split == "train":
        totals = values[1].sum(axis=(0, 2)).tolist()
        require(pin(meta["panel"]) and values[1].max() == 1 and totals == meta["targets"]["positive"]
                and meta["targets"]["collisions"] == [meta["targets"]["fields"]-x for x in totals[1:]],
                "Wrong target statistics")
    return meta, values
