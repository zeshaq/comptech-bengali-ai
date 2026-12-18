"""Blind CPU comparison of two fixed glyph views on the study 86 inputs.

Only the externally pinned manifest and the PNGs beside it enter the observer.
The low-level Reader glyph search gets original gray samples and dimensions.
Its returned token is not an amount claim. No labels or model text are used.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import multiprocessing
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
import time
from types import ModuleType

import numpy as np
from PIL import Image, __version__ as pillow, features


VERSION = "reader-amount94-v1"
READER = "704f61294ba2170a9d6bcdff672d9d7be24a6640"
COUNT, SIZE = 8064, (512, 80)
VIEWS = {"tight": 0, "pad": 2}
REASONS = ("no_region", "over_limit", "low_contrast", "unavailable", "segmentation", "geometry", "ambiguous")
SCRIPT = "eval/reader_amount94.py"
INK = "finetune/printed_words/ink.py"
PINS = {
    INK: "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172",
    "finetune/printed_words/read_fields.py": "e2eee4279e89cbc42db1ce6e595ba8cc4abc9a4cb6c4bbe1c7881f46b81ce686",
    "finetune/printed_words/read_amounts86.py": "54fb8c45074242be6d31bc82b0ee94f46ee1cda9c0d108b89a045476c815c055",
    "reader/digit_shapes.py": "67e225420aaa740cf8f2db346e40f8d98f191266c167334ddd752596d9b344a6",
    "reader/amount_shapes.py": "97461541cbb7281fdc91d43c53cbec74abec181216b1992e7466f24e300f6e17",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()


def geometry(rows):
    """Match read_amounts86.collect and its default-spaced, sorted JSON encoding."""
    digest = sha256()
    for row in rows:
        boxes = row["boxes"]
        record = dict(id=row["id"], extent=boxes[0] if boxes else [], boxes=boxes)
        digest.update((json.dumps(record, sort_keys=True, allow_nan=False)+"\n").encode())
    return digest.hexdigest()


def sources(reader):
    """Read two Git blobs, ignoring the Reader checkout, imports and bytecode."""
    root = Path(__file__).resolve().parents[1]
    env = dict(PATH=os.defpath, GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0",
               GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    blobs = {}
    for name in (SCRIPT, *PINS):
        if name.startswith("reader/"):
            try:
                data = subprocess.check_output(
                    ["git", "--no-replace-objects", "-C", reader, "cat-file", "blob", READER+":"+name],
                    env=env, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except (OSError, subprocess.CalledProcessError):
                raise ValueError("Missing reviewed Reader sources") from None
        else:
            path = root/name
            require(path.is_file() and path.resolve() == path, "Wrong observer source")
            data = path.read_bytes()
        if name in PINS:
            require(sha256(data).hexdigest() == PINS[name], "Changed observer dependency")
        blobs[name] = data
    return blobs


def modules(blobs):
    """No package initializers. Compile only the three verified sources in a private namespace."""
    prefix = "_glyph94_" + secrets.token_hex(12)
    package = sys.modules[prefix] = ModuleType(prefix)
    package.__path__ = []
    try:
        for filename in (INK, "reader/digit_shapes.py", "reader/amount_shapes.py"):
            body = blobs[filename]
            require(sha256(body).hexdigest() == PINS[filename], "Changed observation source")
            key = Path(filename).stem
            name = prefix+"."+key
            module = sys.modules[name] = ModuleType(name)
            module.__package__ = prefix
            setattr(package, key, module)
            exec(compile(body, filename, "exec"), vars(module))
        return package.ink, package.amount_shapes
    finally:
        for name in tuple(sys.modules):
            if name == prefix or name.startswith(prefix+"."):
                del sys.modules[name]


def fonts(shapes):
    found = {}
    for name in shapes.FONTS:
        try:
            found[name] = sha256((shapes.FONT_ROOT/(name+".ttf")).read_bytes()).hexdigest()
        except OSError:
            found[name] = None
    return found


def runtime():
    return dict(python=sys.version.split()[0], numpy=np.__version__, pillow=pillow,
                freetype=features.version("freetype2"))


def private(path, directory=False):
    s = path.lstat()
    require(s.st_uid == os.getuid() and not s.st_mode & 0o077 and
            (stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1),
            "Expected owner-only local storage")


def fresh(out, data):
    private(out.parent, True)
    require(out.absolute() == out.resolve() and not out.exists() and not out.is_symlink()
            and not out.resolve().is_relative_to(data.resolve())
            and not any((p/".git").exists() for p in out.resolve().parents), "Use a new private directory outside Git")


def unique(pairs):
    item = dict(pairs)
    require(len(item) == len(pairs), "Duplicate input key")
    return item


def manifest(data, pin):
    private(data, True)
    require(data.absolute() == data.resolve(), "Unexpected input link")
    path = data/"manifest.jsonl"
    private(path)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "Changed blind manifest")
    items = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    require(len(items) == COUNT, "Incomplete blind inventory")
    previous = ""
    for row in items:
        require(type(row) is dict and row.keys() == {"id", "image_sha256", "img", "width", "height"}
                and type(row["width"]) is type(row["height"]) is int and (row["width"], row["height"]) == SIZE
                and type(row["id"]) is str and re.fullmatch("[a-f0-9]{64}", row["id"])
                and row["id"] == row["image_sha256"] and row["img"] == row["id"]+".png"
                and previous < row["id"], "Expected sorted unique anonymous images")
        previous = row["id"]
    require({p.name for p in data.iterdir()} == {"manifest.jsonl", *(x["img"] for x in items)},
            "Extraneous or missing blind file")
    return items


def image_bytes(data, item):
    path = data/item["img"]
    private(path)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == item["id"], "Changed image bytes")
    return raw


def field_boxes(ink, pixels):
    # Exactly read_fields.observe(..., "field") followed by regions([]).
    line = replace(ink.Line.observe(pixels), gaps=[])
    boxes = line.regions([])
    require(boxes == ([list(line.extent)] if line.extent else []), "Unexpected field geometry")
    return boxes


def view(pixels, boxes, padding, amount):
    if not boxes:
        return dict(box=[], token=None, reason="no_region")
    x, y, u, v = boxes[0]
    rows, cols = pixels.shape
    x, y, u, v = max(0, x-padding), max(0, y-padding), min(cols, u+padding), min(rows, v+padding)
    w, h = u-x, v-y
    box = [x, y, u, v]
    if w > 1024 or h > 128 or w*h > 32768:
        return dict(box=box, token=None, reason="over_limit")
    # Reader owns the symbol set, including the treatment of lookalikes.
    token, reason = amount.read(w, h, pixels[y:v, x:u].tobytes(), lambda: None)
    if token is None:
        require(reason in REASONS[2:], "Unknown glyph failure")
    else:
        require(reason is None and type(token) is str and 0 < len(token) <= amount.MAX_GLYPHS
                and set(token) <= set(amount.ALPHABET), "Invalid glyph response")
    return dict(box=box, token=token, reason=reason)


def observe(data, item, ink, amount):
    start = time.process_time()
    with Image.open(BytesIO(image_bytes(data, item)), formats=["PNG"]) as image:
        require(image.size == SIZE and image.mode == "L" and image.n_frames == 1
                and "transparency" not in image.info, "Expected a single opaque grayscale PNG")
        pixels = np.asarray(image)
    boxes = field_boxes(ink, pixels)
    views = {name: view(pixels, boxes, padding, amount) for name, padding in VIEWS.items()}
    return dict(id=item["id"], boxes=boxes, **views), time.process_time()-start


def offline(event, args):
    if event.startswith("socket."):
        raise PermissionError("Offline observation only")


def initialize(data, blobs, expected):
    global _worker
    sys.addaudithook(offline)
    require(Path(__file__).read_bytes() == blobs[SCRIPT], "Changed worker code")
    ink, amount = modules(blobs)
    require((runtime(), fonts(amount.shapes)) == expected, "Changed worker environment")
    _worker = data, ink, amount


def process(item):
    data, ink, amount = _worker
    return observe(data, item, ink, amount)


def collect(data, items, blobs, workers, ink, amount, expected):
    if workers == 1:
        return [observe(data, item, ink, amount) for item in items]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize, initargs=(data, blobs, expected)) as pool:
        return list(pool.map(process, items, chunksize=16))


def run(data, pin, reader, out, workers=1):
    start_utc = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    require(type(workers) is int and workers in (1, 4), "Expected one or four workers")
    fresh(out, data)
    items = manifest(data, pin)
    blobs = sources(reader)
    ink, amount = modules(blobs)
    expected = runtime(), fonts(amount.shapes)
    tick = time.monotonic()
    results = collect(data, items, blobs, workers, ink, amount, expected)
    observed = time.monotonic()
    rows = [row for row, _ in results]
    require([r["id"] for r in rows] == [x["id"] for x in items], "Lost or reordered image")
    counts = {view: dict.fromkeys(("token", *REASONS), 0) for view in VIEWS}
    for row in rows:
        for view in VIEWS:
            counts[view][row[view]["reason"] or "token"] += 1
    require(manifest(data, pin) == items and sources(reader) == blobs
            and (runtime(), fonts(amount.shapes)) == expected, "Input, code or font drift")
    for item in items:
        image_bytes(data, item)
    checked = time.monotonic()
    raw = b"".join(encode(row) for row in rows)
    receipt = dict(version=VERSION, inputs=pin, n=len(rows), regions=sum(len(r["boxes"]) for r in rows),
                   geometry=geometry(rows), observations=sha256(raw).hexdigest(), reader=READER,
                   scripts={name: sha256(b).hexdigest() for name, b in blobs.items()},
                   fonts=expected[1], font_pins=amount.shapes.FONTS, runtime=expected[0], workers=workers,
                   counts=counts, timing=dict(start_utc=start_utc, observe_seconds=observed-tick,
                       worker_cpu_seconds=sum(cost for _, cost in results), recheck_seconds=checked-observed,
                       elapsed_seconds=time.monotonic()-start))
    fresh(out, data)
    out.mkdir(mode=0o700)
    for name, content in (("observations.jsonl", raw), ("summary.json", encode(receipt))):
        path = out/name
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as dst:
            dst.write(content)
        private(path)
        require(path.read_bytes() == content, "Observation write failed")
    return receipt


if __name__ == "__main__":
    os.umask(0o077)
    sys.addaudithook(offline)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("data", "reader", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--workers", type=int, choices=(1,4), default=1)
    args = cli.parse_args()
    try:
        summary = run(**vars(args))
    except Exception:
        sys.exit("Observation aborted. Verify source pins, owner-only inputs, worker runtime and fresh output.")
    print(sha256(encode(summary)).hexdigest())
