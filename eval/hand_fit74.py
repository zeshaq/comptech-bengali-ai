"""Private CPU feature stage for the TRAIN fit folders only.

features(gray) consumes a full, unrotated OpenCV grayscale page.
verify(root, pin) returns (cues, records) in ascending raw-cue digest order.
stage(data, train, lines47, out, replay=pin) also reproduces the original
source checks, features, geometry and receipt byte for byte.

Keep all derivatives on this workstation. No labels, inference or network.
"""
import argparse
from collections import Counter
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import PIL
from PIL import Image

if __package__:
    from . import hand_page67 as base
else:
    import hand_page67 as base

check, digest, packed, read = base.check, base.digest, base.packed, base.read
VERSION = "hand-fit74-v1"
BASE = "455247a4fc186afdc97e0cccfa5e87a547f0de85bc211db1a97d5d74358d895f"
ALLOW = "df0c2b496a723f7fa41fee3e07776bd09faad48c12beacc92bf94cd538fb2a14"
SOURCE = "ca19f822a07080ffc00262a941bc9f2cabde1917769cdaed1e16b7f0c39b7bd4"
BUCKETS = {512: 4395, 768: 5801, 1024: 968, 1280: 67, 1536: 3}
GROUPS = 127
SHAPE = (619, 2, 768, 128)
STACK = dict(python="3.12.3", pillow="10.2.0", numpy="2.5.5", cv2="5.1.0")
CHANGES = "Fit-only subset, downsampled grayscale darkness and local contrast, projected line rectangles"


def features(gray):
    """Return contiguous uint8 (2, 768, 128). No geometry or thresholds."""
    check(isinstance(gray, np.ndarray) and gray.dtype == np.uint8 and gray.ndim == 2 and gray.size,
          "Expected a nonempty uint8 grayscale plane")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    sigma = max(1., 0.012 * min(gray.shape))
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    local = cv2.convertScaleAbs(cv2.subtract(blur, gray), alpha=2.0)
    return np.stack([cv2.resize(img, (128, 768), interpolation=cv2.INTER_AREA)
                     for img in (255-gray, local)])


def _selection(raw, index, reserved, shifted, excluded=8):
    """Check #47 membership. Discard the suffix before JSON parsing on both passes."""
    other, split, _ = base.selection(raw, index, reserved, shifted, groups=excluded)
    lines, slots = raw.splitlines(), index.splitlines()
    forbidden = set(reserved) | set(shifted) | set(shifted.values())
    fit, seen = {}, set()
    for i in split["fit"]:
        header = lines[i].partition(b', "ref": ')[0]
        row = json.loads(header + b"}")
        name = row["img"].rsplit("_", 1)[0]
        ordinal = base.integrity.line_id(name, row["img"])
        slot = json.loads(slots[i])
        key = slot["bucket"], slot["slot"]
        check(name not in forbidden and key not in seen and row["img"] == f"{name}_{ordinal}.jpg"
              and re.fullmatch("[0-9a-f]{64}", row["image_sha256"]), "Invalid fit member")
        seen.add(key)
        folder, members = fit.setdefault(name, (row["writer"], {}))
        check(folder == row["writer"] and ordinal not in members, "Inconsistent fit page")
        members[ordinal] = (row["image_sha256"], key[0])
    writers = {w for w, _ in fit.values()}
    check(not writers.intersection("bn_"+s.partition("_")[0] for s in other),
          "Diagnostic folder in fit roster")
    ordered = sorted(writers, key=lambda w: (digest(("bn-hand-lines-v1/"+w).encode()), w))
    groups = {w: i for i, w in enumerate(ordered)}
    return {s: (groups[w], d) for s, (w, d) in fit.items()}, split, seen


def _approved(train, lines47):
    base.private(train)
    base.private(lines47)
    receipt = json.loads(read(lines47/"summary.json", base.SUMMARY47, restricted=True))
    read(Path(base.__file__), BASE)
    read(Path(base.integrity.__file__), base.INTEGRITY)
    for name in ("stage", "inventory"):
        read(base.ROOT/f"finetune/hand_lines/{name}.py", receipt[name+"_sha256"])
    pages, split, slots = _selection(
        read(train/"manifest.jsonl", receipt["training_sha256"], restricted=True),
        read(lines47/"index.jsonl", receipt["index_sha256"], restricted=True),
        base.integrity.held_out(), base.integrity.SHIFTED)
    check(digest(packed(split)+b"\n") == receipt["split_sha256"] and digest(packed(sorted(pages))) == ALLOW
          and {i for i, _ in pages.values()} == set(range(GROUPS))
          and slots == {(w, j) for w, n in BUCKETS.items() for j in range(n)}, "Changed training roster")
    return pages


def _sources(root, pages):
    """Pin every allowlisted source before decoding any. Never enumerate data folders."""
    check(digest(packed(sorted(pages))) == ALLOW, "Unapproved source set")
    base.local(root)
    sources, hashes = [], []
    for name in sorted(pages):
        folder = root/name.partition("_")[0]
        options = [folder/(name+s) for s in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG")]
        for path in options:
            base.local(path)
        matches = [p for p in options if p.is_file()]
        check(len(matches) == 1, "Missing or ambiguous source")
        image, annotation = matches[0], folder/"Lines"/(name+".txt")
        pins = [digest(read(p)) for p in (image, annotation)]
        hashes.append(pins)
        sources.append((name, image, annotation, pins))
    check(digest(packed(hashes)) == SOURCE, "Changed scan or annotation")
    return sources


def _scan(raw, counts):
    with Image.open(BytesIO(raw)) as frame:
        width, height = frame.size
        flag = frame.getexif().get(274, 1)
        check(frame.format == "JPEG" and frame.mode == "RGB" and getattr(frame, "n_frames", 1) == 1
              and flag in (0, 1), "Unsupported format or orientation")
    src = np.frombuffer(raw, np.uint8)
    bgr = cv2.imdecode(src, cv2.IMREAD_COLOR)
    check(bgr is not None and bgr.shape == (height, width, 3), "Changed source dimensions")
    if flag == 0:
        check(np.array_equal(bgr, cv2.imdecode(src, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)),
              "Undefined orientation affected pixels")
        counts["orientation_zero"] += 1
    return bgr


def _boxes(raw, width, height, counts):
    boxes = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        check(cls.is_integer() and cls >= 0 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1,
              "Invalid normalized rectangle")
        a, b, u, v = x-w/2, y-h/2, x+w/2, y+h/2
        counts["normalized_overrun"] += int(a < 0 or b < 0 or u > 1 or v > 1)
        boxes.append([int(a*width), int(b*height), int(u*width), int(v*height)])
    _valid(boxes, width, height)
    return boxes


def _valid(boxes, width, height):
    check(type(width) is type(height) is int and min(width, height) > 0 and type(boxes) is list and boxes,
          "Invalid dimensions or no targets")
    for rect in boxes:
        check(type(rect) is list and len(rect) == 4 and all(type(x) is int for x in rect)
              and 0 <= rect[0] < rect[2] <= width and 0 <= rect[1] < rect[3] <= height,
              "Invalid half-open rectangle")
    check(len(set(map(tuple, boxes))) == len(boxes), "Duplicate rectangle")


def _replay(name, train, bgr, boxes, members, counts):
    """Keep gaps in original ordinals. Only linked crops supply a byte check."""
    check(members and 1 <= min(members) <= max(members) <= len(boxes), "Missing source rectangle")
    for ordinal, (pin, bucket) in members.items():
        a, b, u, v = boxes[ordinal-1]
        archived = read(train/f"{name}_{ordinal}.jpg", pin, restricted=True)
        ok, buf = cv2.imencode(".jpg", bgr[b:v, a:u])
        natural = max(1, round((u-a)*48/(v-b)))
        check(ok and buf.tobytes() == archived and bucket == next((w for w in BUCKETS if natural+16 <= w), None),
              "JPEG bytes or width bucket differ")
    counts.update(jpeg_replayed=len(members), interior=max(members)-len(members),
                  trailing=len(boxes)-max(members), gaps=int(max(members) != len(members)),
                  fully_linked=int(len(boxes) == len(members)))


def _inventory(records):
    c = Counter()
    check(len(records) == SHAPE[0], "Wrong number of pages")
    for record in records:
        check(type(record) is dict and set(record) == {"width", "height", "folder_group", "boxes"}
              and type(record["folder_group"]) is int, "Invalid anonymous ledger")
        w, h, boxes = record["width"], record["height"], record["boxes"]
        _valid(boxes, w, h)
        centers = [b+v for _, b, _, v in boxes]
        c.update(pages=1, boxes=len(boxes), landscape=int(w > h), narrow=sum(u-a < v-b for a,b,u,v in boxes),
                 top_nonincreasing=sum(a[1] >= b[1] for a,b in zip(boxes, boxes[1:])),
                 center_reversed_pages=int(centers != sorted(centers)),
                 center_inversions=sum(i > j for i,j in combinations(centers, 2)),
                 touches=sum(a == 0 or b == 0 or u == w or v == h for a,b,u,v in boxes))
        for (a,b,u,v), (i,j,q,r) in combinations(boxes, 2):
            overlap = max(0, min(u,q)-max(a,i))*max(0, min(v,r)-max(b,j))
            c["intersect"] += int(overlap > 0)
            c["iou_half"] += int(3*overlap >= (u-a)*(v-b)+(q-i)*(r-j))
        for stride in (1, 2, 4, 8, 16):
            bins = {z*768//(2*h*stride) for z in centers}
            c[f"collisions_{stride}"] += len(centers)-len(bins)
    check({p["folder_group"] for p in records} == set(range(GROUPS)), "Missing or unknown folder")
    return c


def _check_counts(counts):
    check(counts == Counter(pages=619, boxes=11283, jpeg_replayed=11234, fully_linked=590,
                            interior=25, trailing=24, gaps=8, orientation_zero=1, normalized_overrun=151,
                            landscape=15, narrow=1, top_nonincreasing=14, center_reversed_pages=4,
                            center_inversions=19, touches=442, intersect=7607, iou_half=4,
                            collisions_1=0, collisions_2=2, collisions_4=2, collisions_8=2, collisions_16=10),
          "Training source or geometry controls changed")


def _build(data, train, lines47):
    check(dict(python=sys.version.split()[0], pillow=PIL.__version__, numpy=np.__version__,
               cv2=cv2.__version__) == STACK, "Use the pinned local image stack")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    pages = _approved(train, lines47)
    counts, items = Counter(), []
    for name, image, annotation, pins in _sources(data, pages):
        group, members = pages[name]
        bgr = _scan(read(image, pins[0]), counts)
        height, width = bgr.shape[:2]
        boxes = _boxes(read(annotation, pins[1]), width, height, counts)
        _replay(name, train, bgr, boxes, members, counts)
        cue = features(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        record = dict(width=width, height=height, folder_group=group, boxes=boxes)
        items.append((digest(cue.tobytes()), cue, record))
    items.sort(key=lambda x: x[0])
    records = [row for _, _, row in items]
    counts.update(_inventory(records))
    _check_counts(counts)
    buf = BytesIO()
    np.lib.format.write_array(buf, np.stack([cue for _, cue, _ in items]), version=(1, 0), allow_pickle=False)
    files = {"cues.npy": buf.getvalue(), "geometry.jsonl": b"".join(packed(r)+b"\n" for r in records)}
    receipt = dict(version=VERSION, runtime=STACK, source_sha256=SOURCE, allowlist_sha256=ALLOW,
                   summary47_sha256=base.SUMMARY47, base_sha256=BASE, integrity_sha256=base.INTEGRITY,
                   script_sha256=digest(read(Path(__file__).resolve())), attribution=base.LICENSE, changes=CHANGES,
                   counts=counts, files={k: digest(v) for k, v in files.items()})
    files["summary.json"] = packed(receipt)+b"\n"
    return files


def verify(root, pin):
    """Verify a trusted private stage alone. No original inputs needed."""
    read(Path(base.__file__), BASE)
    read(Path(base.integrity.__file__), base.INTEGRITY)
    base.private(root)
    check(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "Expected a trusted SHA-256")
    names = {"geometry.jsonl", "cues.npy"}
    check({p.name for p in root.iterdir()} == names | {"summary.json"}, "Unexpected private file")
    receipt = json.loads(read(root/"summary.json", pin, restricted=True))
    check(receipt["version"] == VERSION and receipt["source_sha256"] == SOURCE
          and receipt["allowlist_sha256"] == ALLOW and receipt["summary47_sha256"] == base.SUMMARY47
          and receipt["script_sha256"] == digest(read(Path(__file__).resolve()))
          and receipt["base_sha256"] == BASE and receipt["integrity_sha256"] == base.INTEGRITY
          and receipt["runtime"] == STACK and receipt["files"].keys() == names
          and receipt["attribution"] == base.LICENSE and receipt["changes"] == CHANGES, "Changed stage identity")
    data = {k: read(root/k, v, restricted=True) for k, v in receipt["files"].items()}
    records = list(map(json.loads, data["geometry.jsonl"].splitlines()))
    _check_counts(Counter(receipt["counts"]))
    check(all(receipt["counts"][k] == v for k,v in _inventory(records).items()), "Invalid geometry controls")
    stream = BytesIO(data["cues.npy"])
    array = np.load(stream, allow_pickle=False)
    check(stream.tell() == len(data["cues.npy"]) and array.shape == SHAPE and array.dtype == np.uint8
          and array.flags.c_contiguous, "Invalid feature array")
    keys = [digest(row.tobytes()) for row in array]
    check(keys == sorted(set(keys)), "Unsorted or duplicate features")
    return array, records


def stage(data, train, lines47, out, *, replay=None):
    """Publish a fresh private stage or require exact reproduction of an existing one."""
    base.private(out.parent)
    base.local(out)
    check(not any(out.absolute().is_relative_to(p.absolute()) for p in (data, train, lines47)),
          "Keep derivatives separate from sources")
    if replay is not None:
        verify(out, replay)
    else:
        check(not out.exists(), "Need a fresh destination")
    files = _build(data, train, lines47)
    if replay is not None:
        check(all(v == read(out/k, restricted=True) for k, v in files.items()), "Source replay mismatch")
        return replay
    pin = digest(files["summary.json"])
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)/"stage"
        root.mkdir(mode=0o700)
        for name, raw in files.items():
            with (root/name).open("xb") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(raw)
        verify(root, pin)
        check(not out.exists() and not out.is_symlink(), "Destination appeared during staging")
        root.rename(out)
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("data", "train", "lines47", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--verify", dest="replay", metavar="SHA256")
    try:
        print(stage(**vars(cli.parse_args())))
    except (OSError, KeyError, ValueError, cv2.error):
        raise SystemExit("Detector stage failed a source, inventory or replay check") from None
