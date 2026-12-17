"""Stage exactly the 33 internal training pages linked to #47. Local CPU only.

stage(data, verified_train, lines47, out) returns the receipt SHA-256.
stage(..., verify=pin) regenerates and compares every byte to an existing stage.
verify(out, pin) checks a sealed stage alone and returns refs in blind page order.
The index on a labeled line addresses line_pilot.reference(lab).lines directly.
Only inputs/ is blind. No transcription, folder name or source filename is exported.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random
import re
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "finetune"))
try:
    import bn_integrity as integrity
finally:
    sys.path.pop(0)

VERSION = "hand-page67-v1"
SUMMARY47 = "e4d31d740fd1c23366b01b39245df986ec5257c6aa677435046474af6a8b32df"
ALLOW = "3692b5b2301a76e5d8294d87a26775730ea8db5644e50e4d2ece6d19efdd8224"
SOURCE = "1fb2b9e2da09b69eba28a5c0f95190654d56a32ece8c71dcb7d9abae90610d92"
INTEGRITY = "72b6a06d561d862afceb80f07f4b39af326f1f504ed4e693f82651b0938533f5"
PILOT = "4edc96064b3868eda54b65cc5d14189bc49671412ea2b24a6eef39a64863b27a"
BUCKETS = {512: 242, 768: 394, 1024: 66}
LICENSE = "BN-HTRd v4, Md Ataur Rahman et al., doi:10.17632/743k6dm543.4, CC BY 4.0"
CHANGES = "Internal training subset, decoded grayscale PNGs and projected integer line rectangles"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def packed(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def local(path):
    check(path.resolve() == path.absolute() and not path.is_symlink(), "Expected a direct local path")


def owner(path):
    check(path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077, "Expected owner-only access")


def private(path):
    local(path)
    check(path.is_dir() and not any((p/".git").exists() for p in (path, *path.absolute().parents)),
          "Use a private directory outside Git")
    owner(path)


def read(path, expected=None, *, restricted=False):
    local(path)
    check(path.is_file(), "Expected a regular file")
    if restricted:
        owner(path)
        check(path.stat().st_nlink == 1, "Unexpected private file link")
    raw = path.read_bytes()
    check(expected is None or digest(raw) == expected, "Changed file or pin")
    return raw


def selection(raw, index, reserved, shifted, groups=8):
    """Use only training metadata, discarding the reference suffix before parsing."""
    rows = []
    for line in raw.splitlines():
        header, sep, _ = line.partition(b', "ref": ')
        check(sep and b'"ref"' not in header, "Changed training record")
        row = json.loads(header + b"}")
        check(row.keys() == {"id", "img", "writer", "image_sha256"}
              and re.fullmatch(r"bn_[0-9]+_[0-9]+_[1-9][0-9]*", row["id"])
              and row["img"] == row["id"][3:]+".jpg"
              and row["writer"] == row["id"].rsplit("_", 2)[0], "Invalid training identity")
        rows.append(row)
    check(all(len({r[k] for r in rows}) == len(rows) for k in ("id", "img", "image_sha256")),
          "Repeated training identity")
    writers = {r["writer"] for r in rows}
    ordered = sorted(writers, key=lambda w: (digest(("bn-hand-lines-v1/"+w).encode()), w))
    check(0 < groups < len(writers), "Invalid internal split")
    ranks = {w: i for i, w in enumerate(ordered[:groups])}
    split = dict(blind=[], fit=[], strict=[])
    slots = {}
    for i, (row, item) in enumerate(zip(rows, index.splitlines(), strict=True)):
        slot = json.loads(item)
        split_name = "blind" if row["writer"] in ranks else "fit"
        check(slot["index"] == i and slot["split"] == split_name and type(slot["strict"]) is bool
              and (split_name == "blind" or not slot["strict"]), "Incorrect internal split")
        split[split_name].append(i)
        if split_name == "fit":
            continue
        if slot["strict"]:
            split["strict"].append(i)
        page = row["id"][3:].rsplit("_", 1)[0]
        key = slot["bucket"], slot["slot"]
        check(page not in reserved and page not in shifted and page not in shifted.values()
              and key not in slots, "Excluded source or duplicated slot")
        slots[key] = page, row, slot["strict"]
    pages = defaultdict(dict)
    for i, ((bucket, slot), (page, row, strict)) in enumerate(sorted(slots.items())):
        ordinal = integrity.line_id(page, row["img"])
        check(ordinal not in pages[page], "Repeated line ordinal")
        pages[page][ordinal] = dict(row, bucket=bucket, slot=slot, group=ranks[row["writer"]],
                                    strict=strict, index=i)
    return pages, split, sorted(slots)


def approved(train, lines47):
    private(train)
    private(lines47)
    summary = json.loads(read(lines47/"summary.json", SUMMARY47, restricted=True))
    read(Path(integrity.__file__), INTEGRITY)
    read(ROOT/"eval/line_pilot.py", PILOT)
    for name in ("stage", "inventory"):
        read(ROOT/f"finetune/hand_lines/{name}.py", summary[name+"_sha256"])
    pages, split, slots = selection(
        read(train/"manifest.jsonl", summary["training_sha256"], restricted=True),
        read(lines47/"index.jsonl", summary["index_sha256"], restricted=True),
        integrity.held_out(), integrity.SHIFTED)
    check(digest(packed(split)+b"\n") == summary["split_sha256"]
          and digest(packed(sorted(pages))) == ALLOW
          and slots == [(b, j) for b, n in BUCKETS.items() for j in range(n)], "Changed training allowlist")
    blind = lines47/"blind"
    private(blind)
    hashes = json.loads(read(blind/"hashes.json", summary["blind_sha256"], restricted=True))["sha256"]
    arrays = {}
    for bucket, n in BUCKETS.items():
        name = f"images_{bucket}.npy"
        data = np.load(BytesIO(read(blind/name, hashes[name], restricted=True)), allow_pickle=False)
        check(data.shape == (n, 48, bucket) and data.dtype == np.uint8 and data.flags.c_contiguous,
              "Changed diagnostic array layout")
        arrays[bucket] = data
    return pages, arrays


def sources(root, pages):
    """Only probe exact allowed filenames, including when a folder contains reserved pages."""
    check(digest(packed(sorted(pages))) == ALLOW, "Unapproved training page set")
    local(root)
    sources, pins = [], []
    for name in sorted(pages):
        folder = root/name.partition("_")[0]
        choices = [folder/(name+s) for s in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG")]
        for choice in choices:
            local(choice)
        paths = [p for p in choices if p.is_file()]
        check(len(paths) == 1, "Missing or ambiguous scan")
        image = read(paths[0])
        labels = read(folder/"Lines"/(name+".txt"))
        pins.append([digest(image), digest(labels)])
        sources.append((image, labels, pages[name]))
    check(digest(packed(pins)) == SOURCE, "Changed training scan or annotation")
    return sources


def annotations(raw, width, height):
    """Original nonempty row order and exporter's half-open edge truncation."""
    boxes = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        check(cls.is_integer() and cls >= 0 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1,
              "Invalid normalized rectangle")
        a, b = int((x-w/2)*width), int((y-h/2)*height)
        u, v = int((x+w/2)*width), int((y+h/2)*height)
        check(0 <= a < u <= width and 0 <= b < v <= height, "Invalid pixel rectangle")
        boxes.append([a, b, u, v])
    check(boxes and all(a[1]+a[3] < b[1]+b[3] for a, b in zip(boxes, boxes[1:])),
          "Unexpected line center order")
    return boxes


def raster(gray):
    natural = max(1, round(48*gray.width/gray.height))
    width = next((b for b in BUCKETS if natural + 16 <= b), None)
    check(width is not None, "Archived line outside diagnostic buckets")
    result = np.full((48, width), 255, np.uint8)
    result[:, 8:8+natural] = np.asarray(gray.resize((natural, 48), Image.Resampling.LANCZOS))
    return result


def jpeg(raw):
    with Image.open(BytesIO(raw)) as image:
        check(image.format == "JPEG" and image.mode == "RGB" and image.getexif().get(274, 1) == 1
              and getattr(image, "n_frames", 1) == 1, "Invalid format or orientation")
        return image.copy()


def confirm(bgr, gray, archived, expected, counts):
    ok, encoded = cv2.imencode(".jpg", bgr)
    check(ok and encoded.tobytes() == archived, "Source did not reproduce JPEG")
    old = jpeg(archived).convert("L")
    check(old.size == gray.shape[::-1] and np.array_equal(raster(old), expected),
          "JPEG did not reproduce the original array slot")
    counts.update(jpeg_replayed=1, slots_replayed=1,
                  direct_gray_changed=int(not np.array_equal(np.asarray(old), gray)),
                  direct_padded_changed=int(not np.array_equal(raster(Image.fromarray(gray)), expected)),
                  source_dark_edge=int(min(gray[0].min(), gray[-1].min(), gray[:, 0].min(), gray[:, -1].min()) < 128))


def render(raw, labels, selected, train, arrays, counts):
    width, height = jpeg(raw).size
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    check(bgr is not None and bgr.shape == (height, width, 3), "Changed page dimensions")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    boxes = annotations(labels, width, height)
    check(selected and set(selected) == set(range(1, len(selected)+1)) and len(selected) <= len(boxes)
          and len({r["group"] for r in selected.values()}) == 1, "Unexpected ordinal gap or folder")
    lines = []
    for ordinal, box in enumerate(boxes, 1):
        x, y, u, v = box
        line = dict(ordinal=ordinal, box=box, quad=[[x, y], [u, y], [u, v], [x, v]])
        if ordinal in selected:
            r = selected[ordinal]
            archived = read(train/r["img"], r["image_sha256"], restricted=True)
            confirm(bgr[y:v, x:u], gray[y:v, x:u], archived, arrays[r["bucket"]][r["slot"]], counts)
            line.update(index=r["index"], strict=r["strict"])
            counts["touches_page"] += int(x == 0 or y == 0 or u == width or v == height)
        lines.append(line)
    counts["top_nonincreasing"] += sum(a[1] >= b[1] for a, b in zip(boxes, boxes[1:]))
    for (x, y, u, v), (a, b, c, d) in combinations(boxes, 2):
        area = max(0, min(c, u)-max(a, x)) * max(0, min(d, v)-max(b, y))
        counts["overlaps"] += int(area > 0)
        counts["iou_at_least_half"] += int(3*area >= (u-x)*(v-y)+(c-a)*(d-b))
    ok, encoded = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    check(ok, "Failed to encode page")
    data = encoded.tobytes()
    with Image.open(BytesIO(data)) as image:
        check(image.mode == "L" and not image.info and np.array_equal(gray, np.asarray(image)),
              "Changed grayscale page or extra metadata")
    key = digest(data)
    item = dict(id=key, img=key+".png", image_sha256=key, width=width, height=height)
    ref = dict(id=key, width=width, height=height, group=selected[1]["group"],
               complete=len(selected)==len(boxes), lines=lines)
    return item, ref, data


def build(data, verified_train, lines47):
    runtime = dict(python=sys.version.split()[0], pillow=PIL.__version__, numpy=np.__version__, cv2=cv2.__version__)
    check(runtime == dict(python="3.12.3", pillow="10.2.0", numpy="2.5.5", cv2="5.1.0"),
          "Use the pinned local image stack")
    cv2.setNumThreads(1)
    pages, arrays = approved(verified_train, lines47)
    work = sources(data, pages)
    Random(VERSION+"/shuffle").shuffle(work)
    counts = Counter()
    items, refs, files = [], [], {}
    for scan, labels, rows in work:
        item, ref, png = render(scan, labels, rows, verified_train, arrays, counts)
        items.append(item)
        refs.append(ref)
        files["inputs/"+item["img"]] = png
    all_lines = [line for page in refs for line in page["lines"]]
    complete = [line for page in refs if page["complete"] for line in page["lines"]]
    counts.update(pages=len(refs), groups=len({p["group"] for p in refs}), boxes=len(all_lines),
                  missing_labels=sum("index" not in line for line in all_lines),
                  strict=sum(line.get("strict", False) for line in all_lines),
                  complete_pages=sum(p["complete"] for p in refs), complete_lines=len(complete),
                  complete_strict=sum(line["strict"] for line in complete))
    check(len(files) == 33 and sorted(x["index"] for x in all_lines if "index" in x) == list(range(702))
          and counts == Counter(pages=33, groups=8, boxes=706, missing_labels=4, strict=564,
                                complete_pages=31, complete_lines=667, complete_strict=531,
                                jpeg_replayed=702, slots_replayed=702, direct_gray_changed=702,
                                direct_padded_changed=702, touches_page=35, source_dark_edge=603,
                                top_nonincreasing=1, overlaps=492, iou_at_least_half=0),
          "Changed geometry or digital controls")
    files["inputs/manifest.jsonl"] = b"".join(packed(item)+b"\n" for item in items)
    files["refs.json"] = packed(refs)+b"\n"
    summary = dict(version=VERSION, runtime=runtime, script_sha256=digest(read(Path(__file__).resolve())),
                   summary47_sha256=SUMMARY47, allowlist_sha256=ALLOW, source_sha256=SOURCE,
                   integrity_sha256=INTEGRITY, pilot_sha256=PILOT, counts=counts, attribution=LICENSE,
                   changes=CHANGES, inputs_sha256=digest(files["inputs/manifest.jsonl"]),
                   refs_sha256=digest(files["refs.json"]))
    files["summary.json"] = packed(summary)+b"\n"
    return files


def _verify(out, pin):
    check(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin), "Expected a trusted SHA-256")
    private(out)
    private(out/"inputs")
    check({p.name for p in out.iterdir()} == {"summary.json", "refs.json", "inputs"},
          "Unexpected private inventory")
    summary = json.loads(read(out/"summary.json", pin, restricted=True))
    check(summary["version"] == VERSION and summary["source_sha256"] == SOURCE
          and summary["script_sha256"] == digest(read(Path(__file__).resolve())), "Changed protocol")
    refs = json.loads(read(out/"refs.json", summary["refs_sha256"], restricted=True))
    raw = read(out/"inputs/manifest.jsonl", summary["inputs_sha256"], restricted=True)
    items = list(map(json.loads, raw.splitlines()))
    check(len(items) == len(refs) == 33 and len({item["id"] for item in items}) == 33,
          "Incomplete page set")
    expected = {"manifest.jsonl"}
    for item, ref in zip(items, refs, strict=True):
        key = item["id"]
        check(set(item) == {"id", "img", "image_sha256", "width", "height"}
              and re.fullmatch("[0-9a-f]{64}", key) and key == item["image_sha256"]
              and item["img"] == key+".png" and all(item[t] == ref[t] for t in ("id", "width", "height")),
              "Invalid blind page binding")
        read(out/"inputs"/item["img"], key, restricted=True)
        expected.add(item["img"])
    check({p.name for p in (out/"inputs").iterdir()} == expected, "Unexpected blind file")
    return refs


def stage(data, verified_train, lines47, out, verify=False):
    """Fresh stage, or full source replay using verify=<trusted receipt SHA-256>."""
    private(out.parent)
    local(out)
    check(not any(out.absolute().is_relative_to(root.absolute()) for root in (data, verified_train, lines47)),
          "Keep derivatives separate from sources")
    if verify is not False:
        _verify(out, verify)
        files = build(data, verified_train, lines47)
        check(all(read(out/k, restricted=True) == v for k, v in files.items()), "Replay mismatch")
        return verify
    check(not out.exists(), "Expected fresh output")
    files = build(data, verified_train, lines47)
    pin = digest(files["summary.json"])
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)/"stage"
        root.mkdir(mode=0o700)
        (root/"inputs").mkdir(mode=0o700)
        for name, raw in files.items():
            with (root/name).open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(raw)
        _verify(root, pin)
        check(not out.exists() and not out.is_symlink(), "Output appeared during processing")
        root.rename(out)
    return pin


def verify(out, pin):
    """Check the exact private inventory against a trusted receipt, without reopening the sources."""
    return _verify(out, pin)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("data", "verified_train", "lines47", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--verify", metavar="SHA256", default=False)
    args = cli.parse_args()
    try:
        print(stage(**vars(args)))
    except (ValueError, OSError, KeyError, cv2.error):
        raise SystemExit("Page stage failed a source, inventory, environment or replay check") from None
