"""Blind full-page CPU crops for the sealed internal handwriting comparison.

stage(source, out) returns the summary digest. Pass verify=pin for full replay.
verify(folder, pin) returns the private records without reopening source scans.
Only inputs/ is blind. An occurrence is (page id, route, one-based ordinal).
"""
import argparse
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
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
    from . import hand_page67 as pages
else:
    import hand_page67 as pages

check, digest, packed = pages.check, pages.digest, pages.packed
VERSION = "hand-layout67-v1"
SOURCE = "13be44c31a98c1f05114663ad0de60ac49f73d2182f76a8327e269364d9276e9"
DETECTORS = {
    "segment.py": "5ee06b3d70979e39920384434f793078056d0799b6d761c4f5180dabe2e6e74b",
    "segment_v5.py": "134ae89f1bccf351380cb61c684791a693a41b973098401572d7a93997262a3f",
}
SERVICE = Path(__file__).resolve().parents[1]/"scan-service/app"
METHODS = ("direct", "v3", "v5")
BUCKETS = (512, 768, 1024, 1280, 1536)
RUNTIME = dict(python="3.12.3", cv2="5.1.0", pillow="10.2.0", numpy="2.5.5")


def sources():
    for filename, pin in DETECTORS.items():
        pages.read(SERVICE/filename, pin)
    page = pages.read(Path(pages.__file__), "455247a4fc186afdc97e0cccfa5e87a547f0de85bc211db1a97d5d74358d895f")
    return dict(DETECTORS, **{"hand_page67.py":digest(page),
                             "hand_layout67.py":digest(pages.read(Path(__file__)))})


def detectors():
    """Import only the two checked OpenCV modules, with no service startup."""
    sources()
    modules = []
    for name in DETECTORS:
        spec = spec_from_file_location(Path(name).stem, SERVICE/name)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    v3, v5 = modules
    return {"v3":(v3.segment_lines, v3.crops, v3._rot_matrix),
            "v5":(v5.segment_lines_v5, v5.crops_v5, v5._rot_matrix)}


def project(inverse, box):
    (a, b, c), (d, e, f) = inverse
    x, y, u, v = box
    return [[a*i + b*j + c, d*i + e*j + f] for i,j in ((x,y), (u,y), (u,v), (x,v))]


def geometry(width, height):
    check(width > 0 and height > 0, "Empty crop")
    natural = max(1, round(48*width/height))
    return natural, next((b for b in BUCKETS if natural+16 <= b), None)


def occurrence(pool, route, line, gray):
    """Logical observations survive duplicates, unsupported widths and page padding."""
    check(gray.ndim == 2 and gray.dtype == np.uint8, "Expected grayscale")
    h, w = gray.shape
    natural, bucket = geometry(w, h)
    key = None
    if bucket is not None:
        scaled = Image.fromarray(gray).resize((natural, 48), Image.Resampling.LANCZOS)
        raster = np.full((48, bucket), 255, np.uint8)
        raster[:, 8:8+natural] = np.asarray(scaled)
        raw = raster.tobytes()
        key = digest(raw)
        check(pool[bucket].setdefault(key, raw) == raw, "Conflicting padded rasters")
    x, y = line["box_r"][:2]
    bounds = [x, y, x+w, y+h]
    route["crops"].append(dict(line, ordinal=len(route["crops"])+1, actual_box_r=bounds,
                               quad=project(route["inverse"], bounds), natural=natural,
                               unsupported=bucket is None, bucket=bucket, slot=None,
                               pixel_sha256=digest(gray.tobytes()), raster_sha256=key))


def direct(pool, gray, annotations):
    route = dict(angle=0, inverse=[[1,0,0], [0,1,0]], canvas=list(gray.shape[::-1]),
                 dbg={}, masked=False, mask=None, crops=[])
    for i, item in enumerate(annotations, 1):
        x, y, u, v = item["box"]
        check(item["ordinal"] == i and 0 <= x < u <= gray.shape[1] and 0 <= y < v <= gray.shape[0]
              and project(route["inverse"], item["box"]) == item["quad"], "Changed direct bounds")
        occurrence(pool, route, dict(box_r=item["box"], poly=item["quad"]), gray[y:v, x:u])
    return route


def automatic(pool, bgr, detect, crop, rotation):
    """Check each unmodified crop against a full-resolution canvas and its rule mask."""
    result = detect(bgr)
    matrix, w, h = rotation(bgr.shape[1], bgr.shape[0], result["angle"])
    inv = cv2.invertAffineTransform(matrix)
    inv[:, 2] += 0.5 - inv[:, :2].sum(axis=1)*0.5
    canvas = cv2.warpAffine(bgr, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    mask = result.get("rules_mask")
    flags = {k:v for k,v in result.items() if k not in ("lines", "rules_mask")}
    flags.setdefault("dbg", {})
    route = dict(flags, inverse=inv.tolist(), canvas=[w,h], masked=mask is not None, mask=None, crops=[])
    if mask is not None:
        check(mask.ndim == 2 and mask.dtype == np.uint8, "Unexpected mask")
        route["mask"] = dict(shape=list(mask.shape), sha256=digest(mask.tobytes()))
        canvas[cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0] = 255
    for line, region in zip(result["lines"], crop(bgr, result), strict=True):
        x, y, u, v = line["box_r"]
        check(0 <= x < u and 0 <= y < v and np.array_equal(region, canvas[y:v, x:u])
              and np.array_equal(region[:,:,0], region[:,:,1]) and np.array_equal(region[:,:,0], region[:,:,2]),
              "Unexpected deskewed crop or masking")
        occurrence(pool, route, line, region[:,:,0])
    return route


def archive(records, pool):
    """Sort the union within each bucket. No links or page information in inputs/."""
    files, positions = {}, {}
    for width in sorted(pool):
        keys = sorted(pool[width])
        if not keys:
            continue
        data = b"".join(pool[width][k] for k in keys)
        image = np.frombuffer(data, np.uint8).reshape(len(keys), 48, width)
        buffer = BytesIO()
        np.lib.format.write_array(buffer, image, version=(1, 0), allow_pickle=False)
        files[f"images_{width}.npy"] = buffer.getvalue()
        positions[width] = {k:i for i,k in enumerate(keys)}
    for row in records:
        for route in row["routes"].values():
            for c in route["crops"]:
                if not c["unsupported"]:
                    c["slot"] = positions[c["bucket"]][c["raster_sha256"]]
    return files


def counts(records):
    output = {m:Counter() for m in METHODS}
    for row in records:
        w, h = row["routes"]["direct"]["canvas"]
        for method, route in row["routes"].items():
            group = output[method]
            group.update(pages=1, empty_pages=int(not route["crops"]), rotated_pages=int(route["angle"] != 0),
                         table_pages=int(route["dbg"].get("table", False)), masked_pages=int(route["masked"]))
            for crop in route["crops"]:
                outside = any(not (0 <= x <= w and 0 <= y <= h) for x,y in crop["quad"])
                group.update(crops=1, unsupported=int(crop["unsupported"]), cells=int("cell" in crop),
                             beyond_page=int(outside), truncated_boxes=int(crop["box_r"] != crop["actual_box_r"]))
                group["max_natural"] = max(group["max_natural"], crop["natural"])
    return output


def build(source):
    check(RUNTIME == dict(python=sys.version.split()[0], cv2=cv2.__version__, pillow=PIL.__version__,
                          numpy=np.__version__), "Use the pinned image environment")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    pipeline = detectors()
    refs = pages.verify(source, SOURCE)
    pool, records = defaultdict(dict), []
    for page in refs:
        raw = pages.read(source/"inputs"/(page["id"]+".png"), page["id"], restricted=True)
        with Image.open(BytesIO(raw)) as image:
            check(image.mode == "L" and image.size == (page["width"], page["height"])
                  and not image.info and image.format == "PNG", "Unexpected page raster")
            gray = np.asarray(image)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        bgr.flags.writeable = False
        routes = {m:automatic(pool, bgr, *ops) for m,ops in pipeline.items()}
        routes["direct"] = direct(pool, gray, page["lines"])
        records.append(dict(id=page["id"], routes=routes))
    arrays = archive(records, pool)
    inputs = {name:digest(raw) for name,raw in arrays.items()}
    files = {"inputs/"+name:raw for name,raw in arrays.items()}
    files["inputs/hashes.json"] = packed(inputs)+b"\n"
    files["routes.jsonl"] = b"".join(packed(r)+b"\n" for r in records)
    summary = dict(version=VERSION, source=SOURCE, scripts=sources(), runtime=RUNTIME,
                   attribution=pages.LICENSE, changes=pages.CHANGES+", deskewed, cropped, resized and padded",
                   inputs=inputs, inputs_sha256=digest(files["inputs/hashes.json"]),
                   routes_sha256=digest(files["routes.jsonl"]), counts=counts(records),
                   unique={str(w):len(pool[w]) for w in sorted(pool)})
    files["summary.json"] = packed(summary)+b"\n"
    return files


def links(records):
    """Verify occurrence geometry, width assignment and many-to-one slot references."""
    check(len(records) == len({r["id"] for r in records}) == 33, "Incomplete anonymous pages")
    slots = defaultdict(dict)
    for row in records:
        check(set(row) == {"id", "routes"} and re.fullmatch("[0-9a-f]{64}", row["id"])
              and set(row["routes"]) == set(METHODS), "Changed page or routes")
        for route in row["routes"].values():
            w, h = route["canvas"]
            for i, crop in enumerate(route["crops"], 1):
                x, y, u, v = crop["box_r"]
                bounds = [x, y, min(u, w), min(v, h)]
                natural, width = geometry(bounds[2]-x, bounds[3]-y)
                check(x >= 0 and y >= 0 and crop["ordinal"] == i and bounds == crop["actual_box_r"]
                      and project(route["inverse"], bounds) == crop["quad"] and crop["natural"] == natural
                      and crop["bucket"] == width and crop["unsupported"] is (width is None),
                      "Incorrect crop placement or width")
                slot, key = crop["slot"], crop["raster_sha256"]
                if width is None:
                    check(slot is key is None, "Oversized crop linked to output")
                else:
                    check(type(slot) is int and slot >= 0 and slots[width].setdefault(slot, key) == key,
                          "Conflicting slot references")
    return slots


def verify(folder, pin):
    """Check the sealed receipt and every array, returning local private records in page order."""
    check(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin), "Expected a trusted SHA-256")
    folder = Path(folder)
    blind = folder/"inputs"
    pages.private(folder)
    pages.private(blind)
    check({p.name for p in folder.iterdir()} == {"summary.json", "routes.jsonl", "inputs"},
          "Unexpected private inventory")
    summary = json.loads(pages.read(folder/"summary.json", pin, restricted=True))
    check(summary["version"] == VERSION and summary["source"] == SOURCE
          and summary["runtime"] == RUNTIME and summary["scripts"] == sources(), "Changed protocol")
    raw = pages.read(folder/"routes.jsonl", summary["routes_sha256"], restricted=True)
    records = list(map(json.loads, raw.splitlines()))
    slots = links(records)
    check(counts(records) == summary["counts"] and summary["counts"]["direct"]["crops"] == 706
          and summary["unique"] == {str(k):len(v) for k,v in slots.items()}, "Incorrect aggregate counts")
    hashes = summary["inputs"]
    check(pages.read(blind/"hashes.json", summary["inputs_sha256"], restricted=True) == packed(hashes)+b"\n"
          and hashes.keys() == {f"images_{w}.npy" for w in slots}
          and {p.name for p in blind.iterdir()} == {"hashes.json", *hashes}, "Unexpected blind inventory")
    for width, expected in slots.items():
        name = f"images_{width}.npy"
        buf = BytesIO(pages.read(blind/name, hashes[name], restricted=True))
        check(np.lib.format.read_magic(buf) == (1, 0), "Changed NPY version")
        buf.seek(0)
        array = np.load(buf, allow_pickle=False)
        check(array.dtype == np.uint8 and array.shape == (len(expected), 48, width)
              and array.flags.c_contiguous and not buf.read(1), "Bad image array")
        keys = [digest(image.tobytes()) for image in array]
        check(keys == sorted(set(keys)) and dict(enumerate(keys)) == expected, "Bad slot order or linkage")
    return records


def _stage(source, out, pin):
    pages.private(out.parent)
    pages.local(out)
    check(not out.absolute().is_relative_to(source.absolute()), "Keep derivatives separate")
    if pin is not False:
        verify(out, pin)
        files = build(source)
        check(all(pages.read(out/name, restricted=True) == raw for name, raw in files.items()), "Replay mismatch")
        return pin
    check(not out.exists(), "Expected fresh output")
    files = build(source)
    pin = digest(files["summary.json"])
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)/"stage"
        root.mkdir(mode=0o700)
        (root/"inputs").mkdir(mode=0o700)
        for name, raw in files.items():
            with (root/name).open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(raw)
        verify(root, pin)
        check(not out.exists() and not out.is_symlink(), "Output appeared during processing")
        root.rename(out)
    return pin


def stage(source, out, verify=False):
    """Build in a fresh private directory, or replay against verify=<trusted receipt digest>."""
    return _stage(Path(source), Path(out), verify)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify", default=False, metavar="SHA256")
    try:
        print(stage(**vars(cli.parse_args())))
    except (ValueError, OSError, TypeError, KeyError, cv2.error):
        raise SystemExit("Layout stage failed a source, inventory, environment or replay check") from None
