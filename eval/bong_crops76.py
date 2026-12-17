"""Rebuild Bongabdo crop occurrences and separate anonymous inputs for two families of readers.

Only inputs/ (recurrent models) and stock/ (new PNGs for stock v1) are
blind. All other files, full pages and order links stay on the workstation.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import bong_inputs76 as data, hand_layout67 as layout

base = data.base
check, read, packed, digest = data.check, data.read, data.packed, data.digest
INPUT = "88f812b5fec5ad8dea52cc1b7cf58267d688c2bc7b7dde35e4b41514fb98b869"
BOXES = "f05e3c53a83f4a2e6f2cddc1def21fd7ba28c176bf23105428c8f4a8739d8045"
PROCEDURE = "8d1868dbd0d75590c043adaba833fc05e927ca8e8d4334a70ac35fd081df6091"
RESIZE = "b8404587f821a9f29804b88ce0f1b00d146df1f995d5ec600eb3b9b525f4e3c2"
MANIFEST = "e3e514db5b21bf97abca132289d33dd5903b1570696dc3701ca58e12f4288394"
ORDER = "3516ece345aa75bdfabd471800394ee4dc551a244c2e4d968970d2fd6dada1d3"
OBSERVER = "577f0f5e0f0d8e674d093ea190c605f2653766daf2760f62fa1ec23008fca730"
STOCK = "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7"
METHODS = ("v3", "v5", "learnt")


def recipe():
    data._runtime()
    read(Path(__file__).with_name("bong_boxes76.py"), PROCEDURE)
    read(Path(layout.__file__), RESIZE)
    read(base.ROOT/"scripts/bench_ocr.py", STOCK)
    return dict(inputs=INPUT, boxes=BOXES, manifest=MANIFEST, order=ORDER, observer=OBSERVER,
                stock=STOCK, layout=RESIZE, source=digest(read(Path(__file__))), stack=layout.RUNTIME)


def row(i, sha):
    name = f"crop-{i:05d}"
    return dict(id=name, img=name+".png", image_sha256=sha)


def original(lab):
    """Read the immutable 28 layout links. Verify every original PNG before use."""
    folder = lab/"bongabdo/pages"
    base.private(folder)
    base.private(folder/"crops")
    manifest = read(folder/"crops/manifest.jsonl", MANIFEST, restricted=True)
    rows = list(map(json.loads, manifest.splitlines()))
    order = json.loads(read(folder/"order.json", ORDER, restricted=True))
    check(len(rows) == 1752 and len(order) == data.COUNT and
          {p.name for p in (folder/"crops").iterdir()} == {"manifest.jsonl", *(r["img"] for r in rows)},
          "Changed historical inputs")
    check(len({r["image_sha256"] for r in rows}) == len(rows)
          and all(r == row(i, r["image_sha256"]) for i, r in enumerate(rows))
          and {key for page in order for method in METHODS[:2] for key in page[method]} == {r["id"] for r in rows},
          "Incomplete or duplicated inventory")
    return rows, order


def load_png(png):
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    check(bgr is not None and bgr.ndim == 3 and bgr.shape[2] == 3 and bgr.dtype == np.uint8,
          "Expected a color PNG")
    return bgr


def padded(pool, bgr):
    """Use exactly 67's rasterization. Boxes here are crop-local for every layout."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    route = dict(inverse=[[1,0,0], [0,1,0]], crops=[])
    layout.occurrence(pool, route, dict(box_r=[0,0,*gray.shape[::-1]]), gray)
    crop = route["crops"][0]
    return {k:crop[k] for k in ("bucket", "slot", "unsupported", "raster_sha256")}


def region(bgr, box):
    check(type(box) is list and len(box) == 4 and all(type(x) is int for x in box), "Invalid coordinates")
    x,y,u,v = box
    check(0 <= x < u <= bgr.shape[1] and 0 <= y < v <= bgr.shape[0], "Crop outside page")
    pixels = bgr[y:v,x:u]
    ok, encoded = cv2.imencode(".png", pixels)
    check(ok and np.array_equal(load_png(encoded), pixels), "Lossy color crop")
    return encoded.tobytes(), pixels


def add_crop(registry, pool, added, files, png, bgr):
    """Reuse any matching stock input. Always retain the caller's occurrence."""
    sha = digest(png)
    if sha not in registry:
        item = row(len(registry), sha)
        added.append(item)
        files["stock/"+item["img"]] = png
        registry[sha] = dict(id=item["id"], **padded(pool, bgr))
    return registry[sha]["id"]


def raster_files(records, pool):
    arrays = layout.archive(records, pool)
    buckets = [dict(width=w, n=len(pool[w]), sha256=digest(arrays[f"images_{w}.npy"]))
               for w in sorted(pool) if pool[w]]
    n = sum(r["n"] for r in buckets)
    check(set(pool) <= set(layout.BUCKETS) and 1 <= n <= 5000, "Unexpected raster inventory")
    arrays["hashes.json"] = packed(dict(version="hand-rows74-blind-v1", n=n, buckets=buckets))+b"\n"
    return {"inputs/"+k:v for k,v in arrays.items()}


def counts(records):
    totals = {}
    for method in METHODS:
        pages = [r["routes"][method]["crops"] for r in records]
        all_crops = [c for group in pages for c in group]
        totals[method] = dict(pages=len(pages), empty=sum(not p for p in pages), crops=len(all_crops),
                              distinct=len({c["id"] for c in all_crops}),
                              unsupported=sum(c["unsupported"] for c in all_crops))
    return totals


def build(lab):
    settings = recipe()
    cues, pages = data.verify(lab/"bong76-input", INPUT)
    results = json.loads(read(lab/"bong76-boxes.json", BOXES, restricted=True))
    check(results["inputs"] == INPUT and results["source"] == PROCEDURE, "Unrecognized predictions")
    old, order = original(lab)
    pool, registry = defaultdict(dict), {}
    for r in old:
        png = read(lab/"bongabdo/pages/crops"/r["img"], r["image_sha256"], restricted=True)
        registry[r["image_sha256"]] = dict(id=r["id"], **padded(pool, load_png(png)))
    files, added = {}, []
    for (i, bgr), info, page, boxes in zip(data.pages(data.SOURCE), pages, order,
                                          results["predictions"], strict=True):
        check(i == info["index"] and bgr.shape[:2] == (info["height"],info["width"])
              and np.array_equal(cues[i], data.fit.features(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))),
              "Page pixels or order differ from locked cues")
        page["learnt"] = [add_crop(registry, pool, added, files, *region(bgr, box)) for box in boxes]
    table = {v["id"]:v for v in registry.values()}
    records = [dict(index=i, routes={m:dict(crops=[table[k].copy() for k in page[m]]) for m in METHODS})
               for i,page in enumerate(order)]
    files.update(raster_files(records, pool))
    files["stock/manifest.jsonl"] = b"".join(packed(r)+b"\n" for r in added)
    files["links.json"] = packed(records)+b"\n"
    summary = dict(recipe=settings, links=digest(files["links.json"]), totals=counts(records),
                   stock=digest(files["stock/manifest.jsonl"]), inputs=digest(files["inputs/hashes.json"]),
                   old=len(old), new=len(added), unique=sum(map(len,pool.values())), attribution=data.LICENSE,
                   changes="Line crops, PNG re-encoding, grayscale, resizing, padding and deduplication.")
    files["crops.json"] = packed(summary)+b"\n"
    return files


def inventory(folder, expected):
    base.private(folder)
    check({p.name for p in folder.iterdir()} == {*expected}, "Unexpected blind file")
    for name, sha in expected.items():
        read(folder/name, sha, restricted=True)


def verify(folder, pin):
    base.private(folder)
    summary = json.loads(read(folder/"crops.json", pin, restricted=True))
    check(summary["recipe"] == recipe(), "Different input procedure")
    records = json.loads(read(folder/"links.json", summary["links"], restricted=True))
    check(len(records) == data.COUNT and counts(records) == summary["totals"]
          and all(r["index"] == i for i,r in enumerate(records)), "Incomplete occurrence inventory")
    manifest = read(folder/"stock/manifest.jsonl", summary["stock"], restricted=True)
    added = list(map(json.loads, manifest.splitlines()))
    check(len(added) == summary["new"] and all(r == row(i, r["image_sha256"])
          for i,r in enumerate(added, summary["old"])), "Invalid stock inventory")
    inventory(folder/"stock", {"manifest.jsonl":summary["stock"], **{r["img"]:r["image_sha256"] for r in added}})
    blind = json.loads(read(folder/"inputs/hashes.json", summary["inputs"], restricted=True))
    check(blind["n"] == summary["unique"] == sum(b["n"] for b in blind["buckets"])
          and all(b["width"] in layout.BUCKETS for b in blind["buckets"]), "Invalid raster inventory")
    inventory(folder/"inputs", {"hashes.json":summary["inputs"],
              **{f"images_{b['width']}.npy":b["sha256"] for b in blind["buckets"]}})
    return records, summary, added


def stage(lab, replay=None):
    base.private(lab)
    dest = lab/"bong76"
    base.local(dest)
    if replay is None:
        check(not os.path.lexists(dest), "Use a fresh output directory")
    else:
        verify(dest, replay)
    files = build(lab)
    if replay is not None:
        check(all(read(dest/name, restricted=True) == raw for name, raw in files.items()), "Changed replay")
        return replay
    result = digest(files["crops.json"])
    with TemporaryDirectory(dir=lab) as temp:
        folder = Path(temp)/"stage"
        folder.mkdir(mode=0o700)
        for name in ("stock", "inputs"):
            (folder/name).mkdir(mode=0o700)
        for name, raw in files.items():
            with (folder/name).open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(raw)
        verify(folder, result)
        check(not os.path.lexists(dest), "Destination appeared during staging")
        folder.rename(dest)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("--replay")
    print(stage(**vars(parser.parse_args())))
