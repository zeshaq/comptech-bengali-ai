"""Blind common-content intervention on the original study 98 slot schedule.

Run python -B -m eval.hand_common102 LAB [--replay CROPS_SHA] in the
study 98 image environment. Only common102/inputs/ is for observation.
verify() authenticates both inventories and the original links without
reopening the source pages. Replay checks the source and every output byte.
"""
import argparse
from io import BytesIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import hand_crops98 as prior

old, base = prior.old, prior.base
check, digest, read, packed = prior.check, prior.digest, prior.read, prior.packed
document, save, npy = prior.document, prior.save, prior.bridge.data._npy
PLAN = "8fee86ed13b233d15194e5940c43c5ba64e0ae0212468b1e57b692f135703ea5"
BUILDER = "9c2a480dac7d211d65190e2ab70ff2b1c590c59172a2880918ff8eb35f72b9ee"
ARCHIVE = "1a2d3e58c473adb8460b6fa5a91b5e7aa902d91769e46132ea7cb12d635e8f51"
LINKS = "5151d29208e35bb3b9d42fbe15ca5d859d40a3f926f58f2ef83af3d32b527262"
INPUTS = "0ff8918d55bf3ba36a66d34de5c6f7498217126ed7a732da12b2bba83268e0e4"
VERSION = "hand-common102-blind-v1"
SIZES = {512: 407, 768: 836, 1024: 162, 1280: 4}
ARMS = ("base", "guard")


def recipe():
    read(base.ROOT/"finetune/hand_lines/COMMON102.md", PLAN)
    read(Path(prior.__file__), BUILDER)
    return dict(version="hand-common102-v1", program=digest(read(Path(__file__))), plan=PLAN,
                runtime=prior.layout.RUNTIME, archive=ARCHIVE, links=LINKS, original_inputs=INPUTS,
                source=old.MANIFEST, attribution=base.LICENSE,
                changes="White outside shared source rectangles before resizing and padding.")


def inventory(folder, pin, version):
    """Preserve every array index, including repeated or out-of-hash-order rows."""
    base.private(folder)
    doc = document(folder/"hashes.json", pin)
    check(packed(doc) == packed(dict(version=version, n=sum(SIZES.values()), buckets=doc["buckets"]))
          and type(doc["buckets"]) is list and len(doc["buckets"]) == len(SIZES), "Invalid blind inventory")
    result, files = {}, {"hashes.json"}
    for (w, n), item in zip(SIZES.items(), doc["buckets"], strict=True):
        key = item["sha256"]
        check(prior.sha(key) and packed(item) == packed(dict(width=w, n=n, sha256=key)), "Wrong slot schedule")
        name = f"images_{w}.npy"
        files.add(name)
        raw = read(folder/name, key, restricted=True)
        images = np.load(BytesIO(raw), allow_pickle=False)
        check(images.shape == (n, 48, w) and images.dtype == np.uint8 and images.flags.c_contiguous
              and npy(images) == raw and (images[:, :, :8] == 255).all() and (images[:, :, -8:] == 255).all(),
              "Wrong blind raster format or padding")
        result[w] = images
    check({p.name for p in folder.iterdir()} == files, "Unexpected blind files")
    return result


def archive(lab):
    records, info = prior.verify(lab, ARCHIVE)
    check(info["links"] == LINKS and info["inputs"] == INPUTS and info["unique"] == sum(SIZES.values())
          and info["source"] == old.MANIFEST and len(records) == prior.PAGES, "Unexpected study 98 bundle")
    return records, inventory(lab/"guard98/inputs", INPUTS, old.VERSION)


def pairs(page):
    arms = [page["routes"][name]["crops"] for name in ARMS]
    for i, (a, b) in enumerate(zip(*arms, strict=True), 1):
        check(a["ordinal"] == b["ordinal"] == i and not a["unsupported"] and not b["unsupported"],
              "Changed proposal order or support")
        x, y, u, v = a["box_r"]
        l, t, r, d = b["box_r"]
        common = max(x, l), max(y, t), min(u, r), min(v, d)
        check(common[0] < common[2] and common[1] < common[3], "Empty intersection")
        yield (a, b), common


def pages(lab, records):
    for (uid, gray), page in zip(old.source(lab), records, strict=True):
        check(page["id"] == uid and gray.dtype == np.uint8
              and list(gray.shape[::-1]) == page["routes"]["base"]["canvas"], "Changed source page")
        yield gray, page


def render(pixels, crop):
    natural, w = prior.layout.geometry(*pixels.shape[::-1])
    check(natural == crop["natural"] and w == crop["bucket"] and w in SIZES, "Changed sampling geometry")
    raster = np.full((48, w), 255, np.uint8)
    raster[:, 8:8+natural] = np.asarray(Image.fromarray(pixels).resize((natural, 48), Image.Resampling.LANCZOS))
    return raster


def restore(lab, records, original):
    """Complete both full-raster comparisons before making any intervened observations."""
    for gray, page in pages(lab, records):
        for pair, _ in pairs(page):
            for c in pair:
                x, y, u, v = c["box_r"]
                raw = gray[y:v, x:u]
                check(digest(raw.tobytes()) == c["pixel_sha256"], "Different original pixels")
                row = render(raw, c)
                check(digest(row.tobytes()) == c["raster_sha256"]
                      and np.array_equal(row, original[c["bucket"]][c["slot"]]), "Different original raster")


def intervene(lab, records, original):
    rows = {w: image.copy() for w, image in original.items()}
    seen = set()
    evidence = {arm: dict(changed_pixels=0, source_changed=0) for arm in ARMS}
    for gray, page in pages(lab, records):
        for pair, (l, t, r, b) in pairs(page):
            common = gray[t:b, l:r]
            for arm, c in zip(ARMS, pair, strict=True):
                x, y, u, v = c["box_r"]
                pixels = np.full((v-y, u-x), 255, np.uint8)
                pixels[t-y:b-y, l-x:r-x] = common
                changed = int(np.count_nonzero(pixels != gray[y:v, x:u]))
                evidence[arm]["changed_pixels"] += changed
                evidence[arm]["source_changed"] += int(changed > 0)
                new = render(pixels, c)
                key = w, j = c["bucket"], c["slot"]
                check(changed or np.array_equal(original[w][j], new), "Unchanged source drift")
                if key in seen:
                    check(np.array_equal(rows[w][j], new), "Conflicting interventions for one slot")
                else:
                    rows[w][j] = new
                    seen.add(key)
    return rows, evidence


def counts(records, original, rows, evidence):
    changed = {(w, j) for w, values in rows.items() for j, image in enumerate(values)
               if not np.array_equal(image, original[w][j])}
    n = sum(SIZES.values())
    used = set()
    out = dict(pages=len(records), pairs=0, equal_boxes=0, common_pixels=0, slots=n, changed_slots=len(changed))
    for arm in ARMS:
        out[arm] = dict(source_pixels=0, masked_pixels=0, masked=0, raster_changed=0,
                        changed_pixels=evidence[arm]["changed_pixels"], source_changed=evidence[arm]["source_changed"])
    for page in records:
        for pair, (l, t, r, b) in pairs(page):
            area = (r-l)*(b-t)
            out["common_pixels"] += area
            out["equal_boxes"] += int(pair[0]["box_r"] == pair[1]["box_r"])
            out["pairs"] += 1
            for arm, c in zip(ARMS, pair, strict=True):
                x, y, u, v = c["box_r"]
                key = w, j = c["bucket"], c["slot"]
                used.add(key)
                size = (u-x)*(v-y)
                check((area < size or key not in changed) and (rows[w][j, :, 8+c["natural"]:] == 255).all(),
                      "Changed unmasked slot or padding")
                side = out[arm]
                side["source_pixels"] += size
                side["masked_pixels"] += size-area
                side["masked"] += int(area < size)
                side["raster_changed"] += int(key in changed)
    check(out["pairs"] == prior.ROWS and changed <= used, "Changed unused slots or occurrence count")
    for arm in ARMS:
        side = out[arm]
        p, m = side["changed_pixels"], side["source_changed"]
        check(type(p) is type(m) is int and side["raster_changed"] <= m <= side["masked"]
              and m <= p <= side["masked_pixels"] and bool(m) == bool(p), "Invalid source change totals")
    return dict(out, requested_slots=len(used), unused_slots=n-len(used))


def verify_folder(folder, pin, records, original):
    base.private(folder)
    summary = document(folder/"crops.json", pin)
    rows = inventory(folder/"inputs", summary["inputs"], VERSION)
    totals = counts(records, original, rows, summary["counts"])
    check(packed(summary) == packed(dict(recipe(), inputs=summary["inputs"], counts=totals)), "Changed crop receipt")
    return summary


def verify(lab, pin):
    lab = Path(lab).absolute()
    records, original = archive(lab)
    return verify_folder(lab/"common102", pin, records, original)


def build(lab, replay=None):
    lab = Path(lab).absolute()
    base.private(lab)
    dest = lab/"common102"
    base.local(dest)
    if replay is None:
        check(not os.path.lexists(dest), "Use a fresh output directory")
    settings = recipe()
    check(settings["runtime"] == dict(python=sys.version.split()[0], numpy=np.__version__,
          pillow=old.PIL.__version__, cv2=old.cv2.__version__), "Use the study 98 image runtime")
    records, original = archive(lab)
    if replay is not None:
        verify_folder(dest, replay, records, original)
    restore(lab, records, original)
    rows, evidence = intervene(lab, records, original)
    totals = counts(records, original, rows, evidence)
    with TemporaryDirectory(dir=lab) as tmp:
        stage = Path(tmp)/"stage"
        folder = stage/"inputs"
        stage.mkdir(mode=0o700)
        folder.mkdir(mode=0o700)
        buckets = []
        for w, n in SIZES.items():
            key = save(folder/f"images_{w}.npy", npy(rows[w]))
            buckets.append(dict(width=w, n=n, sha256=key))
        inventory_doc = dict(version=VERSION, n=sum(SIZES.values()), buckets=buckets)
        inputs = save(folder/"hashes.json", packed(inventory_doc)+b"\n")
        summary = dict(settings, inputs=inputs, counts=totals)
        pin = save(stage/"crops.json", packed(summary)+b"\n")
        verify_folder(stage, pin, records, original)
        if replay is None:
            check(not os.path.lexists(dest), "Destination appeared while building")
            stage.rename(dest)
        else:
            check(pin == replay, "Replay receipt changed")
            for path in (stage/"crops.json", *folder.iterdir()):
                check(read(path, restricted=True) == read(dest/path.relative_to(stage), restricted=True),
                      "Replay bytes changed")
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--replay")
    print(build(**vars(cli.parse_args())))
