"""Replace only printed numeral fields with one eligible BPS2025 sheet per line.

Run on the training workstation. Only the train/ subdirectory is model input.
Private siblings bind source hashes, placement, attribution and changes.
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

from PIL import Image, ImageChops

import fields
from prepare import ROOT, digest, records
import bps_integrity as bps

PRINTED = "4fed1d934f7932f5045d57dd2cdad2431955d0d732f20bf076bfb57e2b341542"
SOURCES = "e10f1128678c3b3c9f18a974ebb678728655e03175a176e8a93422d24aeeb4c9"
MASKS = "99fe506e341100eb3a59da69b82b76d4d9ba5a4e917006acc75de2ab9e6b0b74"
SCRIPTS = {
    "ocr_adapter/fields.py": "1ecdbfaba7d183a51daa12061c9d49db01c29e9fb147bba6a46f1227695d849e",
    "v2/build_bps_lines.py": "24f84a4a5f06316812ee315567c3d5aa741ae033c420a4b68bb36ad354c876f5",
    "bps_integrity.py": "7451857de0562b8d4d5fa5d700c120aed5bd503b78550d68143bde2d6bb82853",
}
CREDIT = ("BPS2025 v3 by Md Monir Ahammod Bin Atique, https://data.mendeley.com/datasets/mt6jfkxprj/3 "
          "under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. "
          "Extracted and resized numeral masks, composited on synthetic paper.")


def encode(rows):
    return "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows).encode()


def writers(path):
    if digest(path) != bps.TRAIN_SHA:
        raise ValueError("expected corrected BPS training manifest")
    rows = list(records(path))
    sheets = {int(r["writer"]) for r in rows}
    if (len(rows) != 3044 or len(sheets) != 281 or sheets & bps.SHEETS
            or any(w % 5 == 0 or w % 10 == 1 for w in sheets)
            or any(r["writer"] != str(int(r["writer"])) for r in rows)):
        raise ValueError("invalid BPS training sheets")
    return sheets


def inventory(root, training):
    """Check filenames against the sheet whitelist before opening any source JPEG."""
    sheets = writers(training / "manifest.jsonl")
    items = {}
    for pool in ("train", "validation", "test"):  # Publisher pools all contain training sheets.
        for cls in range(50, 60):
            folder = root / pool / str(cls)
            if root.is_symlink() or folder.parent.is_symlink() or folder.is_symlink():
                raise ValueError("unexpected source directory")
            for name in os.listdir(folder):
                match = re.match(r"img([0-9]+)", name)
                if not match or int(match[1]) not in sheets:
                    continue
                sheet, path = int(match[1]), folder / name
                if (not re.fullmatch(r"img[0-9]+_cropped_[0-9]+\.jpg", name)
                        or path.is_symlink() or not path.is_file() or (sheet, cls) in items):
                    raise ValueError("unexpected or repeated training glyph")
                items[sheet, cls] = dict(sheet=sheet, cls=cls, path=path.relative_to(root).as_posix(),
                                         sha256=digest(path))
    raw = encode(items[key] for key in sorted(items))
    _, counts = bps.collisions((w, c, item["sha256"]) for (w, c), item in items.items())
    if (sha256(raw).hexdigest() != SOURCES or counts["unique_images"] != 2797
            or {w for w, _ in items} != sheets):
        raise ValueError("changed BPS numeral inventory")
    return items, raw


def assignments(rows, sources):
    """Use the first unused sheet containing all the required numeral classes."""
    if bps.CH[50:] != list("১২৩৪৫৬৭৮৯০"):
        raise ValueError("changed numeral class mapping")
    available = sorted({w for w, _ in sources}, key=lambda w: sha256(f"hand-fields20:{w}".encode()).digest())
    result = {}
    for i, row in enumerate(rows):
        text = row["ref"]
        if not text.isdecimal():
            continue
        classes = tuple(bps.classes(text))
        sheet = next((w for w in available if all((w, c) in sources for c in classes)), None)
        if sheet is None:
            raise ValueError("insufficient eligible sheets")
        available.remove(sheet)
        result[i] = sheet, classes
    return result


def png(image):
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def controls(paper, printed):
    if (digest(paper / "manifest.jsonl") != fields.PAPER
            or digest(printed / "manifest.jsonl") != PRINTED
            or any(digest(ROOT / "eval/fonts" / name) != sha for name, sha in fields.FONTS.items())):
        raise ValueError("unexpected paper, printed fields or fonts")
    originals, rows = (list(records(folder / "manifest.jsonl")) for folder in (paper, printed))
    specs = fields.assignments(originals)
    images = []
    for i, (source, control) in enumerate(zip(originals, rows, strict=True)):
        raw = (paper / source["img"]).read_bytes()
        expected = dict(source)
        if sha256(raw).hexdigest() != source["image_sha256"]:
            raise ValueError("altered background")
        if i in specs:
            expected.update(id=f"field_train_{i}", img=f"field_train_{i}.png",
                            ref=specs[i][0], split="synthetic", language="bn")
            with Image.open(BytesIO(raw)) as background:
                raw = png(fields.overlay(background, *specs[i]))
            expected.update(image_sha256=sha256(raw).hexdigest())
        if expected != control or raw != (printed / control["img"]).read_bytes():
            raise ValueError("printed control replay failed")
        images.append(raw)
    return originals, rows, images, specs


def mask_inventory(root, sources):
    # Import only the renderer's pure glyph operation. Its split loader is never called.
    sys.path.insert(0, str(ROOT / "finetune/v2"))
    import build_bps_lines as builder
    import numpy as np
    import cv2

    cv2.setNumThreads(1)
    if digest(Path(builder.__file__)) != SCRIPTS["v2/build_bps_lines.py"]:
        raise ValueError("unexpected BPS renderer")

    masks, rows = {}, []
    for key, item in sorted(sources.items()):
        path = root / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError("changed training glyph")
        alpha = builder.glyph(str(path))
        row = dict(sheet=key[0], cls=key[1], mask_size=None, mask_sha256=None)
        rows.append(row)
        if alpha is None:  # The project extractor rejects empty or insufficient ink.
            continue
        if (alpha.ndim != 2 or not np.isfinite(alpha).all()
                or alpha.min() < 0 or alpha.max() > 1 or np.count_nonzero(alpha) < 30):
            raise ValueError("invalid BPS ink mask")
        mask = Image.fromarray(np.rint(255 * alpha).astype(np.uint8))
        row.update(mask_size=mask.size, mask_sha256=sha256(mask.tobytes()).hexdigest())
        masks[key] = mask
    raw = encode(rows)
    distinct = {(r["mask_size"], r["mask_sha256"]) for r in rows if r["mask_size"]}
    if sha256(raw).hexdigest() != MASKS or len(masks) != 2780 or len(distinct) != len(masks):
        raise ValueError("changed BPS mask inventory")
    return masks, raw


def overlay(background, printed, masks, opacity, jitter):
    """Match visible printed height and top. Reuse fields.overlay's center and jitter."""
    old = ImageChops.difference(background, printed).getbbox()
    if old is None or not masks:
        raise ValueError("missing numeral ink")
    top, height = old[1], old[3] - old[1]
    gap = max(1, round(height / 8))
    pieces = []
    for mask in masks:
        if (mask.mode != "L" or min(mask.size) < 2 or mask.getbbox() != (0, 0, *mask.size)
                or mask.width * mask.height - mask.histogram()[0] < 30):
            raise ValueError("empty or incomplete numeral mask")
        size = (max(2, round(mask.width * height / mask.height)), height)
        resized = mask.resize(size, Image.Resampling.BOX).point(lambda a: a * opacity / 255)
        if resized.getbbox() != (0, 0, *size):
            raise ValueError("lost numeral border after resizing")
        pieces.append(resized)
    width = sum(p.width for p in pieces) + gap * (len(pieces) - 1)
    x = (background.width - width) // 2 + jitter
    if x < 12 or x + width > background.width - 12 or top < 4 or top + height > background.height - 4:
        raise ValueError("clipped numeral line")
    alpha = Image.new("L", background.size)
    boxes = []
    for piece in pieces:
        alpha.paste(piece, (x, top))
        boxes.append([x, top, x + piece.width, top + height])
        x += piece.width + gap
    result = Image.composite(Image.new("L", background.size, 18), background, alpha)
    visible = ImageChops.difference(background, result)
    if any(visible.crop(box).getbbox() != (0, 0, *piece.size)
           for box, piece in zip(boxes, pieces, strict=True)):
        raise ValueError("invisible numeral edge")
    return result, old, boxes


def prepare(paper, printed, training, raw, destination):
    if destination.exists() or destination.is_symlink() or any(
            (p / ".git").exists() for p in destination.resolve().parents):
        raise ValueError("use a fresh private output outside Git")
    if any(digest(ROOT / "finetune" / name) != sha for name, sha in SCRIPTS.items()):
        raise ValueError("unexpected generator or source audit")
    original, rows, images, specs = controls(paper, printed)
    sources, inventory_bytes = inventory(raw, training)
    masks, mask_bytes = mask_inventory(raw, sources)
    plan = assignments(rows, masks)
    if (Counter(len(c) for _, c in plan.values()) != {1: 64, 3: 22, 4: 21, 5: 21}
            or any(c[0] != 59 for _, c in plan.values() if len(c) > 1)):
        raise ValueError("unexpected numeral assignments")
    provenance = []
    previous = {row["image_sha256"] for row in rows + original}
    for i, (sheet, classes) in plan.items():
        row = rows[i]
        _, face, size, opacity, jitter = specs[i]
        paper_path = paper / original[i]["img"]
        if digest(paper_path) != original[i]["image_sha256"]:
            raise ValueError("changed background")
        with Image.open(paper_path) as bg, Image.open(BytesIO(images[i])) as old:
            new, bbox, boxes = overlay(bg, old, [masks[sheet, c] for c in classes], opacity, jitter)
        images[i] = png(new)
        sha = sha256(images[i]).hexdigest()
        if sha in previous:
            raise ValueError("reused control image")
        glyphs = [dict(cls=c, box=box) for c, box in zip(classes, boxes, strict=True)]
        provenance.append(dict(index=i, sheet=sheet, glyphs=glyphs, printed_bbox=bbox, font=face,
                               size=size, opacity=opacity, jitter=jitter, printed_sha256=row["image_sha256"],
                               paper_sha256=original[i]["image_sha256"], image_sha256=sha))
        row.update(writer=str(sheet), image_sha256=sha)
    if len({r["image_sha256"] for r in rows}) != 512:
        raise ValueError("repeated training image")
    destination.mkdir(mode=0o700)
    target = destination / "train"
    target.mkdir(mode=0o700)
    with (target / "manifest.jsonl").open("x", encoding="utf-8") as stream:
        for row, image in zip(rows, images, strict=True):
            (target / row["img"]).write_bytes(image)
            print(json.dumps(row, ensure_ascii=False), file=stream)
    (destination / "sources.jsonl").write_bytes(inventory_bytes)
    (destination / "masks.jsonl").write_bytes(mask_bytes)
    (destination / "provenance.jsonl").write_bytes(encode(provenance))
    summary = dict(credit=CREDIT, scripts=SCRIPTS, generator=digest(Path(__file__)),
                   input=dict(paper=fields.PAPER, fields=PRINTED, bps=bps.TRAIN_SHA, sources=SOURCES, masks=MASKS),
                   available_masks=len(masks), raw_sources=len(sources),
                   modified=len(plan), sheets=len({s for s, _ in plan.values()}),
                   glyphs=sum(len(c) for _, c in plan.values()),
                   unique_glyphs=sum(len(set(c)) for _, c in plan.values()),
                   provenance=digest(destination / "provenance.jsonl"), manifest=digest(target / "manifest.jsonl"))
    (destination / "summary.json").write_bytes(encode([summary]))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("paper", "printed", "training", "raw", "destination"):
        parser.add_argument(key, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
