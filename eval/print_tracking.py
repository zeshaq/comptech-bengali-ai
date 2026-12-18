"""Render the frozen tracking plan or compare every byte against a private stage."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import sys

from PIL import Image, ImageChops, ImageDraw, features

import print_tracking_keys as keys
from print_tracking_keys import VERSION, check, cw, render, sy, boundary
import confidence_render as cr
import ink

DEV = "381d83412edb83dcfc49a0bb1820dc6c4e4203aa6ebf094c1bfc91f9312d04cd"
EXCLUSIONS = "f6dce511eb44b690318cd3f79e93593e9c66f0f82c0a2b5d1986976374724f19"
VIEWS = ("compact_one", "compact_two", "tracked_one", "tracked_two")


def canvas(row, kind):
    dims = tuple(row["dimensions"])
    rng = Random(row["group"] + "/paper/" + kind)
    mode = row["paper"] if kind != "negative" else ("rule" if row["ruled"] else "plain")
    sheet = Image.new("L", dims, rng.randint(229, 246))
    if mode == "noise":
        lut = bytes(125 + i * 7 // 256 for i in range(256))
        noise = Image.frombytes("L", dims, rng.randbytes(sheet.width * sheet.height).translate(lut))
        sheet = ImageChops.add(sheet, noise, offset=-128)
    if mode == "rule":
        ImageDraw.Draw(sheet).line((12, sheet.height-8, sheet.width-13, sheet.height-8), fill=113)
    return sheet, mode


def gutters(row, view):
    """Hold the code span fixed within each tracking level."""
    a, b = row["pair"]
    c, t = round(.10 * row["size"]), round(.22 * row["size"])
    gaps = [c if view.startswith("compact") else t] * (len(a)+len(b)-1)
    if view.endswith("_two"):
        center = len(a)-1
        gaps[center] += t-c
        slots = [i for i in range(len(gaps)) if i != center]
        for i in Random(row["group"] + "/space").sample(slots, t-c):
            gaps[i] -= 1
    check(min(gaps) >= 1, "Code characters touched")
    return gaps


def enclose(boxes):
    x, y, u, v = zip(*boxes)
    return [min(x), min(y), max(u), max(v)]


def code_words(row, boxes, separate):
    start, end = row["pair"]
    n = len(start)
    ranges = [(start, boxes[:n]), (end, boxes[n:])] if separate else [(start+end, boxes)]
    return [dict(text=text, box=enclose(parts)) for text, parts in ranges]


def geometry(row, kind, shaper):
    """Rasterize every shaped lexical word and each digit once for all paired views."""
    target = kind == "target"
    parts = list(row["flank"] if target else row["anchors"].get(kind, []))
    if target:
        parts[2:2] = "".join(row["pair"])
    size = row["size"]
    strength = 48 if row["paper"] == "faint" else 158
    lut = [round(x*strength/255) for x in range(256)]
    stamps = []
    for part in parts:
        if render.language(part) == "bn":
            shaper.glyphs(part)
        bitmap, _, y = cr.shape(part, row["face"], size, 0, 0)
        bitmap = bitmap.point(lut)
        box = bitmap.getbbox()
        check(box and bitmap.getextrema()[1] > 20, "Missing ink")
        stamps.append((bitmap.crop(box), y + box[1]))
    return parts, stamps


def bands(row, kind, shaper):
    parts, stamps = geometry(row, kind, shaper)
    bg, paper = canvas(row, kind)
    rng = Random(row["group"] + "/" + kind)
    start = rng.randint(30, 84)
    low = min((dy for _, dy in stamps), default=0)
    high = max((dy+im.height for im, dy in stamps), default=0)
    baseline = (bg.height - (high - low))//2 - low
    gap = round(.36 * row["size"])
    target = kind == "target"
    views = ("ambiguous",) if row["ambiguous"] else (VIEWS if target else ("ordinary",))
    for view in views:
        image, boxes = bg.copy(), []
        spaces = [gap] * (len(stamps)-1)
        if kind == "mixed":
            spaces = [max(1, gap//3), gap*2-gap//3, gap]
        if target:
            inside = gutters(row, view)
            difference = sum(gutters(row, "tracked_one")) - sum(inside)
            spaces = [gap, gap+difference//2, *inside, gap+difference-difference//2]
        x = start
        for (mask, dy), dist in zip(stamps, [0, *spaces] if stamps else [], strict=True):
            x += dist
            y = baseline + dy
            box = [x, y, x+mask.width, y+mask.height]
            check(0 < x < box[2] < image.width and 8 < y < box[3] < image.height-8, "Clipped stamp")
            patch = ImageChops.subtract(bg.crop(box), mask)
            image.paste(patch, box)
            check(ImageChops.subtract(bg.crop(box), image.crop(box)).tobytes() == mask.tobytes(),
                  "Glyph or tone changed")
            boxes.append(box)
            x = box[2]
        glyphs = boxes[2:-1] if target else []
        attrs = dict(group=row["group"], kind=kind, view=view, paper=paper, size=row["size"],
                     face=row["face"], script=row["script"] if target else None, glyphs=glyphs,
                     pivot=len(row["pair"][0]) if target else None)
        readings = []
        for paired in ([False, True] if view == "ambiguous" else [view.endswith("_two")]):
            words = [dict(text=t, box=b) for t, b in zip(parts, boxes, strict=True)]
            if target:
                words[2:-1] = code_words(row, glyphs, paired)
            boundary.verify(image, words, bg)
            readings.append(dict(words=words, label=" ".join(w["text"] for w in words)))
        if len(readings) == 1:
            attrs.update(readings[0], blank=not parts)
        else:
            attrs.update(alternatives=readings)
        yield image, attrs


def png(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    raw = buf.getvalue()
    k = sha256(raw).hexdigest()
    return dict(id=k, img=k+".png", image_sha256=k, width=image.width, height=image.height), raw


def pages(row, group):
    order = ["bn", "en", "mixed", "negative", "target"]
    Random(row["group"] + "/order").shuffle(order)
    width, height = row["dimensions"]
    for view in VIEWS:
        page = Image.new("L", (width, height*len(order)))
        lines = []
        for i, kind in enumerate(order):
            image, ref = group[(kind, view if kind == "target" else "ordinary")]
            y = i*height
            page.paste(image, (0, y))
            rect = [0, y, width, y+height]
            check(page.crop(rect).tobytes() == image.tobytes(), "Changed page pixels")
            words = [dict(text=w["text"], box=[x, a+y, u, b+y]) for w in ref["words"]
                     for x, a, u, b in [w["box"]]]
            lines.append(dict(id=ref["id"], crop=rect, words=words))
        item, raw = png(page)
        yield dict(item, group=row["group"], view=view, lines=lines), raw


class Storage:
    def __init__(self, root, verify):
        check(not root.is_symlink() and root.parent.is_dir() and not root.parent.stat().st_mode & 0o077
              and root.parent.stat().st_uid == os.getuid() and not any((p/".git").exists()
              for p in root.resolve().parents), "Expected private location outside Git")
        self.root, self.verify, self.files = root, verify, set()
        for name in ("", "inputs", "pages", "ambiguity", "ambiguity/inputs"):
            folder = root/name
            if not verify:
                folder.mkdir(mode=0o700)
            check(not folder.is_symlink() and folder.is_dir() and not folder.stat().st_mode & 0o077
                  and folder.stat().st_uid == os.getuid(), "Non-private directory")

    def save(self, name, raw):
        path = self.root/name
        if self.verify:
            check(not path.is_symlink() and path.is_file() and not path.stat().st_mode & 0o077
                  and path.stat().st_uid == os.getuid() and path.read_bytes() == raw, "Unverified artifact")
        else:
            sy.write(path, raw)
        self.files.add(path)
        return sha256(raw).hexdigest()


def load(root, expected):
    """Validate a reviewed pack before local scoring. Image pixels are read by ink.load_image."""
    check(not root.is_symlink() and not (root/"summary.json").is_symlink()
          and ink.digest(root/"summary.json") == expected, "Unreviewed stage")
    info = json.loads((root/"summary.json").read_bytes())
    check(info["version"] == VERSION and info["split"] in keys.COUNT, "Unexpected protocol")
    for name, pin in info["files"].items():
        path = root/name
        check(not path.is_symlink() and ink.digest(path) == pin, "Changed stage metadata")
    rows = [json.loads(line) for line in (root/"manifest.jsonl").read_bytes().splitlines()]
    items = ink.manifest(root/"inputs", info["inputs_sha256"])
    check(len(rows) == info["images"] and all(item == {k: r[k] for k in ink.KEYS}
          for item, r in zip(items, rows, strict=True)), "Changed reference order")
    return info, rows


def stage(lab, split, out, plan_sha256, verify=False):
    check(keys.key(render.encode(keys.PINS)) == EXCLUSIONS, "Changed exclusion scheme")
    pool = keys.guards(lab)
    plan = keys.plan(split, pool)
    factors, lists = keys.validate(plan, split, pool)
    source = keys.encoded(plan)
    check(sha256(source).hexdigest() == plan_sha256 and (split != "dev" or plan_sha256 == DEV),
          "Changed source assignment")
    check(features.check("raqm") and all(render.digest(p) == h for p, h in cr.FONTS.values()),
          "Missing RAQM or reviewed fonts")
    shapers = {face: sy.Shaper(face) for face in cw.FACES}
    storage = Storage(out, verify)
    files = {"sources.jsonl": storage.save("sources.jsonl", source)}
    refs, controls, maps, rasters, images = [], [], [], set(), set()
    for row in plan:
        group = {}
        amb = row["ambiguous"]
        for kind in (["target"] if amb else ["bn", "en", "mixed", "negative", "target"]):
            for image, attrs in bands(row, kind, shapers[row["face"]]):
                item, raw = png(image)
                k = item["id"]
                pixels = (image.size, sha256(image.tobytes()).digest())
                check(k not in images and pixels not in rasters and k not in pool["images"], "Repeated raster")
                images.add(k)
                rasters.add(pixels)
                ref = dict(item, **attrs)
                group[kind, attrs["view"]] = image, ref
                (controls if amb else refs).append(ref)
                storage.save(("ambiguity/" if amb else "")+"inputs/"+item["img"], raw)
        if not amb:
            for page, raw in pages(row, group):
                storage.save("pages/"+page["img"], raw)
                maps.append(page)
    n = keys.COUNT[split]
    words = sum(len(r["words"]) for r in refs)
    placed = sum(len(line["words"]) for p in maps for line in p["lines"])
    check(len(controls) == n//8 and len(refs) == 8*n and len(maps) == 4*n
          and words == 28*n and placed == 58*n, "Incomplete panel")
    files["pages.jsonl"] = storage.save("pages.jsonl", keys.encoded(maps))
    for part, rows in [("", refs), ("ambiguity/", controls)]:
        rows.sort(key=lambda r: r["id"])
        for folder, payload in (("", rows), ("inputs/", ({k:r[k] for k in ink.KEYS} for r in rows))):
            name = part+folder+"manifest.jsonl"
            files[name] = storage.save(name, keys.encoded(payload))
        ink.manifest(out/part/"inputs", files[part+"inputs/manifest.jsonl"])
    for name, hashes in dict(lists, images=images).items():
        files[name+".sha256"] = storage.save(name+".sha256", "".join(k+"\n" for k in sorted(hashes)).encode())
    scripts = [__file__, ink.__file__, cr.__file__, keys.__file__, cw.__file__, sy.__file__, render.__file__,
               keys.vocab.__file__, boundary.__file__, keys.spacing.__file__]
    summary = dict(version=VERSION, split=split, counts=factors, images=len(refs), words=words,
                   pages=len(maps), placed_words=placed, ambiguity=len(controls), inputs_sha256=files["inputs/manifest.jsonl"],
                   manifest_sha256=files["manifest.jsonl"], files=files, guards=EXCLUSIONS,
                   python=sys.version.split()[0], pillow=render.pillow_version, raqm=features.version("raqm"),
                   freetype=features.version("freetype2"), harfbuzz=shapers["Sans"].hb.VERSION_STRING,
                   fonts={p.name:h for p, h in cr.FONTS.values()},
                   scripts={Path(p).name:ink.digest(Path(p)) for p in scripts})
    pin = storage.save("summary.json", keys.encoded([summary]))
    check({p for p in out.rglob("*") if p.is_file() or p.is_symlink()} == storage.files, "Unexpected files")
    return dict(summary_sha256=pin, inputs_sha256=summary["inputs_sha256"],
                manifest_sha256=summary["manifest_sha256"], words=words, placed_words=placed)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("split", choices=keys.COUNT)
    parser.add_argument("out", type=Path)
    parser.add_argument("plan_sha256")
    parser.add_argument("--verify", action="store_true")
    print(render.encode(stage(**vars(parser.parse_args()))))
