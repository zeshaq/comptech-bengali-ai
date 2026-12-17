"""Create two private, paired synthetic printed line pools. Never run a recognizer."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
import random
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, features

import confidence_words as cw
import render
import syllables as sy
import vocabulary as vocab

check = cw.check
FONTS = {("bn", face): data for face, data in sy.FONTS.items()}
FONTS.update({("en", face): render.FONTS["en", face] for face in ("Sans", "Serif")})
FONTS.update({
    ("en", "Sans-Bold"): (render.SYSTEM / "NotoSans-Bold.ttf",
                         "e83493c945848ecd4a9ad0f6d19164541a0d3e23a9c952304a00a46e00272ac5"),
    ("en", "Serif-Bold"): (render.SYSTEM / "NotoSerif-Bold.ttf",
                          "0af0ff2be8f84910fb21ec5fe1b6b7395e3073250502a334baf6ca2f860c88fe"),
})
SIZES = (22, 25, 28, 31, 34, 38, 42, 46)
LIMIT = (1440, 180)


@lru_cache(maxsize=64)
def font(lang, face, size):
    return ImageFont.truetype(str(FONTS[lang, face][0]), size, layout_engine=ImageFont.Layout.RAQM)


def shape(word, face, size, slope, blur):
    """Shear isolated word ink around the baseline. Pad before resampling and blur."""
    lang = render.language(word)
    mask, (_, top) = font(lang, face, size).getmask2(word, mode="L", anchor="ls", language=lang)
    ink = Image.frombytes("L", mask.size, bytes(mask))
    pad = 6
    rise = math.ceil(abs(slope) * ink.width)
    offset = pad + (rise if slope < 0 else 0)
    dims = (ink.width + pad * 2, ink.height + pad * 2 + rise)
    tile = ink.transform(dims, Image.Transform.AFFINE, (1, 0, -pad, -slope, 1, pad*slope - offset),
                         resample=Image.Resampling.BILINEAR)
    if blur:
        tile = tile.filter(ImageFilter.GaussianBlur(blur))
    box = tile.getbbox()
    check(box and min(box[:2]) > 0 and box[2] < tile.width and box[3] < tile.height, "Clipped mask")
    return tile.crop(box), box[0] - pad, top + box[1] - offset


def paper(dims, group, condition):
    """Generate a repeatable unmarked sheet from dimensions, group and condition."""
    rng = random.Random(f"{cw.VERSION}/paper/{group}/{condition}")
    stress = condition == "stress"
    kind = rng.choice(("plain", "ramp", "fold", "ramp", "dust", "rule") if stress else ("plain", "ramp"))
    w, h = dims
    level = rng.randint(225, 248)
    bg = Image.new("L", dims, level)
    pen = ImageDraw.Draw(bg)
    if kind == "ramp":
        drop = rng.randint(7, 22 if stress else 12)
        for x in range(w):
            pen.line((x, 0, x, h - 1), fill=level - x * drop // w)
    elif kind == "fold":
        middle = rng.randrange(w)
        for x in range(max(0, middle - 10), min(w, middle + 11)):
            pen.line((x, 0, x, h - 1), fill=level - 20 + 2 * abs(x - middle))
    elif kind == "dust":
        for _ in range(max(1, w // 200)):
            x = rng.randrange(3, w - 3)
            y = rng.choice((3, h - 5))
            pen.ellipse((x, y, x + 1, y + 1), fill=rng.randint(105, 170))
    elif kind == "rule":
        pen.line((3, h - 5, w - 3, h - 4), fill=rng.randint(125, 177))
    if stress:
        spread = rng.randint(3, 8)
        lookup = bytes(128 + round(spread * (n - 127.5) / 127.5) for n in range(256))
        noise = Image.frombytes("L", dims, rng.randbytes(w*h).translate(lookup))
        bg = ImageChops.add(bg, noise, offset=-128)
    return bg, kind


def treatment(group, condition):
    rng = random.Random(f"{cw.VERSION}/stress/{group.group}")
    if condition == "clean":
        return 0, 0, rng.randint(12, 69), (.26, .55)
    if group.stress_kind == "faded":
        return 0, 300, rng.randint(112, 160), (.23, .48)
    if group.stress_kind == "skew":
        angle = rng.choice((-1, 1)) * rng.randint(800, 1750)
        return angle, 350, rng.randint(27, 85), (.18, .43)
    if group.stress_kind == "blur":
        return 0, rng.randint(610, 820), rng.randint(43, 103), (.23, .48)
    check(group.stress_kind == "tight", "Unknown stress kind")
    return 0, 230, rng.randint(35, 95), (.05, .17)


def layout(group, condition, size):
    angle, blur, tone, spacing = treatment(group, condition)
    slope = math.tan(math.radians(angle / 1000))
    rng = random.Random(f"{cw.VERSION}/layout/{group.group}")
    if not group.tokens:
        dims = rng.randint(80, 1360), rng.randint(40, 93)
        return dims, [], {}
    x = rng.randint(12, 42)
    margins = (rng.randint(12, 42), rng.randint(10, 19), rng.randint(10, 19))
    items = []
    for token in group.tokens:
        mask, dx, dy = shape(token, group.face, size, slope, blur / 1000)
        y = round(slope * (x - dx)) + dy
        items.append((mask, x, y))
        x += mask.width + max(1, round(size * rng.uniform(*spacing)))
    baseline = margins[1] - min(y for _, _, y in items)
    pieces = [(m, x, y + baseline) for m, x, y in items]
    dims = (pieces[-1][1] + pieces[-1][0].width + margins[0],
            max(y + m.height for m, _, y in pieces) + margins[2])
    return dims, pieces, dict(skew_mdeg=angle, blur_milli_px=blur, ink=tone)


def pair(group):
    """Use one type size across both views and test both bounds before compositing."""
    rng = random.Random(f"{cw.VERSION}/size/{group.group}")
    for size in reversed(SIZES[:rng.randrange(len(SIZES)) + 1]):
        layouts = {c: layout(group, c, size) for c in ("clean", "stress")}
        if all(dims[0] <= LIMIT[0] and dims[1] <= LIMIT[1] for dims, _, _ in layouts.values()):
            break
    else:
        raise ValueError("Unplaceable line at minimum size")
    for condition, (dims, pieces, style) in layouts.items():
        image, kind = paper(dims, group.group, condition)
        words = []
        for text, (mask, x, y) in zip(group.tokens, pieces, strict=True):
            rect = (x, y, x + mask.width, y + mask.height)
            before = image.crop(rect)
            image.paste(style["ink"], rect, mask)
            delta = ImageChops.difference(before, image.crop(rect))
            check(delta.getextrema()[1] >= 48, "Insufficient contrast")
            a, b, c, d = delta.getbbox()
            words.append(dict(text=text, box=[x + a, y + b, x + c, y + d]))
        metadata = dict(group=group.group, condition=condition, stress_kind=group.stress_kind,
                        face=group.face if words else None, size=size if words else None,
                        paper=kind, **style)
        yield image, words, metadata


def verify_ink(image, row):
    """Reconstruct the background and require exact measured ink and no unassigned pixels."""
    bg, kind = paper(image.size, row["group"], row["condition"])
    check(kind == row["paper"], "Unexpected paper")
    delta = ImageChops.difference(bg, image)
    end = 0
    for word in row["words"]:
        x, y, u, v = word["box"]
        check(end < x < u < image.width and 0 < y < v < image.height, "Bad rectangle")
        diff = delta.crop((x, y, u, v))
        check(diff.getbbox() == (0, 0, u - x, v - y) and diff.getextrema()[1] >= 48, "Inexact word ink")
        delta.paste(0, (x, y, u, v))
        end = u
    check(delta.getbbox() is None, "Unassigned ink")


def encode_rows(rows):
    return "".join(render.encode(row) + "\n" for row in rows).encode()


def stage(path, groups, guard, rasters, images, shapers):
    path.mkdir(mode=0o700)
    inputs = path / "inputs"
    inputs.mkdir(mode=0o700)
    rows, labels, keys = [], set(), set()
    families = set()
    stats = {k: Counter() for k in ("lengths", "families", "papers", "conditions", "stress_kinds", "sizes", "scripts")}
    counts = Counter()
    alphabet = set()
    for group in groups:
        label = " ".join(group.tokens)
        for text in group.tokens:
            check(cw.family(text) not in families and not any(cw.digest(v) in guard.words
                  for v in cw.variants(text)), "Repeated or withheld family")
            families.add(cw.family(text))
            if render.language(text) == "bn":
                shapers[group.face].glyphs(text)
        if label:
            key = cw.digest(label)
            check(key not in labels and key not in guard.lines, "Repeated or excluded label")
            labels.add(key)
            alphabet.update(label)
        for image, words, meta in pair(group):
            out = BytesIO()
            image.save(out, format="PNG")
            raw = out.getvalue()
            key = sha256(raw).hexdigest()
            raster = image.size, sha256(image.tobytes()).digest()
            check(key not in guard.images and key not in images and raster not in rasters, "Repeated image")
            images.add(key)
            keys.add(key)
            rasters.add(raster)
            item = dict(id=key, img=key + ".png", image_sha256=key, width=image.width, height=image.height)
            row = dict(item, blank=not words, label=label, words=words, **meta)
            with Image.open(BytesIO(raw)) as decoded:
                verify_ink(decoded, row)
            sy.write(inputs / item["img"], raw)
            rows.append((item, row))
            stats["lengths"][len(words)] += 1
            stats["conditions"][meta["condition"]] += 1
            stats["papers"][meta["paper"]] += 1
            stats["stress_kinds"][meta["stress_kind"]] += int(meta["condition"] == "stress")
            if words:
                stats["families"][meta["face"]] += 1
                stats["sizes"][meta["size"]] += 1
                langs = {render.language(t) for t in group.tokens}
                stats["scripts"]["mixed" if len(langs) > 1 else langs.pop()] += 1
            for token in group.tokens:
                counts["words"] += 1
                counts["conjunct_words"] += int("্" in token)
                digits = [c for c in token if c.isdecimal()]
                counts["ascii_digit_words"] += int(any(c.isascii() for c in digits))
                counts["bn_digit_words"] += int(any(c in vocab.BN_DIGITS for c in digits))
                counts["leading_zero_words"] += int(len(digits) > 1 and int(digits[0]) == 0)
    random.Random(f"{cw.VERSION}/shuffle/{path.name}").shuffle(rows)
    reference, blind = path / "manifest.jsonl", inputs / "manifest.jsonl"
    sy.write(reference, encode_rows(row for _, row in rows))
    sy.write(blind, encode_rows(item for item, _ in rows))
    for name, hashes in (("images", keys), ("labels", labels)):
        sy.write(path / (name + ".sha256"), "".join(h + "\n" for h in sorted(hashes)).encode())
    report = dict(images=len(keys), groups=len(groups), unique_labels=len(labels),
                  unique_words=len(families), word_families=len(families),
                  missing_characters="".join(sorted(set(vocab.ALPHABET) - alphabet)),
                  manifest_sha256=render.digest(reference), inputs_sha256=render.digest(blind), **stats, **counts)
    return report, (labels, families, {g.group for g in groups})


def prepare(destination, exclusions, supplement, opaque):
    check(not destination.is_symlink() and not destination.exists()
          and not any((d / ".git").exists() for d in destination.resolve().parents),
          "Use a fresh private directory outside Git")
    check(features.check("raqm") and len(vocab.ALPHABET) == 146 and
          all(render.digest(path) == pin for path, pin in FONTS.values()), "Missing pinned fonts or RAQM")
    guard = cw.guards(exclusions, supplement, opaque)
    plans = cw.plans(guard)
    shapers = {name: sy.Shaper(name) for name in cw.FACES}
    destination.mkdir(mode=0o700)
    rasters, images = set(), set()
    results, inventory = {}, []
    for name in cw.SPLITS:
        report, seen = stage(destination / name, plans[name], guard, rasters, images, shapers)
        check(report["lengths"] == {n: cw.PER_LENGTH * 2 for n in range(8)}
              and report["groups"] == cw.PER_LENGTH * 8 and report["words"] == cw.PER_LENGTH * 56
              and report["unique_labels"] == cw.PER_LENGTH * 7 and not report["missing_characters"],
              "Incomplete pool")
        results[name] = report
        inventory.append(seen)
    check(all(a.isdisjoint(b) for a, b in zip(*inventory, strict=True)), "Cross-pool overlap")
    pins = dict(words=sy.DENY_WORDS, images=sy.DENY_IMAGES, supplement=cw.SUPPLEMENT,
                opaque_labels=cw.BLIND_LABELS, opaque_images=cw.BLIND_IMAGES)
    report = dict(version=cw.VERSION, alphabet=vocab.ALPHABET, splits=results, guards=pins,
                  fonts={p.name: pin for p, pin in FONTS.values()}, python=sys.version.split()[0],
                  pillow=render.pillow_version, raqm=features.version("raqm"),
                  freetype=features.version("freetype2"), harfbuzz=shapers["Sans"].hb.VERSION_STRING,
                  scripts={p.name: render.digest(p) for p in map(Path, (
                      __file__, cw.__file__, sy.__file__, vocab.__file__, render.__file__))})
    sy.write(destination / "summary.json", (render.encode(report) + "\n").encode())
    return report


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--exclusions", type=Path, required=True, help="Pinned original word/image digest directory")
    parser.add_argument("--supplement", type=Path, required=True, help="Pinned supplemental train manifest")
    parser.add_argument("--opaque", type=Path, required=True, help="Opaque label/image digest directory")
    args = parser.parse_args()
    for name, split in prepare(**vars(args))["splits"].items():
        print(name, split["images"], split["groups"], split["words"], split["inputs_sha256"])
