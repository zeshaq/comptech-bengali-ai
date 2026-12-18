"""Cross spacing, ink and paper on fresh groups of synthetic Bangla and English words."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
import os
from pathlib import Path
import random
import sys

from PIL import Image, ImageChops, ImageDraw, features

import confidence_render as cr
import confidence_words as cw
import render
import syllables as sy
import vocabulary as vocab

VERSION = "printed-boundaries-1"
LENGTHS = {"dev": 64, "test": 192}
LABELS = {
    "full/train": "8897f1b95bed9c1ef38dd77f7ec2b1eccde814284f40ec3b42819efa92f1919e",
    "full/dev": "651aa044ee809d9449cab9b9e5f9e63a80c6dc1c995162a78b6c30400ccca105",
    "confidence/fit": "6663290dff34228978b8f506692098ddd565ed5cbfae524f5f1f2c2c65a5ba74",
    "confidence/validation": "9c6ff3a18daf7c1199f59ef4d9c377facd1a0d9fc910fa7fc28916ef70e162cb",
    "receipt": "03deac4176326b0d96a92e6b05ca870e3cf9f1f8fba4262e67c681b5b63c30be",
}
IMAGES = {
    "confidence/fit": "fde4f3dbc60aa8a4f79a083c55700c57b8e2a928cfaecb05049c6f2e62cd34aa",
    "confidence/validation": "54f72bbcbe89268d3fb437979069700bc77c42375e42d14120621d42ba8a575a",
    "receipt": "64c5e17ccbc34396349fc83a43ecab81e2c0779d26f85afce487e3e1421868ce",
}
check = sy.require


def exclusions(full, confidence, receipt, **kwargs):
    """Consume only hash lists for old evaluations. Rebuild spelling guards from generator seeds."""
    guard = cw.guards(**kwargs)
    previous = {cw.family(word) for groups in cw.plans(guard).values()
                for g in groups for word in g.tokens}
    check(len(previous) == 14336, "Prior family count changed")
    folders = dict(full=full, confidence=confidence, receipt=receipt)
    for pins, name, keys in ((LABELS, "labels", guard.lines), (IMAGES, "images", guard.images)):
        for path, checksum in pins.items():
            folder, _, sub = path.partition("/")
            extra, _ = sy.exclusions([folders[folder] / sub / (name + ".sha256")], checksum)
            keys.update(extra)
    return guard, previous


def plans(split, count, guard, previous):
    """Distinct families, including digit runs across scripts, cases and exterior punctuation."""
    check(split in LENGTHS and 0 < count <= LENGTHS[split], "Unknown split or count")
    rng = random.Random(f"{VERSION}/tokens/{split}")
    decks = {lang: tuple(sorted({vocab.nfc(w).casefold() for w in role[lang].split()})
                         for role in (cw.FIRST, cw.LAST)) for lang in cw.FIRST}
    used = set(previous)
    for length in range(8):
        for i in range(count):
            key = cw.digest(f"{VERSION}/{split}/{length}/{i}")
            mode = (i // 4) % 4
            start = ("bn", "en")[mode % 2]
            other = "en" if start == "bn" else "bn"
            pivot = rng.randrange(1, length) if mode >= 2 and length > 1 else length
            words = []
            for j in range(length):
                lang = start if j < pivot else other
                numeric = rng.random() < .30
                for _ in range(1024):
                    word = cw.numeric(rng, lang) if numeric else cw.lexical(rng, lang, *decks[lang])
                    family = cw.family(word)
                    bucket = int(cw.digest(VERSION + "/family/" + family)[:2], 16)
                    if ((bucket < 64) != (split == "dev") or family in used or
                            any(cw.digest(s) in guard.words for s in cw.variants(word)) or
                            length == 1 and cw.digest(word) in guard.lines):
                        continue
                    used.add(family)
                    words.append(word)
                    break
                else:
                    raise ValueError("Insufficient new families")
            label = " ".join(words)
            check((not label or cw.digest(label) not in guard.lines)
                  and vocab.nfc(label) == label and set(label) <= set(vocab.ALPHABET),
                  "Excluded or incompatible label")
            yield cw.Group(split, key, tuple(words), cw.FACES[i % 4], "crossed")


def layouts(group):
    """Keep glyph masks, size, baseline and margins unchanged when tightening only whitespace."""
    rng = random.Random(f"{VERSION}/layout/{group.group}")
    n = len(group.tokens)
    if not n:
        return None, {"none": ((rng.randint(95, 1360), rng.randint(34, 100)), [])}
    offsets = [rng.randint(14, 32) for _ in range(4)]
    gaps = {"regular": [rng.uniform(.28, .49) for _ in range(n - 1)]}
    if n > 1:
        gaps["narrow"] = [rng.uniform(.052, .13) for _ in range(n - 1)]
    blur = rng.choice((0., .2, .35, .46))
    for size in reversed(cr.SIZES[:rng.randrange(len(cr.SIZES)) + 1]):
        masks = [cr.shape(word, group.face, size, 0, blur) for word in group.tokens]
        baseline = offsets[1] - min(top for _, _, top in masks)
        height = baseline + max(top + mask.height for mask, _, top in masks) + offsets[3]
        views = {}
        for name, widths in gaps.items():
            x = offsets[0]
            pieces = []
            for i, (mask, _, top) in enumerate(masks):
                if i:
                    x += max(1, round(size * widths[i - 1]))
                pieces.append((mask, x, baseline + top))
                x += mask.width
            views[name] = ((x + offsets[2], height), pieces)
        w, h = views["regular"][0]
        if w <= cr.LIMIT[0] and h <= cr.LIMIT[1]:
            return size, views
    raise ValueError("Unplaceable field")


def paper(dims, key, texture):
    """A pencil rule, dust, margin or crease plus low-amplitude sensor noise."""
    rng = random.Random(f"{VERSION}/paper/{key}")
    w, h = dims
    level = rng.randint(222, 250)
    background = Image.new("L", dims, level)
    if texture == "plain":
        return background, texture
    check(texture == "marked", "Unknown paper")
    style = rng.choice(("rule", "dust", "frame", "crease"))
    drawing = ImageDraw.Draw(background)
    drop = rng.randint(12, 31)
    for x in range(w):
        drawing.line((x, 0, x, h - 1), fill=level - x * drop // w)
    shade = rng.randint(88, 152)
    if style == "rule":
        drawing.line((5, h - 7, w - 6, h - 5), fill=shade, width=rng.randint(1, 2))
    elif style == "dust":
        for _ in range(2 + w // 150):
            x, y = rng.randint(3, w - 6), rng.choice((5, h - 8))
            drawing.ellipse((x, y, x + 2, y + 2), fill=shade)
    elif style == "frame":
        drawing.rectangle((4, 4, w - 5, h - 5), outline=shade)
    else:
        center = rng.randrange(w)
        for x in range(max(0, center - 13), min(w, center + 14)):
            drawing.line((x, 0, x, h - 1), fill=level - x * drop // w - 26 + 2 * abs(center - x))
    spread = rng.randint(3, 8)
    lut = bytes(128 + round(spread * (n - 127.5) / 127.5) for n in range(256))
    noise = Image.frombytes("L", dims, rng.randbytes(w * h).translate(lut))
    return ImageChops.add(background, noise, offset=-128), style


def verify(image, words, background):
    delta = ImageChops.difference(background, image)
    end = 0
    for word in words:
        x, y, u, v = word["box"]
        check(end < x < u < image.width and 0 < y < v < image.height, "Invalid rectangle")
        check(delta.crop((x, y, u, v)).getbbox() == (0, 0, u - x, v - y), "Inexact word ink")
        delta.paste(0, (x, y, u, v))
        end = u
    check(delta.getbbox() is None, "Unassigned ink")


def variants(group):
    size, views = layouts(group)
    rng = random.Random(f"{VERSION}/tone/{group.group}")
    tones = {"strong": rng.randint(127, 152), "weak": rng.randint(29, 56)} if size else {"none": 0}
    for (space, (dims, pieces)), texture in product(views.items(), ("plain", "marked")):
        background, style = paper(dims, group.group, texture)
        for tone, strength in tones.items():
            image, words = background.copy(), []
            for token, (mask, x, y) in zip(group.tokens, pieces, strict=True):
                rect = (x, y, x + mask.width, y + mask.height)
                before = background.crop(rect)
                sub = mask.point([round(a * strength / 255) for a in range(256)])
                check(sub.getextrema()[1] >= 20, "Invisible word")
                after = ImageChops.subtract(before, sub)
                check(ImageChops.difference(before, after).tobytes() == sub.tobytes(), "Clipped tone")
                image.paste(after, rect)
                a, b, c, d = sub.getbbox()
                words.append(dict(text=token, box=[x + a, y + b, x + c, y + d]))
            verify(image, words, background)
            yield image, dict(group=group.group, face=group.face if size else None, size=size, paper=style,
                              ink=strength, spacing=space, texture=texture, tone=tone,
                              blank=not words, words=words, label=" ".join(group.tokens))


def stage(folder, split, guard, previous, shapers, images, rasters):
    folder.mkdir(mode=0o700)
    inputs = folder / "inputs"
    inputs.mkdir(mode=0o700)
    rows, labels, families = [], set(), set()
    by_view, totals = Counter(), Counter()
    count = LENGTHS[split]
    for group in plans(split, count, guard, previous):
        if group.tokens:
            labels.add(cw.digest(" ".join(group.tokens)))
        for word in group.tokens:
            families.add(cw.family(word))
            if render.language(word) == "bn":
                shapers[group.face].glyphs(word)
        for image, attrs in variants(group):
            png = BytesIO()
            image.save(png, format="PNG")
            raw = png.getvalue()
            key = sha256(raw).hexdigest()
            raster = image.size, sha256(image.tobytes()).digest()
            check(key not in images and key not in guard.images and raster not in rasters, "Duplicate image")
            images.add(key)
            rasters.add(raster)
            item = dict(id=key, img=key + ".png", image_sha256=key, width=image.width, height=image.height)
            sy.write(inputs / item["img"], raw)
            rows.append((item, dict(item, **attrs)))
            totals.update(words=len(attrs["words"]), blanks=int(attrs["blank"]),
                          digit_words=sum(any(c.isdecimal() for c in w) for w in group.tokens),
                          conjunct_words=sum("্" in w for w in group.tokens))
            by_view["/".join(attrs[k] for k in ("tone", "spacing", "texture"))] += 1
    check(len(rows) == 54 * count and len(labels) == 7 * count and len(families) == 28 * count
          and totals["words"] == 220 * count and totals["blanks"] == 2 * count, "Incomplete split")
    random.Random(f"{VERSION}/shuffle/{split}").shuffle(rows)
    refs, blind = folder / "manifest.jsonl", inputs / "manifest.jsonl"
    sy.write(refs, cr.encode_rows(r for _, r in rows))
    sy.write(blind, cr.encode_rows(b for b, _ in rows))
    for name, keys in (("images", [b["id"] for b, _ in rows]), ("labels", labels),
                       ("families", map(cw.digest, families))):
        sy.write(folder / (name + ".sha256"), "".join(h + "\n" for h in sorted(keys)).encode())
    return dict(images=len(rows), groups=8 * count, families=len(families), views=by_view, **totals,
                inputs_sha256=render.digest(blind), manifest_sha256=render.digest(refs)), families


def prepare(out, **sources):
    check(not out.is_symlink() and not out.exists() and out.parent.is_dir()
          and not (out.parent.stat().st_mode & 0o077)
          and not any((d / ".git").exists() for d in out.resolve().parents), "Use fresh private storage")
    check(features.check("raqm") and all(render.digest(p) == sha for p, sha in cr.FONTS.values()),
          "Pinned fonts or RAQM missing")
    guard, previous = exclusions(**sources)
    shapers = {name: sy.Shaper(name) for name in cw.FACES}
    out.mkdir(mode=0o700)
    images, rasters, families, results = set(), set(), set(), {}
    for split in LENGTHS:
        results[split], seen = stage(out / split, split, guard, previous, shapers, images, rasters)
        check(seen.isdisjoint(families | previous), "Cross-pool spelling overlap")
        families.update(seen)
    files = [__file__, cr.__file__, cw.__file__, sy.__file__, vocab.__file__, render.__file__]
    report = dict(version=VERSION, splits=results, python=sys.version.split()[0], pillow=render.pillow_version,
                  raqm=features.version("raqm"), harfbuzz=shapers["Sans"].hb.VERSION_STRING,
                  freetype=features.version("freetype2"), fonts={p.name: h for p, h in cr.FONTS.values()},
                  scripts={Path(p).name: render.digest(Path(p)) for p in files})
    sy.write(out / "summary.json", (render.encode(report) + "\n").encode())
    print(render.digest(out / "summary.json"))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("out", type=Path)
    for name in ("full", "exclusions", "supplement", "opaque", "confidence", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
