"""Invented, disjoint line groups for fitting and testing spacing decisions offline.

Only sorted digests and deterministic training/word plans are read for exclusions.
The two split inputs/ directories contain anonymous grayscale PNGs and five-key rows.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import random
import sys

from PIL import Image, ImageChops, ImageDraw, features

import boundary_render as br
import confidence_render as cr
import confidence_words as cw
import render
import syllables as sy
import vocabulary as vocab

VERSION = "printed-spacing-1"
SPLITS = ("fit", "test")
TONES = {"strong": (128, 160), "moderate": (73, 104), "weak": (27, 54)}
MARKS = ("rule", "dust", "frame", "crease")
PER_LENGTH = 96
SUPPLEMENT = {
    "labels": "e6421cb473a406e95ccb105aac98145a57c19b9876d0f89319818ef118e9cdb4",
    "images": "c4ab282c36a120fabc9a64606d406db310eb2221c9a94dd459ffe560e7962fc2",
}
BOUNDARY = {
    "dev": {
        "families": "3c9911c377f3ce75f429aa551823755284bb012c2550b73d023b335b203b75e3",
        "labels": "929384f48a09a468ffa337aac3cf4bd0a7a2d627afff4c0ed40ace0c2a4581c7",
        "images": "f5be5c32abc04d2b861bda2fce8e676d1059ae80223e6166c78f1dad6e950319",
    },
    "test": {
        "families": "eb7de28941eee3d020a34a97b158fd7dfb71dbc9f01e4b159d17b31f37775a48",
        "labels": "64a5f334a0379087ce63f62c386a8eb538a7fbd375c0686f915db9b316ade6ee",
        "images": "0e4133017a6b6824a575857c9ca0180b6f0361724eddcf9c4c7e53a2b2f31cff",
    },
}
check = sy.require


def family(word):
    return cw.digest(cw.family(word))


def exclusions(lab):
    """Recreate family digests in memory. Never read a prior manifest, crop or prediction."""
    scratch = lab / "printed-scratch01"
    pins = {}

    def opaque(folder, kind, pin):
        path = folder / (kind + ".sha256")
        values, _ = sy.exclusions([path], pin)
        pins[str(path.relative_to(lab))] = pin
        return values

    words = opaque(scratch / "exclusions25", "words", sy.DENY_WORDS)
    images = opaque(scratch / "exclusions25", "images", sy.DENY_IMAGES)
    hidden = lab / "printed-evidence01"
    labels = opaque(hidden, "labels", cw.BLIND_LABELS)
    images.update(opaque(hidden, "images", cw.BLIND_IMAGES))
    supplement = scratch / "syllables27/train"
    spellings, cores = set(), set()
    for _, parts, label in sy.generate(sy.schedule(), words):
        spellings.add(cw.digest(label))
        cores.add(cw.digest("".join(parts)))
    check(spellings == opaque(supplement, "labels", SUPPLEMENT["labels"]), "Supplement plan drift")
    images.update(opaque(supplement, "images", SUPPLEMENT["images"]))
    words.update(spellings, cores)
    guard = cw.Guard(words, images, labels)
    # Recover the original confidence plan before extending its exclusion lists.
    previous = set(cores)
    for split, groups in cw.plans(guard).items():
        folder = scratch / "confidence29" / split
        planned = {cw.digest(" ".join(g.tokens)) for g in groups if g.tokens}
        check(planned == opaque(folder, "labels", br.LABELS["confidence/" + split]), "Confidence plan drift")
        labels.update(planned)
        images.update(opaque(folder, "images", br.IMAGES["confidence/" + split]))
        previous.update(family(w) for g in groups for w in g.tokens)
    for split, counts in render.FULL.items():
        planned = set()
        for tokens in render.lines(split, counts):
            if tokens:
                planned.add(cw.digest(" ".join(tokens)))
                previous.update(family(w) for w in tokens)
        check(planned == opaque(scratch / "full" / split, "labels", br.LABELS["full/" + split]),
              "Original word plan drift")
        labels.update(planned)
    labels.update(spellings, opaque(lab / "receipt30", "labels", br.LABELS["receipt"]))
    images.update(opaque(lab / "receipt30", "images", br.IMAGES["receipt"]))
    for split, checksums in BOUNDARY.items():
        folder = lab / "boundary34" / split
        for kind, pool in (("families", previous), ("images", images), ("labels", labels)):
            pool.update(opaque(folder, kind, checksums[kind]))
    words.update(labels)
    return guard, previous, pins


@dataclass(frozen=True)
class Group:
    group: str
    tokens: tuple
    face: str
    tone: str
    mark: str


def assigned(text):
    return SPLITS[int(cw.digest(VERSION + "/part/" + text)[:2], 16) % 2]


def plans(split, guard, previous):
    """Allocate disjoint components and whole families before any typography choices."""
    check(split in SPLITS, "Unknown split")
    rng = random.Random(f"{VERSION}/words/{split}")
    decks = {lang: tuple(sorted({w for raw in role[lang].split()
                                if assigned(w := vocab.nfc(raw).casefold()) == split})
                         for role in (cw.FIRST, cw.LAST)) for lang in cw.FIRST}
    used = set(previous)
    for n in range(8):
        for i in range(PER_LENGTH):
            key = cw.digest(f"{VERSION}/{split}/{n}/{i}")
            face, mode, tone, repeat = i % 4, i // 4 % 4, i // 16 % 3, i // 48
            start = ("bn", "en")[mode % 2]
            other = "en" if start == "bn" else "bn"
            pivot = rng.randrange(1, n) if mode >= 2 and n > 1 else n
            tokens = []
            for j in range(n):
                lang = start if j < pivot else other
                numeric = rng.random() < .30
                for _ in range(1024):
                    word = cw.numeric(rng, lang) if numeric else cw.lexical(rng, lang, *decks[lang])
                    k = family(word)
                    if (assigned(cw.family(word)) != split or k in used
                            or any(cw.digest(v) in guard.words for v in cw.variants(word))
                            or j == n - 1 and cw.digest(" ".join((*tokens, word))) in guard.lines):
                        continue
                    used.add(k)
                    tokens.append(word)
                    break
                else:
                    raise ValueError("Insufficient fresh spelling families")
            label = " ".join(tokens)
            check(label == vocab.nfc(label) and set(label) <= set(vocab.ALPHABET), "Unrecognized character")
            yield Group(key, tuple(tokens), cw.FACES[face], tuple(TONES)[tone] if n else "none",
                        MARKS[(mode + tone + face + repeat + n) % 4] if n else "rule")


def spacings(rng, size, n):
    """For uneven spacing, permute gaps in pairs, preserving the middle line's full extent."""
    if n == 1:
        return {"regular": []}
    k = n - 1
    narrow = [rng.randint(1, round(.12 * size)) for _ in range(k)]
    low, high = round(.30 * size), round(.46 * size)
    regular = [rng.randint(low, high) for _ in range(k)]
    band = range(round(.16 * size), round(.25 * size) + 1)
    middle = [rng.choice(band) for _ in range(k)]
    result = dict(regular=regular, middle=middle, narrow=narrow)
    if k >= 2:
        uneven = middle.copy()
        indices = rng.sample(range(k), k)
        for a, b in zip(indices[::2], indices[1::2]):
            middle[a], middle[b] = rng.choice([(x, y) for x in band for y in band
                                              if low <= x + y - narrow[a] <= high])
            uneven[a] = narrow[a]
            uneven[b] = regular[b] = middle[a] + middle[b] - narrow[a]
        result["uneven"] = uneven
    return result


def layout(group):
    """Scale and trim before positioning so distances count actual empty ink columns."""
    rng = random.Random(f"{VERSION}/layout/{group.group}")
    if not group.tokens:
        return (rng.randint(96, 1360), rng.randint(38, 106)), None, 0, {"none": []}
    strength = rng.randint(*TONES[group.tone])
    lut = [round(a * strength / 255) for a in range(256)]
    left, top, right, bottom = [rng.randint(14, 30) for _ in range(4)]
    blur = rng.choice((0., .18, .34, .45))
    for size in reversed(cr.SIZES[:rng.randrange(len(cr.SIZES)) + 1]):
        masks = []
        for token in group.tokens:
            ink, _, dy = cr.shape(token, group.face, size, 0, blur)
            delta = ink.point(lut)
            check(delta.getextrema()[1] >= 20, "Invisible ink")
            box = delta.getbbox()
            masks.append((delta.crop(box), dy + box[1]))
        gaps = spacings(rng, size, len(masks))
        span = sum(gaps["regular"])
        width = left + sum(m.width for m, _ in masks) + span + right
        baseline = top - min(dy for _, dy in masks)
        height = baseline + max(dy + m.height for m, dy in masks) + bottom
        if width > cr.LIMIT[0] or height > cr.LIMIT[1]:
            continue
        views = {}
        for name, spaces in gaps.items():
            x = left + (span - sum(spaces)) // 2
            pieces = []
            for i, (mask, dy) in enumerate(masks):
                if i:
                    x += spaces[i-1]
                pieces.append((mask, x, baseline + dy))
                x += mask.width
            views[name] = pieces
        return (width, height), size, strength, views
    raise ValueError("Line exceeds limit")


def paper(dims, key, style):
    """A fixed canvas per texture. Bare blanks have no ink, shading or sensor noise."""
    rng = random.Random(f"{VERSION}/paper/{key}")
    w, h = dims
    level = rng.randint(226, 249)
    if style == "plain":
        return Image.new("L", dims, level)
    check(style in MARKS, "Unknown paper")
    drop = rng.randint(9, 26)
    center = rng.randrange(w)
    direction = rng.randrange(2)
    ramp = [level - (w - 1 - x if direction else x) * drop // w
            - (max(0, 22 - 2 * abs(center - x)) if style == "crease" else 0) for x in range(w)]
    image = Image.frombytes("L", dims, bytes(ramp) * h)
    pen = ImageDraw.Draw(image)
    shade = rng.randint(69, 156)
    if style == "rule":
        y = rng.choice((6, h - 7))
        pen.line((4, y, w - 5, y + rng.randint(-2, 2)), fill=shade, width=rng.randint(1, 2))
    elif style == "dust":
        for _ in range(3 + w // 145):
            x, y = rng.randint(4, w - 8), rng.choice((4, h - 8))
            pen.ellipse((x, y, x + 2, y + 2), fill=shade)
    elif style == "frame":
        pen.rectangle((4, 4, w - 5, h - 5), outline=shade)
    spread = rng.randint(2, 6)
    lut = bytes(128 + round(spread * (i - 127.5) / 127.5) for i in range(256))
    noise = Image.frombytes("L", dims, rng.randbytes(w * h).translate(lut))
    return ImageChops.add(image, noise, offset=-128)


def variants(group):
    dims, size, strength, views = layout(group)
    for texture, style in (("plain", "plain"), ("marked", group.mark)):
        background = paper(dims, group.group, style)
        for space, pieces in views.items():
            image, words = background.copy(), []
            for token, (mask, x, y) in zip(group.tokens, pieces, strict=True):
                box = [x, y, x + mask.width, y + mask.height]
                before = background.crop(box)
                after = ImageChops.subtract(before, mask)
                check(ImageChops.difference(before, after).tobytes() == mask.tobytes(), "Clipped tone")
                image.paste(after, box)
                words.append(dict(text=token, box=box))
            br.verify(image, words, background)
            yield image, dict(group=group.group, face=group.face if words else None, size=size, paper=style,
                              ink=strength, spacing=space, texture=texture, tone=group.tone,
                              blank=not words, words=words, label=" ".join(group.tokens))

def stage(folder, split, guard, previous, shapers, images, rasters):
    folder.mkdir(mode=0o700)
    inputs = folder / "inputs"
    inputs.mkdir(mode=0o700)
    rows, labels, families, groups = [], set(), set(), set()
    totals, views, counts, papers, sizes = (Counter() for _ in range(5))
    for group in plans(split, guard, previous):
        groups.add(group.group)
        if group.tokens:
            label = cw.digest(" ".join(group.tokens))
            check(label not in guard.lines and label not in labels, "Repeated line")
            labels.add(label)
        for word in group.tokens:
            key = family(word)
            check(key not in families and key not in previous, "Overlapping family")
            families.add(key)
            if render.language(word) == "bn":
                shapers[group.face].glyphs(word)
        for image, attrs in variants(group):
            png = BytesIO()
            image.save(png, format="PNG")
            raw = png.getvalue()
            key = sha256(raw).hexdigest()
            raster = image.size, sha256(image.tobytes()).digest()
            check(key not in images and key not in guard.images and raster not in rasters, "Repeated image")
            images.add(key)
            rasters.add(raster)
            item = dict(id=key, img=key + ".png", image_sha256=key, width=image.width, height=image.height)
            sy.write(inputs / item["img"], raw)
            rows.append((item, dict(item, **attrs)))
            tokens = group.tokens
            totals.update(words=len(tokens), blanks=int(not tokens),
                          mixed_lines=int(len({render.language(t) for t in tokens}) == 2),
                          digit_words=sum(any(c.isdecimal() for c in t) for t in tokens),
                          ascii_zero_words=sum(cw.core(t).startswith("0") for t in tokens),
                          bn_zero_words=sum(cw.core(t).startswith("০") for t in tokens),
                          conjunct_words=sum("্" in t for t in tokens))
            views["/".join(attrs[k] for k in ("tone", "spacing", "texture"))] += 1
            counts[len(tokens)] += 1
            papers[attrs["paper"]] += 1
            if tokens:
                sizes[attrs["size"]] += 1
    n = PER_LENGTH
    check(len(rows) == 50*n and len(groups) == 8*n and len(labels) == 7*n and len(families) == 28*n
          and totals["words"] == 214*n and totals["blanks"] == 2*n and totals["mixed_lines"] == 23*n
          and totals["bn_zero_words"] and totals["ascii_zero_words"], "Incomplete split")
    random.Random(f"{VERSION}/shuffle/{split}").shuffle(rows)
    refs, blind = folder / "manifest.jsonl", inputs / "manifest.jsonl"
    sy.write(refs, cr.encode_rows(r for _, r in rows))
    sy.write(blind, cr.encode_rows(b for b, _ in rows))
    lists = {}
    for name, keys in (("images", [b["id"] for b, _ in rows]), ("labels", labels), ("families", families)):
        path = folder / (name + ".sha256")
        sy.write(path, "".join(h + "\n" for h in sorted(keys)).encode())
        lists[name] = render.digest(path)
    return dict(images=len(rows), groups=len(groups), families=len(families), views=views, **totals,
                lengths=counts, papers=papers, sizes=sizes, lists=lists,
                inputs_sha256=render.digest(blind), manifest_sha256=render.digest(refs)), families


def prepare(out, lab):
    check(not out.is_symlink() and not out.exists() and out.parent.is_dir()
          and not (out.parent.stat().st_mode & 0o077) and out.parent.stat().st_uid == os.getuid()
          and not any((d / ".git").exists() for d in out.resolve().parents), "Use fresh private storage")
    check(features.check("raqm") and all(render.digest(p) == sha for p, sha in cr.FONTS.values()),
          "Pinned fonts or RAQM missing")
    guard, previous, pins = exclusions(lab)
    shapers = {name: sy.Shaper(name) for name in cw.FACES}
    out.mkdir(mode=0o700)
    images, rasters, families, results = set(), set(), set(), {}
    for split in SPLITS:
        results[split], seen = stage(out / split, split, guard, previous, shapers, images, rasters)
        check(seen.isdisjoint(families), "Cross-split family overlap")
        families.update(seen)
    files = [__file__, br.__file__, cr.__file__, cw.__file__, sy.__file__, vocab.__file__, render.__file__]
    report = dict(version=VERSION, splits=results, python=sys.version.split()[0], pillow=render.pillow_version,
                  raqm=features.version("raqm"), harfbuzz=shapers["Sans"].hb.VERSION_STRING,
                  freetype=features.version("freetype2"), fonts={p.name: h for p, h in cr.FONTS.values()},
                  scripts={Path(p).name: render.digest(Path(p)) for p in files},
                  exclusions=dict(files=pins, families=len(previous), images=len(guard.images),
                                  labels=len(guard.lines), words=len(guard.words)))
    sy.write(out / "summary.json", (render.encode(report) + "\n").encode())
    return render.digest(out / "summary.json")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lab", type=Path, required=True)
    print(prepare(**vars(parser.parse_args())))
