"""Matched private development fields for printed-word retention. No recognition or training."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import re
from string import digits
import sys
import zlib

import numpy as np
from PIL import Image, ImageFont, __version__ as pillow, features

import ink
import render
import vocabulary

VERSION = "retention48-1"
GUARDS = {
    "words": ("d951250caf4f56b9db047df182b1f0d165b53bcddfc7a170de71f81d02f03d73", 38323),
    "prior": ("228b7afe3c90f9a0ed53da419ca8422277949a8113c23dc499fa35bd87a53b2d", 25701),
    "numerals": ("ff691d956e9c83655c2ca4d3f22509b46146734f12487623a366e2578190a758", 12288),
}
FONTS = dict(render.FONTS)
for lang, name, pin in (
    ("en", "Sans", "e83493c945848ecd4a9ad0f6d19164541a0d3e23a9c952304a00a46e00272ac5"),
    ("en", "Serif", "0af0ff2be8f84910fb21ec5fe1b6b7395e3073250502a334baf6ca2f860c88fe"),
    ("bn", "Sans", "22c9ff99baca4d31c531ce450a1369beed889467e1ad964f4b8a6f810aa46955"),
    ("bn", "Serif", "96cc17640329810e2ac1b53d61ec4f429ba9bf729d4f37623a296581d79a5133"),
):
    regular = FONTS[lang, name][0].name
    FONTS[lang, name+"-Bold"] = render.SYSTEM / regular.replace("-Regular", "-Bold"), pin

STYLES = tuple(product(("Sans", "Serif", "Sans-Bold", "Serif-Bold"), (24, 30, 36, 42)))
VIEWS = {
    "ordinary": ("a", "b"),
    "lookalike": ("letter", "alternate"),
    "substitution": ("letter", "alternate", "ascii", "bengali"),
    "number": ("ascii", "bengali", "ascii_mixed", "bengali_mixed"),
}
# Potentially digit-like letter, alternate letter, and decimal character.
# Equal counts by design. These are visual hypotheses, not corpus frequencies.
PROFILES = ("OU0", "oe0", "QD0", "DP0", "IT1", "lt1", "ZN2", "zr2",
            "SC5", "sc5", "GC6", "bd6", "TY7", "BR8", "gp9", "qp9")
BN = "০১২৩৪৫৬৭৮৯"
OTHER = str.maketrans(digits + BN, BN + digits)
check = ink.require


def digest(data):
    return sha256(data).hexdigest()


def label_hash(text):
    return digest(text.encode("utf-8"))


def numeric_key(text):
    number = "".join(str(int(c)) for c in text if c.isdecimal())
    return label_hash(number) if number else None


def guard(path, key):
    pin, count = GUARDS[key]
    check(not path.is_symlink() and path.is_file(), "Missing exclusion file")
    raw = path.read_bytes()
    check(digest(raw) == pin and raw.endswith(b"\n"), "Unexpected exclusion hash")
    hashes = raw.decode("ascii").splitlines()
    check(len(hashes) == count and hashes == sorted(set(hashes)) and
          all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes), "Invalid exclusion inventory")
    return set(hashes)


def eligible(keys, excluded):
    return not (keys & excluded) and all(int(k[:2], 16) < 192 for k in keys)


def latin_pair(rng, profile, ordinary):
    """Alternate consonants and vowels around a single editable slot."""
    n = rng.randrange(5, 10)
    j = rng.randrange(n)
    if ordinary:
        first, second = rng.sample(rng.choice(("aeiu", "chjkmnprtvw")), 2)
    else:
        first, second = profile[:2]
    vowel = first.lower() in "aeiou"
    text = "".join(rng.choice("aeiou" if ((i-j) % 2 == 0) == vowel else "bcdfghjklmnprstvwz")
                   for i in range(n))
    if first.isupper() or ordinary and rng.randrange(4) == 0:
        text = text.upper()
        first, second = first.upper(), second.upper()
    elif rng.randrange(2):
        text = text.capitalize()
        if j == 0 and ordinary:
            first, second = first.upper(), second.upper()
    return tuple(text[:j] + c + text[j+1:] for c in (first, second)), j, [j]


def candidate(rng, kind, p, style):
    profile = PROFILES[p]
    if kind in ("ordinary", "lookalike"):
        return latin_pair(rng, profile, kind == "ordinary")
    n = rng.randrange(6, 11)
    j = rng.randrange(n)
    text = "".join(rng.choices(digits, k=n))
    if kind == "substitution":
        if (p + style // 4 + style % 4) % 2:
            text = text.translate(OTHER)
        chars = (*profile, profile[2].translate(OTHER))
        return tuple(text[:j] + c + text[j+1:] for c in chars), j, [j]
    if p % 4 == 0:
        text = "0" + text[1:]
    if p % 4 == 1:
        i = rng.randrange(1, n)
        text = text[:i] + text[i-1] + text[i+1:]
    # One switch, alternating positions, a suffix or a sparse subset.
    mode = p // 4
    if mode == 0:
        edits = [j]
    elif mode == 1:
        edits = list(range(j % 2, n, 2))
    elif mode == 2:
        j = rng.randrange(1, n)
        edits = list(range(j, n))
    else:
        edits = sorted(rng.sample(range(n), 3))
        j = rng.choice(edits)
    mixed = "".join(c.translate(OTHER) if i in edits else c for i, c in enumerate(text))
    return (text, text.translate(OTHER), mixed, mixed.translate(OTHER)), j, edits


def plans(words, excluded):
    used, values = set(), set()
    for kind in VIEWS:
        for style, (face, size) in enumerate(STYLES):
            for p in range(len(PROFILES)):
                group = label_hash(f"{VERSION}/{kind}/{style}/{p}")[:24]
                rng = Random(group)
                for _ in range(1000):
                    labels, index, switches = candidate(rng, kind, p, style)
                    keys = {numeric_key(t) for t in labels} - {None}
                    check(len(keys) == {"number": 1, "substitution": 2}.get(kind, 0), "Unexpected digit keys")
                    if not eligible(keys, excluded) or keys & values:
                        continue
                    variants = {v for t in labels for v in (t, t.lower(), t.upper(), t.capitalize())}
                    if any(label_hash(v) in words for v in variants) or any(t.casefold() in used for t in labels):
                        continue
                    check(len({t.casefold() for t in labels}) == len(labels) and
                          all(set(t) <= set(vocabulary.ALPHABET) for t in labels), "Invalid inventory")
                    used.update(t.casefold() for t in labels)
                    values.update(keys)
                    yield dict(kind=kind, group=group, face=face, size=size, index=index, switches=switches), labels
                    break
                else:
                    raise ValueError("Exhausted matching budget")


@lru_cache(maxsize=32)
def font(lang, face, size):
    return ImageFont.truetype(str(FONTS[lang, face][0]), size, layout_engine=ImageFont.Layout.RAQM)


@lru_cache(maxsize=2048)
def glyph(c, face, size):
    # ASCII slots always use the Latin face and Bengali slots the companion Bengali face.
    f = font("bn" if c in BN else "en", face, size)
    mask, (_, y) = f.getmask2(c, mode="L", anchor="ls", direction="ltr")
    image = Image.frombytes("L", mask.size, bytes(mask))
    box = image.getbbox()
    check(box and image.getextrema()[1] > 128 and bytes(mask) != bytes(f.getmask(chr(0x10ffff), mode="L")),
          "Empty or missing glyph")
    return image.crop(box), y+box[1], max(round(f.getlength(c)), box[2]-box[0]+1)


def draw(plan, labels):
    """Baseline and per-position advances are shared across paired views."""
    rng = Random(plan["group"] + "/paper")
    margin, paper, tone = rng.randint(8, 15), rng.randint(233, 255), rng.randint(10, 68)
    masks = [[glyph(c, plan["face"], plan["size"]) for c in text] for text in labels]
    widths = [max(m[2] for m in group) for group in zip(*masks, strict=True)]
    baseline = margin - min(y for row in masks for _, y, _ in row)
    h = baseline + margin + max(g.height+y for row in masks for g, y, _ in row)
    w = sum(widths) + 2*margin
    for label, row in zip(labels, masks, strict=True):
        image = Image.new("L", (w, h), paper)
        slots, x = [], margin
        for (mask, y, _), stride in zip(row, widths, strict=True):
            l, t = x + (stride-mask.width)//2, baseline+y
            rect = l, t, l+mask.width, t+mask.height
            image.paste(tone, rect, mask)
            a, b, u, v = image.crop(rect).point([int(z != paper) for z in range(256)]).getbbox()
            slots.append([l+a, t+b, l+u, t+v])
            x += stride
        combined = [slots[0][0], min(b for _, b, _, _ in slots),
                    slots[-1][2], max(v for _, _, _, v in slots)]
        yield image, slots, dict(text=label, box=combined)


def encode(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def stream(values):
    return "".join(v + "\n" for v in sorted(values)).encode("ascii")


def panel(words, prior, numerals):
    banned = guard(words, "words")
    old = guard(prior, "prior")
    additions = guard(numerals, "numerals")
    check(not old & additions and eligible(additions, old), "Unexpected numeric overlap")
    check(features.check("raqm") and all(ink.digest(p) == h for p, h in FONTS.values()), "Unreviewed fonts")
    entries, files = {}, {}
    keys, labels, crops = set(), set(), set()
    counts, widths, free = Counter(), Counter(), []
    for plan, texts in plans(banned, old | additions):
        for view, (image, slots, word) in zip(VIEWS[plan["kind"]], draw(plan, texts), strict=True):
            label = word["text"]
            line = ink.Line.observe(np.asarray(image))
            box, = line.regions([False]*len(line.gaps))
            check(line.regions(line.targets([word])) == [box] and
                  all(line.ink[t:v, l:u].any() for l, t, u, v in slots), "Lost ink")
            crop, frames = line.word(box)
            slack = frames - len(label) - sum(a == b for a, b in zip(label, label[1:]))
            check(slack >= 0 and crop.any(), "Insufficient CTC frames")
            free.append(slack)
            x, y, u, v = box
            widths[plan["kind"]] += int(round((u-x)*28/(v-y)) > 248)
            out = BytesIO()
            image.save(out, format="PNG")
            raw = out.getvalue()
            key = digest(raw)
            check(key not in entries and digest(crop.tobytes()) not in crops, "Repeated image or recognition crop")
            crops.add(digest(crop.tobytes()))
            files["inputs/"+key+".png"] = raw
            item = dict(id=key, img=key+".png", image_sha256=key, width=image.width, height=image.height)
            entries[key] = encode(item), encode(dict(item, **plan, view=view, label=label, slots=slots, words=[word]))
            labels.add(label_hash(label))
            if numeric_key(label):
                keys.add(numeric_key(label))
            counts[plan["kind"]] += 1
    check(len(entries) == len(labels) == 3072 and len(keys) == 768, "Unexpected development sizes")
    for index, name in enumerate(("inputs/manifest.jsonl", "manifest.jsonl")):
        files[name] = b"".join(entries[k][index] for k in sorted(entries))
    files["values.sha256"], files["words.sha256"] = stream(keys), stream(labels)
    scripts = [Path(m) for m in (__file__, ink.__file__, render.__file__, vocabulary.__file__)]
    files["summary.json"] = encode(dict(
        version=VERSION, groups=1024, images=len(entries), counts=counts, values=len(keys),
        wide=widths, min_spare_frames=min(free), inputs_sha256=digest(files["inputs/manifest.jsonl"]),
        manifest_sha256=digest(files["manifest.jsonl"]), values_sha256=digest(files["values.sha256"]),
        words_sha256=digest(files["words.sha256"]), guards={k: h for k, (h, _) in GUARDS.items()},
        scripts={p.name: ink.digest(p) for p in scripts}, fonts={p.name: h for p, h in FONTS.values()},
        python=sys.version.split()[0], pillow=pillow, raqm=features.version("raqm"),
        freetype=features.version("freetype2"), zlib=zlib.ZLIB_RUNTIME_VERSION, numpy=np.__version__))
    return files


def private(folder):
    check(folder.is_dir() and not folder.is_symlink() and folder.stat().st_uid == os.getuid()
          and folder.stat().st_mode & 0o077 == 0, "Use an owner-only directory")


def stage(destination, files, verify=False):
    private(destination.parent)
    check(not destination.is_symlink() and all(not (p/".git").exists() for p in destination.resolve().parents),
          "Keep the diagnostic outside Git")
    if not verify:
        destination.mkdir(mode=0o700)
        (destination / "inputs").mkdir(mode=0o700)
        for key, data in files.items():
            with open(destination / key, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as out:
                out.write(data)
    private(destination)
    private(destination / "inputs")
    check({p.relative_to(destination).as_posix() for p in destination.rglob("*")} == {*files, "inputs"},
          "Wrong stage inventory")
    for key, data in files.items():
        p = destination / key
        check(p.is_file() and not p.is_symlink() and p.stat().st_uid == os.getuid()
              and p.stat().st_mode & 0o077 == 0 and p.read_bytes() == data, "Changed diagnostic file")
    return digest(files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination", type=Path)
    for name in GUARDS:
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(stage(args.destination, panel(args.words, args.prior, args.numerals), args.verify))
