"""Freeze or reconstruct an isolated, paired, one-word printed numeral evaluation."""
import argparse
from calendar import monthrange
from datetime import date, time
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from random import Random
import re
from string import ascii_uppercase, digits
import sys

from PIL import Image, ImageFont, ImageOps, __version__ as pillow_version, features

import vocabulary

VERSION = "printed-numerals-1"
PRIOR_SHA = "228b7afe3c90f9a0ed53da419ca8422277949a8113c23dc499fa35bd87a53b2d"
FONT_SHA = "816d21bd2eec915e9f03412f8e6379075aae97019d872135334b50b5c1ce0a87"
FAMILIES = ("plain", "leading_zero", "repeated", "grouped", "amount", "date", "time", "reference")
SCRIPTS = ("ascii", "bengali", "ascii_flip", "bengali_flip")
STYLES = tuple(product(("Sans", "Serif"), ("Regular", "Bold"), (20, 26, 34, 42)))
BENGALI = "০১২৩৪৫৬৭৮৯"
KEYS = ("id", "img", "image_sha256", "width", "height")


def prior(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PRIOR_SHA:
        raise ValueError("Changed train/dev word exclusion list")
    lines = raw.decode("ascii").splitlines()
    if len(lines) != 25701 or lines != sorted(set(lines)) or not all(
            re.fullmatch("[0-9a-f]{64}", v) for v in lines):
        raise ValueError("Malformed exclusion list")
    return set(lines)


def template(rng, family):
    """Return a formatted ASCII value and the eligible digit indices for its edit."""
    def number(n):
        return "".join(rng.choices(digits, k=n))

    n = rng.randrange(5, 11)
    if family == "leading_zero":
        k = rng.randint(1, 3)
        return "0" * k + number(n), range(k, k + n)
    if family == "repeated":
        start = rng.randrange(n - 2)
        text = number(start) + rng.choice(digits) * 3 + number(n - start - 3)
        return text, [i for i in range(n) if i not in range(start, start + 3)]
    if family == "date":
        y, m = rng.randrange(1900, 2100), rng.randint(1, 12)
        d = rng.randint(1, monthrange(y, m)[1])
        return f"{d:02}/{m:02}/{y:04}", range(8)
    if family == "time":
        return f"{rng.randrange(24):02}:{rng.randrange(60):02}:{rng.randrange(60):02}", range(6)
    if family == "grouped":
        k = rng.randint(1, 3)
        return number(k) + "," + number(3) + "," + number(3), range(k + 6)
    if family == "amount":
        k = rng.randint(1, 3)
        return number(k) + "," + number(3) + "." + number(2), range(k + 5)
    if family == "reference":
        return "".join(rng.choices(ascii_uppercase, k=2)) + "-" + number(n), range(n)
    if family == "plain":
        return number(n), range(n)
    raise ValueError("Unknown family")


def pair(rng, family, seen):
    for _ in range(20000):
        a, eligible = template(rng, family)
        positions = [i for i, c in enumerate(a) if c in digits]
        vi = rng.choice(eligible)
        i = positions[vi]
        b = a[:i] + rng.choice(digits.replace(a[i], "")) + a[i + 1:]
        try:
            if family == "date":
                day, month, year = map(int, b.split("/"))
                if not 1900 <= year < 2100:
                    continue
                date(year, month, day)
            if family == "time":
                time(*map(int, b.split(":")))
        except ValueError:
            continue
        hashes = [sha256("".join(t[j] for j in positions).encode("ascii")).digest() for t in (a, b)]
        if any(h[0] < 192 or h.hex() in seen for h in hashes):
            continue
        seen.update(h.hex() for h in hashes)
        si = rng.choice([j for j in range(len(positions)) if j != vi])
        return (a, b), vi, si
    raise ValueError("No eligible pair within the fixed search budget")


def groups(excluded, smoke=False):
    # Allocate a separate pilot first so even pilot values cannot recur in full.
    seen = set(excluded)
    for pilot in (True, False):
        for j, family in enumerate(FAMILIES):
            for i in range(2 if pilot else 64):
                group = f"{'pilot' if pilot else 'full'}-{family}-{i:02}"
                values, vi, si = pair(Random(VERSION + "/" + group), family, seen)
                if pilot == smoke:
                    style = STYLES[(2 * j + i if pilot else i) % len(STYLES)]
                    yield group, family, style, values, vi, si
        if smoke:
            return


def spelling(text, script, si):
    out = []
    j = 0
    for c in text:
        if c in digits:
            if script.startswith("bengali") ^ (script.endswith("_flip") and j == si):
                c = BENGALI[int(c)]
            j += 1
        out.append(c)
    return "".join(out)


def font_path(face, weight, numeric):
    name = f"Noto{face}{'Bengali' if numeric else ''}-{weight}.ttf"
    if numeric and weight == "Regular":
        return Path(__file__).resolve().parents[2] / "eval" / "fonts" / name
    return Path("/usr/share/fonts/truetype/noto") / name


def fonts():
    paths = [font_path(*k) for k in product(("Sans", "Serif"), ("Regular", "Bold"), (True, False))]
    files = {p.name: p.read_bytes() for p in paths}
    if not features.check("raqm") or sha256(b"".join(files[k] for k in sorted(files))).hexdigest() != FONT_SHA:
        raise ValueError("Requires RAQM and the eight exact Noto files")
    return {k: sha256(v).hexdigest() for k, v in files.items()}


@lru_cache(maxsize=32)
def font(style, numeric):
    face, weight, size = style
    return ImageFont.truetype(str(font_path(face, weight, numeric)), size, layout_engine=ImageFont.Layout.RAQM)


@lru_cache(maxsize=1024)
def glyph(style, c):
    # Use the same Bengali-capable face for every decimal in every script arm.
    f = font(style, c.isdecimal())
    mask, (_, offset) = f.getmask2(c, mode="L", anchor="ls", direction="ltr")
    image = Image.frombytes("L", mask.size, bytes(mask))
    box = image.getbbox()
    if not box or image.getextrema()[1] < 128:
        raise ValueError("Empty or faint glyph")
    tight = image.crop(box)
    return tight, offset + box[1], max(round(f.getlength(c)), tight.width)


def layout(template_text, style):
    """Return shared canvas, baseline and half-open character cells for the octet."""
    numerals = [glyph(style, c) for c in digits + BENGALI]
    others = [glyph(style, c) for c in template_text if not c.isdecimal()]
    advance = max(g[2] for g in numerals)
    pad = max(4, style[2] // 5)
    baseline = pad - min(g[1] for g in numerals + others)
    height = baseline + max(mask.height + y for mask, y, _ in numerals + others) + pad
    x, cells = pad, []
    for c in template_text:
        w = advance if c.isdecimal() else glyph(style, c)[2]
        cells.append((x, x + w))
        x += w
    return (x + pad, height), baseline, cells


def raster(text, style, geometry):
    size, baseline, cells = geometry
    mask = Image.new("L", size)
    for (left, right), c in zip(cells, text, strict=True):
        glyph_mask, top, _ = glyph(style, c)
        mask.paste(glyph_mask, ((left + right - glyph_mask.width) // 2, baseline + top))
    png = BytesIO()
    ImageOps.invert(mask).save(png, format="PNG")
    return png.getvalue(), list(mask.getbbox())


def examples(excluded, smoke):
    ids = set()
    for group, family, style, values, vi, si in groups(excluded, smoke):
        face, weight, size = style
        geometry = layout(values[0], style)
        width, height = geometry[0]
        for member, value in zip("ab", values, strict=True):
            for script in SCRIPTS:
                label = spelling(value, script, si)
                if len(label) > 24 or set(label) - set(vocabulary.ALPHABET):
                    raise ValueError("Unexpected target characters or length")
                raw, box = raster(label, style, geometry)
                key = sha256(raw).hexdigest()
                if key in ids:
                    raise ValueError("Duplicate image or indistinguishable intervention")
                ids.add(key)
                yield dict(id=key, img=key + ".png", image_sha256=key, width=width, height=height,
                           blank=False, label=label, words=[dict(text=label, box=box)], family=family,
                           group=group, variant=member + "_" + script, value_member=member, script=script,
                           value_index=vi, script_index=si, face=face, weight=weight, size=size), raw


def encode(row):
    return (json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def prepare(destination, exclusions, smoke=False, verify=False):
    """Use a fresh private stage, or re-render every byte for read-only verification."""
    excluded = prior(exclusions)
    pins = fonts()
    inputs = destination / "inputs"
    if destination.is_symlink() or any((d / ".git").exists() for d in destination.resolve().parents):
        raise ValueError("Use a private directory outside Git")
    if verify:
        if inputs.is_symlink() or {f.name for f in destination.iterdir()} != {
                "inputs", "summary.json", "manifest.jsonl"}:
            raise ValueError("Unexpected stage structure")
    else:
        destination.mkdir(mode=0o700)
        inputs.mkdir(mode=0o700)

    def check_or_write(path, content):
        if verify:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
                raise ValueError("Stage failed reconstruction")
        else:
            with path.open("xb") as f:
                f.write(content)
        return sha256(content).hexdigest()

    records = []
    for row, png in examples(excluded, smoke):
        check_or_write(inputs / row["img"], png)
        records.append(row)
    records.sort(key=lambda r: r["id"])
    refs = check_or_write(destination / "manifest.jsonl", b"".join(map(encode, records)))
    blind = check_or_write(inputs / "manifest.jsonl", b"".join(encode({k: r[k] for k in KEYS}) for r in records))
    if {p.name for p in inputs.iterdir()} != {"manifest.jsonl", *(r["img"] for r in records)}:
        raise ValueError("Unexpected blind inputs")
    meta = dict(version=VERSION, smoke=smoke, images=len(records), words=len(records),
                groups=len(records) // 8, prior_sha256=PRIOR_SHA, prior_values=len(excluded),
                manifest_sha256=refs, inputs_sha256=blind, fonts=pins, python=sys.version.split()[0],
                pillow=pillow_version, raqm=features.version("raqm"), freetype=features.version("freetype2"),
                zlib=features.version("zlib"),
                scripts={p.name: sha256(p.read_bytes()).hexdigest()
                         for p in (Path(__file__), Path(vocabulary.__file__))})
    check_or_write(destination / "summary.json", encode(meta))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("exclusions", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = prepare(args.destination, args.exclusions, args.smoke, args.verify)
    print(result["images"], result["inputs_sha256"], result["manifest_sha256"], sha256(encode(result)).hexdigest())
