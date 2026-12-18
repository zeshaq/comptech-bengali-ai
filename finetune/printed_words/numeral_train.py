"""Training-only paired numeral images. No recognizer, evaluation data or prior labels.

Each value contributes two complementary script assignments per arm. Between arms
only digit scripts change. Keep every stage and all comparison lists outside Git.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO
from itertools import product
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageChops, features

import ink
import render
import syllables as sy
import vocabulary as vocab

VERSION = "printed-numerals-1"
ARMS = ("homogeneous", "mixed")
ROLES = ("leading", "repeat", "neighbors", "date", "amount", "reference")
PATTERNS = ("isolated", "switch", "block", "alternating")
PRIOR = "228b7afe3c90f9a0ed53da419ca8422277949a8113c23dc499fa35bd87a53b2d"
GUARDS = dict(words=sy.DENY_WORDS, images=sy.DENY_IMAGES, values=PRIOR)
ASCII = "0123456789"
SYMBOLS = ASCII + vocab.BN_DIGITS + "৳#.,-/"
check = sy.require


def digits(text):
    """Preserve every leading zero. Formatting and script have no role in the split."""
    return "".join(str(int(c)) for c in text if c.isdecimal())


def key(text):
    value = digits(text)
    check(value, "Missing digits")
    return sha256(value.encode("ascii")).hexdigest()


def train_bucket(value_hash):
    return int(value_hash[:2], 16) < 192


def candidate(rng, role, serial):
    """Invent a formatted ASCII-digit word and optional forced crossing between two digits."""
    if role == "leading":
        n = rng.randint(4, 10)
        zeros = rng.randint(1, min(3, n-3))
        return "0"*zeros + rng.choice(ASCII[1:]) + "".join(rng.choices(ASCII, k=n-zeros-1)), None
    if role in ("neighbors", "repeat"):
        n = rng.randint(6, 11)
        t = rng.choices(ASCII, k=n)
        i = rng.randint(0, n-4)
        focus = f"{serial % 100:02d}" if role == "neighbors" else str(serial % 10)*rng.randint(2, 3)
        t[i:i+len(focus)] = focus
        return "".join(t), i+1
    if role == "date":
        d = date(1980, 1, 1) + timedelta(days=rng.randrange(80*365))
        parts = (f"{d.day:02}", f"{d.month:02}", str(d.year))
        return rng.choice("-./").join(parts if rng.randrange(2) else reversed(parts)), None
    if role == "amount":
        whole = str(rng.randint(1000, 9999999))
        left = whole[:-3]
        local = (left[:-2] + "," if len(left) > 2 else "") + left[-2:] + "," + whole[-3:]
        number = rng.choice((whole, local, f"{int(whole):,}"))
        return rng.choice(("", "৳")) + number + f".{rng.randrange(100):02d}", None
    check(role == "reference", "Unknown numeric role")
    part = "".join(rng.choices(ASCII, k=rng.randint(2, 4)))
    sequence = "".join(rng.choices(ASCII, k=rng.randint(4, 8)))
    return "#" + part + rng.choice(("-", "/", "")) + sequence, None


def switches(rng, pattern, n, pivot=None):
    """Indices count digits only. A forced pivot straddles two adjacent scripts."""
    if pattern == "isolated":
        return (rng.randrange(n) if pivot is None else pivot,)
    if pattern == "alternating":
        return tuple(range(1, n, 2))
    if pattern == "switch":
        start = rng.randint(1, n-1) if pivot is None else pivot
        return tuple(range(start, n))
    check(pattern == "block", "Unknown script pattern")
    start = rng.randint(1, n-3) if pivot is None else pivot
    return tuple(range(start, rng.randint(start+2, n-1)))


@dataclass(frozen=True)
class Example:
    role: str
    face: str
    size: int
    pattern: str
    surface: str
    change: tuple

    def labels(self, orientation):
        """Two paired words, one per arm. Reversing orientation complements every digit."""
        homogeneous, mixed = [], []
        j = 0
        for c in self.surface:
            if c in ASCII:
                other = vocab.BN_DIGITS[int(c)]
                homogeneous.append(other if orientation else c)
                mixed.append(other if bool(orientation) != (j in self.change) else c)
                j += 1
            else:
                homogeneous.append(c)
                mixed.append(c)
        return "".join(homogeneous), "".join(mixed)


def plans(denied, prior, smoke=False):
    """Keep the same shuffled occurrence order for both arms, never reserving evaluation values."""
    rng = random.Random(VERSION + ("/smoke" if smoke else "/full"))
    used, items = set(), []
    for role in ROLES:
        cells = list(product(sy.FONTS, render.SIZES, PATTERNS)) * (1 if smoke else 16)
        rng.shuffle(cells)
        for serial, (face, size, pattern) in enumerate(cells):
            for _ in range(512):
                surface, pivot = candidate(rng, role, serial)
                value = key(surface)
                if not train_bucket(value) or value in prior or value in used:
                    continue
                change = switches(rng, pattern, len(digits(surface)), pivot)
                plan = Example(role, face, size, pattern, surface, change)
                labels = (*plan.labels(0), *plan.labels(1))
                check(len(set(labels)) == 4 and all(0 < len(t) <= 20 and t == vocab.nfc(t)
                      and set(t) <= set(SYMBOLS) and key(t) == value for t in labels), "Unpaired spelling")
                if any(sy.checksum(v) in denied for t in labels
                       for v in (t, t.strip(vocab.PUNCT), "".join(c for c in t if c.isdecimal()))):
                    continue
                used.add(value)
                items.extend(((plan, 0), (plan, 1)))
                break
            else:
                raise ValueError("Cannot draw a fresh train value")
    rng.shuffle(items)
    check(len(used)*2 == len(items) == (1536 if smoke else 24576), "Wrong training count")
    return items


def draw(plan, orientation, index):
    """A shared font origin, baseline, paper and canvas for both natural word shapes."""
    rng = random.Random(f"{VERSION}/drawing/{index}")
    left, right = rng.randint(10, 26), rng.randint(10, 26)
    top, bottom = rng.randint(8, 17), rng.randint(8, 17)
    tone = rng.randint(8, 94)
    font = sy.font(plan.face, plan.size)
    shapes = []
    for text in plan.labels(orientation):
        coverage, offset = font.getmask2(text, mode="L", anchor="ls", language="bn")
        mask = Image.frombytes("L", coverage.size, bytes(coverage))
        box = mask.getbbox()
        check(box and mask.getextrema()[1] >= 128, "Missing numeral ink")
        shapes.append((text, mask.crop(box), offset[0] + box[0], offset[1] + box[1]))
    x0 = min(x for _, _, x, _ in shapes)
    y0 = min(y for _, _, _, y in shapes)
    w = left + max(x + m.width for _, m, x, _ in shapes) - x0 + right
    h = top + max(y + m.height for _, m, _, y in shapes) - y0 + bottom
    check(w <= 1440 and h <= 108, "Oversized number")
    bg, style = render.background((w, h), "train", index)
    for text, mask, x, y in shapes:
        image = bg.copy()
        x, y = x + left - x0, y + top - y0
        image.paste(tone, (x, y, x+mask.width, y+mask.height), mask)
        delta = ImageChops.difference(image, bg)
        box = delta.getbbox()
        check(box and box[0] >= left and box[1] >= top and box[2] <= w-right and box[3] <= h-bottom
              and delta.getextrema()[1] >= 80, "Clipped or faint word")
        yield image, dict(text=text, box=list(box)), style


def observe(image, word):
    """Apply the existing word extraction path, with the trainer's maximum shrink."""
    line = ink.Line.observe(np.asarray(image))
    flags = line.targets([word])
    boxes = line.regions(flags)
    check(len(boxes) == 1 and not any(flags), "Unexpected positive boundary")
    pixels, frames = line.word(boxes[0])
    label = word["text"]
    needed = len(label) + sum(a == b for a, b in zip(label, label[1:]))
    slack = math.ceil(frames / 1.12) - needed
    check(slack >= 0 and pixels.any(), "Insufficient CTC frames or ink")
    return pixels, frames, slack


def lines(values):
    return "".join(x + "\n" for x in values).encode()


def save(path, raw):
    sy.write(path, raw)
    return sha256(raw).hexdigest()


def collect(folder, plan, orientation, arm_index, payload, stats, seen):
    image, word, style = payload
    text = word["text"]
    check(text == plan.labels(orientation)[arm_index], "Altered script assignment")
    pixels, steps, slack = observe(image, word)
    data = BytesIO()
    image.save(data, format="PNG")
    raw = data.getvalue()
    key = sha256(raw).hexdigest()
    checks = (key, (image.size, sha256(image.tobytes()).digest()), sha256(pixels.tobytes()).digest())
    for pool, entry in zip(seen, checks, strict=True):
        check(entry not in pool, "Duplicate PNG, raster or normalized crop")
        pool.add(entry)
    row = dict(id=key, img=key+".png", image_sha256=key, width=image.width, height=image.height)
    sy.write(folder / "inputs" / row["img"], raw)
    stats["blind"].append(render.encode(row))
    stats["refs"].append(render.encode(dict(row, blank=False, label=text, words=[word])))
    stats["images"].append(key)
    stats["labels"].append(sy.checksum(text))
    for name, cell in (("faces", plan.face), ("roles", plan.role), ("sizes", plan.size),
                       ("papers", style), ("frames", steps)):
        stats[name][cell] += 1
    stats["characters"].update(text)
    stats["min_slack"] = min(stats["min_slack"], slack)
    sequence = "".join(c for c in text if c.isdecimal())
    stats["counts"].update(leading_zero_words=int(sequence[0] in "০0"),
                           repeated_values=int(any(int(a) == int(b) for a, b in zip(sequence, sequence[1:]))),
                           punctuated_words=int(not text.isdecimal()),
                           mixed_words=int(len({c.isascii() for c in sequence}) == 2))


def finish(folder, stats):
    count = len(stats["refs"])
    check(len(set(stats["images"])) == len(set(stats["labels"])) == count, "Repeated training label")
    manifest = save(folder / "manifest.jsonl", lines(stats["refs"]))
    blind = save(folder / "inputs/manifest.jsonl", lines(stats["blind"]))
    labels = save(folder / "labels.sha256", lines(sorted(stats["labels"])))
    images = save(folder / "images.sha256", lines(sorted(stats["images"])))
    characters = stats["characters"]
    check(all(characters[a] == characters[b] > 0 for a, b in zip(ASCII, vocab.BN_DIGITS, strict=True)),
          "Unequal digit exposure")
    return dict(images=count, words=count, unique_words=count, unique_labels=count, lengths={1: count},
                manifest_sha256=manifest, inputs_sha256=blind, labels_sha256=labels, images_sha256=images,
                min_ctc_slack=stats["min_slack"], **stats["counts"],
                **{k: stats[k] for k in ("characters", "faces", "roles", "sizes", "papers", "frames")})


def prepare(destination, exclusions, prior_values, smoke=False):
    parent = destination.parent
    check(not destination.is_symlink() and not destination.exists() and parent.is_dir()
          and parent.stat().st_uid == os.getuid() and not (parent.stat().st_mode & 0o077)
          and not any((p / ".git").exists() for p in destination.resolve().parents),
          "Use a fresh output under owner-only storage outside Git")
    check(features.check("raqm") and set(SYMBOLS) <= set(vocab.ALPHABET), "Expected RAQM and original alphabet")
    words, _ = sy.exclusions([exclusions / "words.sha256"], GUARDS["words"])
    images, _ = sy.exclusions([exclusions / "images.sha256"], GUARDS["images"])
    prior, _ = sy.exclusions([prior_values], GUARDS["values"])
    check((len(words), len(images), len(prior)) == (38323, 35968, 25701), "Unexpected guard sizes")
    shapers = {face: sy.Shaper(face) for face in sy.FONTS}
    for shaper in shapers.values():
        check(len({shaper.glyphs(c) for c in SYMBOLS}) == len(SYMBOLS), "Indistinguishable typeface symbols")
    order = plans(words, prior, smoke)
    fingerprints = [key(plan.surface) for plan, _ in order]
    check(set(Counter(fingerprints).values()) == {2}, "Lost a complementary rendering")
    destination.mkdir(mode=0o700)
    common = dict(version=VERSION, smoke=smoke, guards=GUARDS, values=len(set(fingerprints)),
                  values_sha256=save(destination / "values.sha256", lines(sorted(set(fingerprints)))),
                  order_sha256=sha256(lines(fingerprints)).hexdigest())
    stats = []
    for arm in ARMS:
        folder = destination / arm / "train"
        folder.parent.mkdir(mode=0o700)
        folder.mkdir(mode=0o700)
        (folder / "inputs").mkdir(mode=0o700)
        stats.append(dict(blind=[], refs=[], images=[], labels=[], min_slack=64,
                          **{k: Counter() for k in ("counts", "characters", "frames", "faces", "sizes",
                                                    "roles", "papers")}))
    seen = images, set(), set()
    for index, (plan, direction) in enumerate(order):
        for i, payload in enumerate(draw(plan, direction, index)):
            shapers[plan.face].glyphs(payload[1]["text"])
            collect(destination / ARMS[i] / "train", plan, direction, i, payload, stats[i], seen)
    check(all(stats[0][k] == stats[1][k] for k in ("characters", "faces", "sizes", "roles", "papers"))
          and stats[0]["counts"]["mixed_words"] == 0 and stats[1]["counts"]["mixed_words"] == len(order),
          "Unbalanced treatment")
    scripts = [Path(p) for p in (__file__, ink.__file__, sy.__file__, render.__file__, vocab.__file__)]
    arms = {}
    for arm, counters in zip(ARMS, stats, strict=True):
        split = finish(destination / arm / "train", counters)
        check(split["images"] == len(order), "Incomplete arm")
        summary = dict(**common, arm=arm, alphabet=vocab.ALPHABET, splits=dict(train=split),
                       scripts={p.name: render.digest(p) for p in scripts},
                       fonts={p.name: h for p, h in sy.FONTS.values()},
                       python=sys.version.split()[0], pillow=render.pillow_version, numpy=np.__version__,
                       harfbuzz=shapers["Sans"].hb.VERSION_STRING, raqm=features.version("raqm"),
                       freetype=features.version("freetype2"))
        pin = save(destination / arm / "summary.json", lines([render.encode(summary)]))
        arms[arm] = dict(summary_sha256=pin, manifest_sha256=split["manifest_sha256"],
                         inputs_sha256=split["inputs_sha256"])
    return save(destination / "summary.json", lines([render.encode(dict(**common, arms=arms))]))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--prior-values", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    print(prepare(**vars(parser.parse_args())))
