"""Training-only paired printed numbers and single-letter edits. No OCR or prior examples."""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from random import Random
from string import ascii_letters, digits
import os
import sys

import numpy as np
from PIL import Image, ImageChops, ImageFont, features

import ink
import numeral_train as numeral
import render
import syllables as sy
import vocabulary as vocab

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import print_tracking_keys as tracking

VERSION = "printed-alpha-1"
PINS = "f6dce511eb44b690318cd3f79e93593e9c66f0f82c0a2b5d1986976374724f19"
COUNT = 12288
ARMS = ("number", "alpha")
ROLES = ("start", "interior", "end")
SCRIPTS = ("ascii", "bengali", "alternating", "block")
ALPHABET = vocab.ALPHABET.replace(" ", "")
SYMBOLS = digits + vocab.BN_DIGITS + ascii_letters
LOOKUP = {c: i + 1 for i, c in enumerate(ALPHABET)}
SCHEMA = {"word_images": (np.uint8, (32, 256)), "targets": (np.int32, (24,)),
          "frames": (np.int64, ()), "sizes": (np.int64, ())}
check, key = sy.require, sy.checksum


@dataclass(frozen=True)
class Task:
    face: str
    size: int
    script: str
    role: str
    n: int
    index: int
    letter: str
    leading: bool
    repeat: bool
    bengali_first: bool
    block: int

    def labels(self, raw):
        def bengali(i):
            if self.script in SCRIPTS[:2]:
                return self.script == "bengali"
            switch = bool(i % 2) if self.script == "alternating" else i >= self.block
            return self.bengali_first != switch
        number = "".join(vocab.BN_DIGITS[int(c)] if bengali(i) else c for i, c in enumerate(raw))
        return number, number[:self.index] + self.letter + number[self.index+1:]


def schedule():
    """Independent shuffles within 384 cells. Each cell gets 32 distinct letters."""
    rng = Random(VERSION + "/design")
    letters = list(ascii_letters)
    rng.shuffle(letters)
    tasks = []
    for script, role, face, size in product(SCRIPTS, ROLES, sy.FONTS, render.SIZES):
        positions = range(len(tasks), len(tasks)+32)
        lengths = [7 + i % 5 for i in positions]
        chars = [letters[i % len(letters)] for i in positions]
        orientation = [True, False] * 16
        for values in (lengths, chars, orientation):
            rng.shuffle(values)
        leading = rng.sample([i for i, n in enumerate(lengths) if n >= 8], 0 if role == "start" else 12)
        repeat = rng.sample([i for i in range(32) if i not in leading], 8)
        for i, n in enumerate(lengths):
            j = {"start": 0, "end": n-1, "interior": rng.randrange(1, n-1)}[role]
            block = rng.randint(2, n-2) if script == "block" else 0
            tasks.append(Task(face, size, script, role, n, j, chars[i], i in leading, i in repeat,
                              orientation[i] if script in SCRIPTS[2:] else script == "bengali", block))
    rng.shuffle(tasks)
    check(len(tasks) == COUNT and sorted(Counter(t.letter for t in tasks).values()) == [236]*36+[237]*16
          and sorted(Counter(t.n for t in tasks).values()) == [2457]*2+[2458]*3, "Design imbalance")
    return tasks


def values(text):
    s = numeral.digits(text)
    check(s, "Missing numeric key")
    return {key(s), key(s.lstrip("0") or "0")}


def reserved(h):
    return 64 <= int(h[:2], 16) <= 95


def allowed(text, pool):
    """Check both the full spelling and its ordered digit subsequence against opaque inventories."""
    pure = "".join(c for c in text if c.isdecimal())
    variants = tracking.cw.variants(text) | tracking.cw.variants(pure)
    return (tracking.spacing.family(text) not in pool["families"] and
            all(key(v) not in pool["words"] and key(v) not in pool["labels"] for v in variants))


def draw_code(task, pool, used, rng):
    """Rejection sample without reallocating the face, size, letter, length or edit."""
    j, n = task.index, task.n
    repeats = [i for i in range(1, n-1) if j not in (i, i+1)]
    lo, hi = 10**(n-1-task.leading), 10**(n-task.leading)
    for _ in range(100000):
        s = ("0" if task.leading else "") + str(rng.randrange(lo, hi))
        if task.repeat:
            p = rng.choice(repeats)
            s = s[:p+1] + s[p] + s[p+2:]
        if not reserved(key(s)) or (task.leading and not reserved(key(s[1:]))):
            continue
        short = s[:j] + s[j+1:]
        if short[int(task.leading)] == "0" or not reserved(key(short)) or (
                task.leading and not reserved(key(short[1:]))):
            continue
        labels = task.labels(s)
        a, b = map(values, labels)
        ks = a | b
        if (a & b or ks & used or ks & pool["values"]
                or not all(allowed(text, pool) for text in labels)):
            continue
        check(all(reserved(h) for h in ks) and len(ks) == 2 + 2*task.leading, "Wrong training band")
        used.update(ks)
        return labels
    raise ValueError("Insufficient disjoint training values")


def plans(tasks, pool):
    used = set()
    rng = Random(VERSION + "/codes")
    return [(task, draw_code(task, pool, used, rng)) for task in tasks]


# Noto Bengali supplies both sets of digits but no Latin letters.
LATIN = {
    "Sans": render.FONTS["en", "Sans"],
    "Serif": render.FONTS["en", "Serif"],
    "Sans-Bold": (render.SYSTEM / "NotoSans-Bold.ttf",
                  "e83493c945848ecd4a9ad0f6d19164541a0d3e23a9c952304a00a46e00272ac5"),
    "Serif-Bold": (render.SYSTEM / "NotoSerif-Bold.ttf",
                   "0af0ff2be8f84910fb21ec5fe1b6b7395e3073250502a334baf6ca2f860c88fe"),
}


def preflight():
    check(features.check("raqm") and set(SYMBOLS) <= set(ALPHABET), "Missing RAQM or alphabet")
    for face, (path, h) in LATIN.items():
        shaper = sy.Shaper(face)
        check(len({shaper.glyphs(d) for d in digits + vocab.BN_DIGITS}) == 20, "Indistinct digit forms")
        check(render.digest(path) == h, "Changed Noto Latin file")
        hb = shaper.hb
        font = hb.font_create(hb.face_create(hb.blob_create_from_file_or_fail(str(path)), 0))
        hb.ot_font_set_funcs(font)
        glyphs = {hb.font_get_nominal_glyph(font, ord(c))[1] for c in ascii_letters}
        check(0 not in glyphs and len(glyphs) == 52, "Missing or indistinct letter forms")
    return hb.VERSION_STRING


@lru_cache(maxsize=32)
def latin_font(face, size):
    return ImageFont.truetype(str(LATIN[face][0]), size, layout_engine=ImageFont.Layout.RAQM)


@lru_cache(maxsize=4096)
def glyph(face, size, c):
    """Tight mask, baseline offset and origin within a non-overlapping advance cell."""
    font, lang = (latin_font(face, size), "en") if c in ascii_letters else (sy.font(face, size), "bn")
    data, (x, y) = font.getmask2(c, mode="L", anchor="ls", language=lang)
    mask = Image.frombytes("L", data.size, bytes(data))
    box = mask.getbbox()
    check(box and mask.getextrema()[1] >= 128, "Faint or missing glyph")
    left = min(0, x + box[0])
    right = max(round(font.getlength(c, language=lang)), x + box[2])
    return mask.crop(box), x+box[0]-left, y+box[1], right-left


def draw(task, labels, index):
    """Composite the unchanged ink once, then insert either glyph into the reserved cell."""
    number, alpha = labels
    check(number.isdecimal() and task.labels(numeral.digits(number)) == labels and len(number) == task.n,
          "Changed pair spelling")
    rng = Random(f"{VERSION}/drawing/{index}")
    left, right = rng.randint(10, 26), rng.randint(10, 26)
    top, bottom = rng.randint(8, 17), rng.randint(8, 17)
    tone = rng.randint(8, 94)
    parts = [glyph(task.face, task.size, c) for c in number+alpha[task.index]]
    widths = [g[-1] for g in parts[:-1]]
    widths[task.index] = max(widths[task.index], parts[-1][-1])
    baseline = top - min(y for _, _, y, _ in parts)
    w = left + sum(widths) + right
    h = baseline + max(mask.height + y for mask, _, y, _ in parts) + bottom
    check(w <= 1440 and h <= 108, "Oversized training field")
    bg, style = render.background((w, h), "train", index)
    common = bg.copy()

    def paste(image, i, shape):
        mask, dx, dy, width = shape
        x = left + sum(widths[:i]) + (widths[i]-width)//2 + dx
        y = baseline + dy
        image.paste(tone, (x, y, x+mask.width, y+mask.height), mask)

    for i in range(task.n):
        if i != task.index:
            paste(common, i, parts[i])
    begin = left + sum(widths[:task.index])
    end = begin + widths[task.index]
    results = []
    for label, shape in zip(labels, (parts[task.index], parts[-1]), strict=True):
        image = common.copy()
        paste(image, task.index, shape)
        delta = ImageChops.difference(image, bg)
        box = delta.getbbox()
        check(box and left <= box[0] < box[2] <= w-right and top <= box[1] < box[3] <= h-bottom
              and delta.getextrema()[1] >= 80, "Clipped or faint field")
        results.append((image, dict(text=label, box=list(box))))
    diff = ImageChops.difference(results[0][0], results[1][0]).getbbox()
    check(diff and begin <= diff[0] < diff[2] <= end, "Unmatched pixels outside the edit slot")
    return results, dict(paper=style, width=w, height=h, baseline=baseline, tone=tone, slot=[begin, end])


def allocate(count):
    return {f"{arm}.{k}": np.zeros((count, *shape), dtype)
            for arm in ARMS for k, (dtype, shape) in SCHEMA.items()}


def collect(arrays, arm, index, payload, guard):
    image, word = payload
    label = word["text"]
    crop, frames, slack = numeral.observe(image, word)
    out = BytesIO()
    image.save(out, format="PNG")
    raw = dict(images=sha256(out.getvalue()).hexdigest(), labels=key(label),
               families=tracking.spacing.family(label), rasters=sha256(image.tobytes()).hexdigest(),
               crops=sha256(crop.tobytes()).hexdigest())
    for field, h in raw.items():
        check(h not in guard[field], "Duplicate or excluded " + field)
        guard[field].add(h)
    arrays[arm+".word_images"][index] = crop
    arrays[arm+".targets"][index, :len(label)] = [LOOKUP[c] for c in label]
    arrays[arm+".frames"][index] = frames
    arrays[arm+".sizes"][index] = len(label)
    return dict(label=label, values=sorted(values(label)), box=word["box"], frames=frames, slack=slack,
                **{k+"_sha256": h for k, h in raw.items()})


def save_array(path, array):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        np.save(f, array, allow_pickle=False)
    stored = np.load(path, mmap_mode="r", allow_pickle=False)
    check(stored.dtype == array.dtype and stored.flags.c_contiguous and np.array_equal(stored, array),
          "Changed tensor on reload")
    return render.digest(path)


def export(destination, items, excluded):
    """Keep text and per-field metadata in the private ledger alone."""
    arrays = allocate(len(items))
    seen = {k: set() for k in ("images", "labels", "families", "rasters", "crops", "values")}
    groups = ("faces", "sizes", "scripts", "positions", "letters", "lengths", "paper", "slot_digits")
    totals = {k: Counter() for k in (*groups, "pairs")}
    stats = {arm: Counter() for arm in ARMS}
    order = []
    with (destination/"pairs.jsonl").open("xb") as log:
        for index, (task, labels) in enumerate(items):
            payloads, layout = draw(task, labels, index)
            fields = (task.face, task.size, task.script, task.role, task.letter, task.n,
                      layout["paper"], labels[0][task.index])
            for k, value in zip(groups, fields, strict=True):
                totals[k][value] += 1
            row = dict(index=index, task=vars(task), **layout)
            for arm, payload in zip(ARMS, payloads, strict=True):
                data = collect(arrays, arm, index, payload, seen)
                row[arm] = data
                keys = set(data["values"])
                check(all(reserved(h) for h in keys) and keys.isdisjoint(seen["values"])
                      and keys.isdisjoint(excluded["values"]) and allowed(data["label"], excluded)
                      and data["images_sha256"] not in excluded["images"], "Blocked field")
                seen["values"].update(keys)
                digits_only = numeral.digits(data["label"])
                count = stats[arm]
                count.update(leading=digits_only.startswith("0"),
                             adjacent_repeat=any(a == b for a, b in zip(digits_only, digits_only[1:])),
                             full_width_frames=data["frames"] == 64, characters=len(data["label"]))
                for k in ("slack", "frames"):
                    count["min_"+k] = min(count.get("min_"+k, 64), data[k])
            totals["pairs"].update(forced_repeat=task.repeat,
                                   different_frames=row["number"]["frames"] != row["alpha"]["frames"])
            order.append(key(row["number"]["labels_sha256"] + row["alpha"]["labels_sha256"]))
            log.write(numeral.lines([render.encode(row)]))
    check(len(seen["values"]) == 2*len(items) + 2*sum(t.leading for t, _ in items)
          and all(len(v) == 2*len(items) for k, v in seen.items() if k != "values"), "Incomplete labels")
    files = {"pairs.jsonl": render.digest(destination/"pairs.jsonl")}
    for k in ("values", "labels", "families", "images"):
        name = k+".sha256"
        files[name] = numeral.save(destination/name, numeral.lines(sorted(seen[k])))
    for column, data in arrays.items():
        name = column+".npy"
        files[name] = save_array(destination/name, data)
    return dict(count=len(items), files=files, order_sha256=sha256(numeral.lines(order)).hexdigest(),
                unique={k: len(v) for k, v in seen.items()}, counts=totals, arms=stats)


def prepare(destination, lab):
    parent = destination.parent
    check(not destination.is_symlink() and not destination.exists() and parent.is_dir()
          and parent.stat().st_uid == os.getuid() and not (parent.stat().st_mode & 0o077)
          and not any((p / ".git").exists() for p in destination.resolve().parents),
          "Expected a fresh private destination outside Git")
    hb = preflight()
    check(key(render.encode(tracking.PINS)) == PINS, "Unexpected exclusion inventory")
    pool = tracking.guards(lab)
    items = plans(schedule(), pool)
    destination.mkdir(mode=0o700)
    result = export(destination, items, pool)
    check(result["count"] == COUNT and result["unique"]["values"] == 30720
          and result["counts"]["pairs"]["forced_repeat"] == 3072
          and all(stats["leading"] == 3072 for stats in result["arms"].values()), "Changed schedule")
    sources = [Path(__file__), *(Path(m.__file__) for m in (tracking, tracking.cw, tracking.spacing,
               tracking.boundary, sy, numeral, render, vocab, ink))]
    summary = dict(version=VERSION, alphabet=ALPHABET, **result, exclusions_sha256=PINS,
                   guards={k: len(v) for k, v in pool.items()}, scripts={p.name: render.digest(p) for p in sources},
                   fonts={p.name: h for p, h in (*sy.FONTS.values(), *LATIN.values())},
                   python=sys.version.split()[0], numpy=np.__version__, pillow=render.pillow_version,
                   raqm=features.version("raqm"), freetype=features.version("freetype2"), harfbuzz=hb)
    return numeral.save(destination/"summary.json", numeral.lines([render.encode(summary)]))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--lab", type=Path, required=True)
    print(prepare(**vars(parser.parse_args())))
