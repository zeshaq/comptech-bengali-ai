"""Pair every nonblank handwritten training row with one non-target field. CPU only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import string
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageFont, __version__ as pillow, features

import render as r

VERSION = "hand-distractors-v1"
RENDER = "0eff957a34a7008656d47ca92f45203352be20c43269bb4748d334bf70eae74b"
POSITIVE = "dc2918f1b32d809cc57ae445823f5dd3d51626e5a6a0592d82003301d0f48a3a"
SOURCES = "d7cad7f4ff2196e54548ab34410cb5d9da123275f4c627ad209ffde710153c92"
MASKS = "2bcaf63912bd9b4865cbdd8bdd8e647cdb059304fcaee8612c249febdbe4ab98"
LICENSE = Path("/usr/share/doc/fonts-noto-core/copyright")
LICENSE_SHA = "075f91382875da1c4b491f1facf2586f55448705133264d98ce15cab6211b125"
FONTS = {
    "NotoSans-Regular": "89c3c497f618fdaa0b2d1e98fef93582f28c71debd2c4a8cdf41f190ced2909d",
    "NotoSans-Bold": "e83493c945848ecd4a9ad0f6d19164541a0d3e23a9c952304a00a46e00272ac5",
    "NotoSerif-Regular": "9d7583b7dc9e812afd32a14280c5cac3160012efe50c8d08938f4fea266ff67f",
    "NotoSerif-Bold": "0af0ff2be8f84910fb21ec5fe1b6b7395e3073250502a334baf6ca2f860c88fe",
}
CREDIT = ("BPS2025 v3 by Md Monir Ahammod Bin Atique, https://data.mendeley.com/datasets/mt6jfkxprj/3 "
          "under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Extracted handwritten letter "
          "masks and rescaled them onto synthetic paper matching the training numerals. "
          "Noto Sans and Serif by Google, SIL Open Font License 1.1.")
PRINT = {"ascii": string.digits, "latin": string.ascii_letters, "symbol": "+=<>$£¥×÷±©®"}
CYCLE = ("hand", "ascii", "hand", "latin", "hand", "ascii", "hand", "symbol")
COUNTS = {"hand": 31472, "ascii": 15736, "latin": 7868, "symbol": 7868}
N = sum(COUNTS.values())
check = r.check


def letter_names(raw, sheets):
    """Filter publisher filenames by sheet before touching a JPEG or following any link."""
    rows = []
    check(not raw.is_symlink() and raw.resolve() == raw.absolute(), "Unexpected source path")
    for split in ("train", "validation", "test"):
        for cls in range(47):  # Independent vowels and consonants, through khanda ta.
            folder = raw / split / f"{cls:02d}"
            check(not folder.parent.is_symlink() and not folder.is_symlink(), "Unexpected class folder")
            for leaf in os.listdir(folder):
                match = re.match(r"img([0-9]+)", leaf)
                if not match or int(match[1]) not in sheets:
                    continue
                p = folder / leaf
                stamp = re.fullmatch(r"img([0-9]+)_cropped_([0-9]+)(?:\([0-9]+\))?\.jpg", leaf)
                check(stamp and int(stamp[2]) == cls and not p.is_symlink() and p.is_file(),
                      "Unknown training letter filename")
                rows.append(dict(sheet=int(stamp[1]), cls=cls, path=p.relative_to(raw).as_posix(),
                                 sha256=r.digest(p)))
    return sorted(rows, key=lambda row: (row["sheet"], row["cls"], row["path"]))


def distinct(rows, numeral_hashes):
    """Keep a single copy per sheet/class. Reject conflicting bytes or ambiguous labels."""
    unique, seen = {}, set(numeral_hashes)
    for row in rows:
        key = row["sheet"], row["cls"]
        h = row["sha256"]
        if key in unique:
            check(unique[key]["sha256"] == h, "Conflicting source key")
        else:
            check(h not in seen, "Ambiguous glyph")
            seen.add(h)
            unique[key] = row
    return unique


def letter_pool(raw, sheets, digits, numeral_sources):
    # inventory() has already imported and verified the training renderer.
    import build_bps_lines as builder

    check(r.digest(Path(builder.__file__)) == r.CODE["v2/build_bps_lines.py"], "Changed extractor")
    rows = letter_names(raw, sheets)
    sources = r.hand.encode(rows)
    check(sha256(sources).hexdigest() == SOURCES and len(rows) == 13212, "Changed letter inventory")
    keys = distinct(rows, (json.loads(row)["sha256"] for row in numeral_sources.splitlines()))
    check(len(keys) == 13206, "Unexpected number of distinct source keys")
    seen = {(m.shape, sha256(m).hexdigest()) for group in digits.values() for m in group.values()}
    ledger, letters = [], defaultdict(dict)
    for (sheet, cls), source in sorted(keys.items()):
        path = raw / source["path"]
        check(r.digest(path) == source["sha256"], "Changed source JPEG")
        alpha = builder.glyph(str(path))
        entry = dict(sheet=sheet, cls=cls, mask_size=None, mask_sha256=None)
        ledger.append(entry)
        if alpha is None:
            continue
        check(alpha.ndim == 2 and np.isfinite(alpha).all() and 0 <= alpha.min() <= alpha.max() <= 1
              and np.count_nonzero(alpha) >= 30, "Invalid letter opacity")
        m = np.rint(255 * alpha).astype(np.uint8)
        check(m[0].any() and m[-1].any() and m[:, 0].any() and m[:, -1].any(), "Loose letter mask")
        h = sha256(m).hexdigest()
        check((m.shape, h) not in seen, "Repeated letter or numeral mask")
        seen.add((m.shape, h))
        entry.update(mask_size=[m.shape[1], m.shape[0]], mask_sha256=h)
        letters[sheet][cls] = m
    masks = r.hand.encode(ledger)
    check(sha256(masks).hexdigest() == MASKS and letters.keys() == sheets
          and sum(map(len, letters.values())) == 12773 and min(map(len, letters.values())) >= 33,
          "Changed letter extraction")
    return letters, sources, masks


def fonts():
    check(r.digest(LICENSE) == LICENSE_SHA and features.check("raqm"), "Unknown Noto installation")
    banks = {}
    for face, pin in FONTS.items():
        path = Path("/usr/share/fonts/truetype/noto") / (face+".ttf")
        check(r.digest(path) == pin, "Unreviewed font")
        font = ImageFont.truetype(str(path), 80, layout_engine=ImageFont.Layout.RAQM)
        missing = bytes(font.getmask(chr(0x10ffff), mode="L"))
        for kind, chars in PRINT.items():
            bank = banks[kind, face] = {}
            for c in chars:
                glyph = font.getmask(c, mode="L")
                im = Image.frombytes("L", glyph.size, bytes(glyph))
                check(bytes(glyph) != missing and im.getbbox() and im.getextrema()[1] > 128,
                      "Missing or faint printed glyph")
                bank[c] = np.asarray(im.crop(im.getbbox()))
    return banks


def schedule(order):
    """Use a rotated block of eight types per sheet and length, ignoring blank fields."""
    sheets = sorted({s for s, _, _ in order})
    random.Random(VERSION).shuffle(sheets)
    rank = {sheet: j for j, sheet in enumerate(sheets)}
    seen = Counter()
    for i, (sheet, word, style) in enumerate(order):
        n = len(word)
        if n:
            offset = rank[sheet]*(r.PER_LENGTH[n]//8) + seen[sheet, n, style] + style + n
            seen[sheet, n, style] += 1
            yield i, CYCLE[offset % 8]


def fitted(mask, shape):
    """Preserve aspect inside the source-sized slot so render() draws the same paper."""
    h, w = shape
    mh, mw = mask.shape
    ratio = min(h/mh, w/mw)
    a, b = max(1, round(mw*ratio)), max(1, round(mh*ratio))
    x, y = (w-a)//2, (h-b)//2
    result = np.zeros(shape, dtype=np.uint8)
    result[y:y+b, x:x+a] = cv2.resize(mask, (a, b), interpolation=cv2.INTER_AREA)
    return result


def visible(mask, boxes, spec):
    """Check the identical resize and a conservative, zero-padded blur for one symbol."""
    for x, y, u, v in boxes:
        piece = cv2.resize(mask, (u-x, v-y), interpolation=cv2.INTER_AREA)
        if np.count_nonzero(piece >= 64) < 12:
            return False
    if spec["blur"]:
        piece = cv2.GaussianBlur(piece, (5, 5), spec["blur"], borderType=cv2.BORDER_CONSTANT)
    return np.count_nonzero(cv2.LUT(piece, r.DENSITY[spec["contrast"]]) >= 12) >= 12


def substitutes(originals, spec, bank, use, rng):
    """Prioritize comparable aspect and less-used choices. Keep every slot distinct."""
    chosen, masks = [], []
    for orig, boxes in zip(originals, spec["boxes"], strict=True):
        h, w = orig.shape
        quality = {}
        for key, m in bank.items():
            if key in chosen:
                continue
            a, b = m.shape
            q = min(w*a, h*b)/max(w*a, h*b)
            quality[key] = q
        check(quality, "Too few distinct glyphs")
        # Spread uses across geometrically comparable alternatives. Rare shapes stay eligible.
        cut = min(.70, .9*max(quality.values()))
        ranking = sorted(quality, key=lambda k: (quality[k] < cut, use[k]+rng.random()-quality[k]))
        for k in ranking:
            candidate = fitted(bank[k], orig.shape)
            if visible(candidate, boxes, spec):
                masks.append(candidate)
                chosen.append(k)
                use[k] += 1
                break
        else:
            raise ValueError("No visible substitute")
    return masks, chosen


def matched(originals, style, index, expected, bank, use):
    _, positive, spec = r.render(originals, style, index)
    check(np.array_equal(positive, expected), "Positive replay mismatch")
    masks, keys = substitutes(originals, spec, bank, use, random.Random(f"{VERSION}/slot/{index}"))
    _, image, layout = r.render(masks, style, index)
    check(layout == dict(spec, min_visible=layout["min_visible"]), "Unpaired layout or paper")
    delta = cv2.absdiff(image, positive)
    for _, (x, y, u, v) in spec["boxes"]:
        check(delta[y:v, x:u].any(), "Unchanged numeral slot")
    for _, (x, y, u, v) in spec["boxes"]:
        delta[y-2:v+2, x-2:u+2] = 0  # 5 x 5 blur footprint.
    check(not delta.any(), "Unpaired background")
    return image, keys, layout


def load_positive(folder, order):
    manifest = folder / "hashes.json"
    check(not folder.is_symlink() and not manifest.is_symlink() and r.digest(manifest) == POSITIVE,
          "Unreviewed training arrays")
    pins = json.loads(manifest.read_bytes())["sha256"]

    def array(name):
        path = folder / (name+".npy")
        check(path.is_file() and not path.is_symlink() and r.digest(path) == pins[path.name],
              "Changed training array")
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        dtype, tail = r.SHAPES[name]
        check(data.shape == (r.N, *tail) and data.dtype.str == dtype and data.flags.c_contiguous,
              "Changed training layout")
        return data

    length, targets = array("lengths"), array("targets")
    r.validate_targets(targets, length)
    expected = np.array([[d+1 for d in word] + [0]*(6-len(word)) for _, word, _ in order], dtype="<i4")
    check(np.array_equal(targets, expected), "Changed training order or target")
    return array("varied"), np.flatnonzero(length).astype("<u4")


def generate(out, stage, order, varied, indices, letters, digits, banks, verify):
    plan = list(schedule(order))
    check([i for i, _ in plan] == indices.tolist() and Counter(k for _, k in plan) == COUNTS,
          "Unpaired positive indices")
    positives = {sha256(row).digest() for row in varied}
    seen, usage, counts, symbols = set(), defaultdict(Counter), Counter(), Counter()
    minimum = None
    ledger = stage / "provenance.jsonl"
    with ledger.open("rb" if verify else "xb") as stream:
        for j, (i, kind) in enumerate(plan):
            sheet, word, style = order[i]
            originals = [digits[sheet][d] for d in word]
            if kind == "hand":
                source, bank = sheet, letters[sheet]
            else:
                source = tuple(FONTS)[counts[kind] % len(FONTS)]
                bank = banks[kind, source]
            image, keys, layout = matched(originals, style, i, varied[i], bank, usage[kind, source])
            token = sha256(image).digest()
            check(token not in positives and token not in seen, "Repeated training field")
            seen.add(token)
            counts[kind] += 1
            symbols[kind] += len(keys)
            value = layout["min_visible"]
            minimum = value if minimum is None else min(minimum, value)
            row = r.encode(dict(index=j, positive=i, kind=kind, source=source, glyphs=keys,
                                sha256=token.hex(), **layout))
            if verify:
                check(stream.readline() == row and np.array_equal(out[j], image), "Changed pair")
            else:
                stream.write(row)
                out[j] = image
        if verify:
            check(not stream.read(1), "Unexpected trailing provenance")
    support = {}
    for kind in COUNTS:
        uses = [v for (k, _), group in usage.items() if k == kind for v in group.values()]
        support[kind] = dict(fields=counts[kind], symbols=symbols[kind], masks=len(uses),
                             minimum=min(uses), maximum=max(uses))
    return dict(minimum_visible=minimum, unique=len(seen), support=support)


def process(stage, order, varied, indices, letters, digits, banks, sources, masks, verify):
    train = stage / "train"
    path = train / "distractors.npy"
    shape = (N, r.H, r.W)
    if verify:
        check({p.name for p in train.iterdir()} == {path.name, "hashes.json"} and
              {p.name for p in stage.iterdir()} == {"train", "sources.jsonl", "masks.jsonl",
                                                      "summary.json", "provenance.jsonl"},
              "Unexpected stage inventory")
        out = np.load(path, mmap_mode="r", allow_pickle=False)
        check(out.shape == shape and out.dtype.str == "|u1" and out.flags.c_contiguous, "Changed array")
    else:
        train.mkdir(mode=0o700)
        out = np.lib.format.open_memmap(path, dtype="|u1", shape=shape, mode="w+", version=(1, 0))
    r.store(stage/"sources.jsonl", sources, verify)
    r.store(stage/"masks.jsonl", masks, verify)
    stats = generate(out, stage, order, varied, indices, letters, digits, banks, verify)
    if not verify:
        out.flush()
    del out
    manifest = dict(version=VERSION, n=N, sha256={path.name: r.digest(path)},
                    positives=POSITIVE, indices=sha256(indices.tobytes()).hexdigest())
    r.store(train/"hashes.json", r.encode(manifest), verify)
    report = dict(**stats, version=VERSION, credit=CREDIT, train_sha256=r.digest(train/"hashes.json"),
                  labels=r.hand.bps.TRAIN_SHA, sources=SOURCES, masks=MASKS,
                  provenance=r.digest(stage/"provenance.jsonl"), renderer=RENDER,
                  generator=r.digest(Path(__file__)), fonts=FONTS, license=LICENSE_SHA,
                  numpy=np.__version__, opencv=cv2.__version__, python=sys.version.split()[0],
                  pillow=pillow, raqm=features.version("raqm"), freetype=features.version("freetype2"))
    r.store(stage/"summary.json", r.encode(report), verify)
    return report


def private(path):
    check(path.is_dir() and not path.is_symlink() and path.stat().st_uid == os.getuid()
          and not path.stat().st_mode & 0o077, "Expected private directory")


def prepare(training, raw, positives, destination, verify=False):
    private(destination.parent)
    check(not destination.is_symlink() and destination.exists() == verify and
          not any((p/".git").exists() for p in (destination.resolve(), *destination.resolve().parents)),
          "Use a new destination outside Git, or verify an existing stage")
    if verify:
        private(destination)
        private(destination/"train")
        check(all(not p.is_symlink() and p.stat().st_uid == os.getuid() and not p.stat().st_mode & 0o077
                  and (p.is_file() or p == destination/"train") for p in destination.rglob("*")),
              "Unexpected private stage entry")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    check(r.digest(Path(r.__file__)) == RENDER and raw.resolve() == raw.absolute(),
          "Changed renderer or source path")
    digits, numeral_sources, _ = r.inventory(raw, training)
    banks = fonts()
    order = r.plan(digits)
    varied, indices = load_positive(positives, order)
    letters, sources, masks = letter_pool(raw, r.hand.writers(training/"manifest.jsonl"), digits, numeral_sources)
    args = order, varied, indices, letters, digits, banks, sources, masks
    if verify:
        return process(destination, *args, True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/"stage"
        stage.mkdir(mode=0o700)
        summary = process(stage, *args, False)
        check(not destination.exists() and not destination.is_symlink(), "Destination appeared during render")
        stage.rename(destination)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("training", "raw", "positives", "destination"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    print(json.dumps(prepare(**vars(parser.parse_args())), sort_keys=True))
