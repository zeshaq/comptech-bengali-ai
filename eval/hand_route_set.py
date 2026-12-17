"""Matched BPS2025 development fields for the handwritten Bangla digit routing pilot.

Use only the public development sheets. Build locally, transfer inputs/ alone.
See results/HAND-ROUTE-PROTOCOL.md for attribution, scope and pins.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import string
import struct
import sys

HERE = Path(__file__).resolve().parent
DIGITS = "০১২৩৪৫৬৭৮৯"
KINDS = ("hand_letters", "ascii_digits", "latin_letters", "printed_bn", "marks", "blank", "mixed")
VIEWS = ("normal", "faint", "small")
FONTS = {
    "HindSiliguri-Regular.ttf": "45071a7da902a74877f432722f525d00502d61aef71fca4cab3da8a23156c33d",
    "Kalpurush.ttf": "83613a03e53aad8337f2be9fb974409a23c1d99b3b4b494567ba9d156c492b01",
}
SCRIPTS = {
    "eval/bps_fields.py": "6d7bf7c863bed0804e029f7dac594179e4874d179d526e7526d8232d0c5eb8e6",
    "finetune/bps_integrity.py": "7451857de0562b8d4d5fa5d700c120aed5bd503b78550d68143bde2d6bb82853",
    "finetune/v2/build_bps_lines.py": "24f84a4a5f06316812ee315567c3d5aa741ae033c420a4b68bb36ad354c876f5",
}
RAW_LETTERS = "10293fc54fdda384678b522cfba5b872cd67540e491b1b9466060914d7b654be"
INPUTS = "1b1b5b43520551a72e45f41fd66de34310c20679f2ecd26ef1936008b84eab0e"
REFERENCES = "ac343efd00b5e0a854f4b19dc85ac879fb1d7745840e6aa37c2405f819e17f41"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def sources(data):
    import cv2
    import numpy as np

    for rel, expected in SCRIPTS.items():
        check(digest((HERE.parent / rel).read_bytes()) == expected, "Changed BPS source procedure")
    sys.path.insert(0, str(HERE))
    import bps_fields as fields
    from v2.build_bps_lines import glyph

    numbers = fields.sources(data)  # exact development pin and single-component masks
    root = data / "BPS2025/Raw data"
    paths = defaultdict(list)
    inventory = []
    for p in sorted(root.glob("*/*/img*")):
        m = re.fullmatch(r"img([0-9]+)_cropped_([0-9]+)(?:\([0-9]+\))?\.jpg", p.name)
        if not m or int(m[1]) not in fields.SHEETS or int(p.parent.name) not in range(43):
            continue
        key = int(m[1]), int(p.parent.name)
        check(key[1] == int(m[2]) and not p.is_symlink() and p.is_file()
              and p.resolve().is_relative_to(root.resolve()), "Bad development letter path")
        paths[key].append(p)
        inventory.append((*key, digest(p.read_bytes())))
    check(digest(json.dumps(sorted(inventory)).encode()) == RAW_LETTERS, "Changed development letters")
    letters = defaultdict(dict)
    for (sheet, cls), grouped in sorted(paths.items()):
        if len(grouped) != 1:
            continue
        a = glyph(str(grouped[0]))
        if a is None:
            continue
        ink = (a > 0).astype(np.uint8)
        h, w = a.shape
        if (min(h, w) >= 20 and .4 <= w/h <= 1.6 and .09 <= ink.mean() <= .65
                and cv2.connectedComponents(ink)[0] == 2):
            letters[sheet][fields.bps.CH[cls]] = np.rint(a * 255).astype(np.uint8)
    check(set(letters) == fields.SHEETS and sum(map(len, letters.values())) == 1161,
          "Different letter mask inventory")
    return {w: {c: m for c, (m, _) in by_digit.items()} for w, by_digit in numbers.items()}, letters


@lru_cache(maxsize=2)
def font(name):
    from PIL import ImageFont, features

    path = HERE / "fonts" / name
    check(features.check("raqm") and digest(path.read_bytes()) == FONTS[name], "Unexpected font or shaping")
    return ImageFont.truetype(str(path), 108, layout_engine=ImageFont.Layout.RAQM)


@lru_cache(maxsize=256)
def printed(name, char):
    import numpy as np

    mask = font(name).getmask(char, "L", direction="ltr")
    l, t, r, b = mask.getbbox()
    return np.frombuffer(bytes(mask), np.uint8).reshape(mask.size[::-1])[t:b, l:r]


def plan(numbers):
    """Each sheet gets every length twice plus two mixed-control lengths of 2–6."""
    rng = random.Random(5001217)
    sheets = sorted(numbers)
    rng.shuffle(sheets)
    for rank, sheet in enumerate(sheets):
        alphabet = sorted(numbers[sheet])
        reserved = set()
        styles = ["leading", "repeat", "free"] * 4
        rng.shuffle(styles)
        for arm in range(2):
            for pos, kind in enumerate(KINDS):
                length = 2 + (rank + 3*arm) % 5 if kind == "mixed" else 1 + (rank + pos + 3*arm) % 6
                style = styles.pop() if length > 1 else "single"
                for _ in range(100):
                    cells = rng.choices(alphabet, k=length)
                    if style == "leading" and "০" in alphabet:
                        cells[0] = "০"
                    elif length > 1 and cells[0] == "০":
                        cells[0] = rng.choice(alphabet[1:])
                    if style == "repeat":
                        j = rng.randrange(1, length)
                        cells[j] = cells[j-1]
                    if length == 3 and len(set(cells)) == 3:  # the previous BPS short-field triples had three distinct digits
                        cells[-1] = cells[arm]
                    label = "".join(cells)
                    if label not in reserved:
                        break
                check(label not in reserved, "Exhausted numeric choices")
                reserved.add(label)
                yield sheet, label, kind, arm, rank


def shapes(numbers, letters, label, kind, arm, rank, rng):
    """Return two lists of masks in fixed slots. A mixed control replaces one slot."""
    positive = [numbers[c] for c in label]
    keys = sorted(letters)
    name = tuple(FONTS)[arm]
    if kind == "mixed":
        alternate = positive.copy()
        where = (rank + arm) % 3
        j = (0, len(label)-1, rng.randrange(1, len(label)-1) if len(label) > 2 else arm)[where]
        alternate[j] = letters[rng.choice(keys)]
    elif kind == "hand_letters":
        alternate = rng.sample([letters[k] for k in keys], len(label))
    elif kind in ("marks", "blank"):
        alternate = []
    else:
        if kind == "ascii_digits":
            sequence = [str(int(c)) for c in label]
        else:
            alphabet = string.ascii_letters if kind == "latin_letters" else keys
            sequence = rng.sample(list(alphabet), len(label))
        alternate = [printed(name, c) for c in sequence]
    return positive, alternate


def overlays(pair, size, height, anchor, mark):
    """Common per-slot geometry. Never stretch glyphs or clip to the crop."""
    import cv2
    import numpy as np

    h, w = size
    slots = list(zip(*(pair if pair[1] else pair[:1]), strict=True))
    ratios = [max(m.shape[1]/m.shape[0] for m in cell) for cell in slots]
    for z in range(height, 0, -1):
        gap = max(2, round(z / 8))
        widths = [round(r*z) for r in ratios]
        total = sum(widths) + gap*(len(slots)-1)
        if total <= w-16:
            break
    check(z >= 12 and min(widths) > 1, "Insufficient space for a mask")
    x = 8 + round(anchor[0]*(w-total-16))
    y = 8 + round(anchor[1]*(h-z-16))
    check(8 <= y <= h-z-8 and 8 <= x <= w-total-8, "Unsafe writing margin")
    a, b = (np.zeros(size, np.uint8) for _ in range(2))
    if mark:
        m = min(z, total)-2
        cx, cy = x+total//2, y+z//2
        d = m//2
        line = max(1, z//11)
        if mark == "rule":
            cv2.line(b, (x, cy), (x+total-1, cy), 255, line, cv2.LINE_AA)
        elif mark == "square":
            cv2.rectangle(b, (cx-d, cy-d), (cx+d, cy+d), 255, line, cv2.LINE_AA)
        elif mark == "cross":
            for sign in (-1, 1):
                cv2.line(b, (cx-d, cy-sign*d), (cx+d, cy+sign*d), 255, line, cv2.LINE_AA)
        else:
            cv2.line(b, (cx, y), (cx, y+z-1), 255, line, cv2.LINE_AA)
    for cell, width in zip(slots, widths, strict=True):
        for canvas, mask in zip((a, b), cell):
            mw = max(2, round(mask.shape[1]*z/mask.shape[0]))
            start = x+(width-mw)//2
            canvas[y:y+z, start:start+mw] = cv2.resize(mask, (mw, z), interpolation=cv2.INTER_AREA)
        x += width+gap
    return a, b


def render(pair, mark, seed):
    """Share the exact background and ink density within each binary pair."""
    import numpy as np

    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    h = rng.randint(82, 122)
    w = round(h * (rng.uniform(1.28, 2.03) + .67*(len(pair[0])-1)))
    anchor = rng.uniform(.08, .92), rng.uniform(.12, .88)
    large = overlays(pair, (h, w), round(h*rng.uniform(.46, .63)), anchor, mark)
    small = overlays(pair, (h, w), round(h*rng.uniform(.21, .30)), anchor, mark)
    tone, depth = rng.randint(217, 243), rng.randint(136, 186)
    gradient = np.linspace(-4, 4, w)
    for view in VIEWS:
        ink = rng.randint(27, 57) if view == "faint" else depth
        texture = noise.normal(0, rng.uniform(1., 2.8), (h, w))
        paper = np.clip(tone + gradient + texture, 0, 255).astype(np.int32)
        images = []
        for alpha in (small if view == "small" else large):
            layer = (alpha.astype(np.int32)*ink + 127)//255
            images.append(np.clip(paper-layer, 0, 255).astype(np.uint8))
        yield view, images


def packed(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
                    for row in rows)


def build(data):
    import cv2

    numbers, letters = sources(data)
    ids = random.Random(732414)
    rng = random.Random(528017)
    sheets = {s: f"{ids.getrandbits(128):032x}" for s in sorted(numbers)}
    rows, files = [], {}
    for sheet, label, control, arm, rank in plan(numbers):
        pair = shapes(numbers[sheet], letters[sheet], label, control, arm, rank, rng)
        mark = ("rule", "square", "cross", "bar")[(rank + arm*2) % 4] if control == "marks" else None
        group = f"{ids.getrandbits(128):032x}"
        for view, images in render(pair, mark, rng.getrandbits(64)):
            for kind, image in zip(("digits", control), images, strict=True):
                h, w = image.shape
                ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                check(ok, "Failed PNG encoding")
                key = digest(encoded)
                item = dict(id=key, img=key+".png", image_sha256=key, width=w, height=h)
                row = dict(item, group=group, sheet=sheets[sheet], kind=kind, view=view,
                           label=label if kind == "digits" else "")
                rows.append((item, row))
                files[item["img"]] = encoded.tobytes()
    check(len(files) == len(rows) == 3444, "Non-unique or missing crops")
    rows.sort(key=lambda pair: pair[0]["id"])
    return files, packed(d for d, _ in rows), packed(r for _, r in rows)


def check_pins(inputs, labels):
    check((digest(inputs), digest(labels)) == (INPUTS, REFERENCES), "Different route panel")


def private(folder):
    check(not folder.is_symlink() and folder.is_dir() and folder.stat().st_uid == os.getuid()
          and not folder.stat().st_mode & 0o077 and all(not (p/".git").exists()
          for p in (folder.resolve(), *folder.resolve().parents)), "Keep panel private outside Git")


def prepare(data, root):
    private(root.parent)
    check(not root.exists() and not root.is_symlink(), "Use a fresh directory")
    files, inputs, labels = build(data)
    check_pins(inputs, labels)
    root.mkdir(mode=0o700)
    blind = root / "inputs"
    blind.mkdir(mode=0o700)

    def write(path, raw):
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(raw)

    write(root / "manifest.jsonl", labels)
    write(blind / "manifest.jsonl", inputs)
    for name, raw in files.items():
        write(blind / name, raw)


def load(root):
    """Validate the entire frozen stage using the standard library. Return aligned blind and local rows."""
    root = Path(root)
    blind = root / "inputs"
    private(root)
    private(blind)

    def read(path):
        check(path.is_file() and not path.is_symlink(), "Missing local artifact")
        return path.read_bytes()

    inputs, labels = read(blind / "manifest.jsonl"), read(root / "manifest.jsonl")
    check_pins(inputs, labels)
    items, refs = (list(map(json.loads, raw.splitlines())) for raw in (inputs, labels))
    check({p.name for p in blind.iterdir()} == {"manifest.jsonl", *(r["img"] for r in items)},
          "Unexpected anonymous files")
    for item, ref in zip(items, refs, strict=True):
        image = read(blind / item["img"])
        check(item.items() <= ref.items() and digest(image) == item["id"] == item["image_sha256"]
              and item["img"] == item["id"] + ".png" and image[:8] == b"\x89PNG\r\n\x1a\n"
              and struct.unpack(">IIBB", image[16:26]) == (item["width"], item["height"], 8, 0),
              "Changed grayscale crop or reference")
    return items, refs


def summary(refs):
    positive = [r for r in refs if r["label"] and r["view"] == "normal"]
    labels = [r["label"] for r in positive]
    return dict(n=len(refs), sheets=len({r["sheet"] for r in refs}), groups=len(positive),
                images_by_kind=Counter(r["kind"] for r in refs),
                groups_by_length=Counter(map(len, labels)),
                leading_zero=sum(len(s) > 1 and s.startswith("০") for s in labels),
                adjacent_repeat=sum(any(x == y for x, y in zip(s, s[1:])) for s in labels),
                inputs_sha256=INPUTS, references_sha256=REFERENCES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, metavar="DATA")
    mode.add_argument("--verify", type=Path, metavar="DATA")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.stage)
    _, refs = load(args.stage)
    if args.verify:
        _, inputs, labels = build(args.verify)
        check_pins(inputs, labels)
    print(json.dumps(summary(refs), sort_keys=True))
