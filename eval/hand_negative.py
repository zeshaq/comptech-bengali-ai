"""Render the hand46 diagnostic privately. No model, data import, tuning or training.

Seven classes contain no Bengali digits. Any nonempty digit reading there
is false. Report 'mixed' separately, preserving literal script and order.
The 16 invented groups per class each contribute two views. A blank has
no ink, and marks have non-text ink. Both have an empty literal label.
Only the anonymous inputs/ directory is for the blind reader.

Run python3 -B eval/hand_negative.py DEST under a private directory outside
Git. Repeat with --verify to compare every file without writing. The sole
font is the bundled SIL OFL Hind Siliguri (see fonts/FONT-LICENCES.md).
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import sys
import unicodedata
import zlib

from PIL import Image, ImageDraw, ImageFont, __version__ as pillow, features

VERSION = "hand46-negative-1"
FONT = Path(__file__).with_name("fonts") / "HindSiliguri-Regular.ttf"
FONT_SHA = "45071a7da902a74877f432722f525d00502d61aef71fca4cab3da8a23156c33d"
LICENSE_SHA = "4b255eb44f613a8e426e195f0d0b7e10fcba1af7eb6047d9a7f4f3c449940e19"
VIEWS = {"small": 28, "large": 42}
LABELS = {
    "latin": "Q O l B vx Sl IK Wo AZE Tul xHR Mfa VOLF kWIp BTRa GvoEe".split(),
    "bangla": "অ উ ঠ ম ভ ই য ত নথ ভল কথ লফ কজম সঢচ খগফল মভথন".split(),
    "ascii": "0 8 07 11 24 63 805 034 771 902 1706 3209 5571 00634 89056 124783".split(),
    "mixed": "০2 6০ ৮৮1 4২3 0০5 ১7৯ ৫28৪ 3৯1২ ০67০ ৭৮87 ৯4২৬ ৮40৩9 12৫৩4 54৬৩7 ০5৬72 ২7৮1০9".split(),
    "symbols": list("+=<>×÷±≈≠√∞∑$৳€©"),
    "punctuation": ". , : ; ? ! - / () [] {} ... ?! — । ॥".split(),
    "marks": [""] * 16,
    "blank": [""] * 16,
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(blob):
    return sha256(blob).hexdigest()


def encode(row):
    return (json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def faces():
    require(features.check("raqm") and digest(FONT.read_bytes()) == FONT_SHA
            and digest((FONT.parent / "licenses/HindSiliguri-OFL.txt").read_bytes()) == LICENSE_SHA,
            "Expected RAQM and the licensed Hind Siliguri font")
    fonts = {n: ImageFont.truetype(str(FONT), n, layout_engine=ImageFont.Layout.RAQM) for n in VIEWS.values()}
    symbols = set("".join(s for seq in LABELS.values() for s in seq))
    for font in fonts.values():
        missing = bytes(font.getmask(chr(0x10ffff), mode="L"))
        for c in symbols:
            pixels = bytes(font.getmask(c, mode="L"))
            require(pixels != missing and max(pixels, default=0) >= 128, "Missing or faint glyph")
    return fonts


def render(kind, i, text, font):
    # Same layout schedule in every class. A four-pixel change in height keeps
    # the two blank views distinct even on white paper.
    large = font.size == VIEWS["large"]
    w, h = 136 + 6*i, 74 + 4*large
    paper = 255 if i % 2 == 0 else 241
    image = Image.new("L", (w, h), paper)
    if kind == "marks":
        draw = ImageDraw.Draw(image)
        rng = Random(f"{VERSION}/mark/{i}")
        if i % 4 in (0, 3):  # eight ruled groups
            for y in range(16, h-8, 16 + i//4):
                draw.line((6, y, w-7, y), fill=90, width=1 + large)
        else:  # eight speckled groups
            for _ in range(14 + i):
                x, y = rng.randrange(8, w-9), rng.randrange(8, 66)
                draw.rectangle((x, y, x+large, y+large), fill=rng.randrange(40, 145))
    elif kind != "blank":
        mask = font.getmask(text, mode="L")
        shape = Image.frombytes("L", mask.size, bytes(mask))
        ink = shape.crop(shape.getbbox())
        require(ink.width <= w-16 and ink.height <= h-16, "Crowded field")
        x, y = (w-ink.width)//2, (h-ink.height)//2
        image.paste(32, (x, y, x+ink.width, y+ink.height), ink)
    require((image.getextrema()[0] == paper) == (kind == "blank"), "Ink and class disagree")
    out = BytesIO()
    image.save(out, format="PNG")
    raw = out.getvalue()
    key = digest(raw)
    return dict(id=key, img=key+".png", image_sha256=key, width=w, height=h), raw


def valid_literal(kind, text):
    if kind in ("blank", "marks"):
        return text == ""
    if not text or unicodedata.normalize("NFC", text) != text:
        return False
    if kind == "latin":
        return text.isascii() and text.isalpha()
    if kind == "bangla":
        return text.isalpha() and all("অ" <= c <= "হ" for c in text)
    if kind == "ascii":
        return text.isascii() and text.isdecimal()
    if kind == "mixed":
        return (text.isdecimal() and all(c.isascii() or "০" <= c <= "৯" for c in text)
                and len({c.isascii() for c in text}) == 2)
    expected = {"symbols": "S", "punctuation": "P"}[kind]
    return all(unicodedata.category(c).startswith(expected) for c in text)


def panel():
    fonts = faces()
    rows, seen = [], set()
    for kind, seq in LABELS.items():
        require(len(seq) == 16, "Wrong number of groups")
        for i, literal in enumerate(seq):
            group = digest(f"{VERSION}/{kind}/{i}".encode())[:16]
            require(valid_literal(kind, literal), "Unexpected literal")
            for view, size in VIEWS.items():
                item, data = render(kind, i, literal, fonts[size])
                require(item["id"] not in seen, "Duplicate PNG")
                seen.add(item["id"])
                ref = dict(id=item["id"], group=group, view=view, label=literal, kind=kind, size=size)
                rows.append((item, ref, data))
    rows.sort(key=lambda row: row[0]["id"])
    blind = b"".join(encode(item) for item, _, _ in rows)
    private = b"".join(encode(ref) for _, ref, _ in rows)
    groups = Counter(ref["group"] for _, ref, _ in rows)
    counts = Counter(ref["kind"] for _, ref, _ in rows)
    require(len(groups) == 128 and set(groups.values()) == {2} and len(counts) == 8, "Unexpected panel size")
    summary = dict(version=VERSION, images=len(rows), groups=len(groups), views=VIEWS, counts=counts,
                   negatives=len(rows)-counts["mixed"], mixed=counts["mixed"],
                   inputs_sha256=digest(blind), manifest_sha256=digest(private),
                   script_sha256=digest(Path(__file__).read_bytes()), font=FONT.name, font_sha256=FONT_SHA,
                   license_sha256=LICENSE_SHA, python=sys.version.split()[0], pillow=pillow,
                   freetype=features.version("freetype2"), raqm=features.version("raqm"),
                   zlib=zlib.ZLIB_RUNTIME_VERSION)
    files = {"inputs/" + item["img"]: data for item, _, data in rows}
    files.update({"inputs/manifest.jsonl": blind, "manifest.jsonl": private, "summary.json": encode(summary)})
    return files


def private(path):
    require(path.is_dir() and not path.is_symlink() and path.stat().st_uid == os.getuid()
            and path.stat().st_mode & 0o077 == 0, "Expected an owner-only directory")


def stage(root, verify=False):
    private(root.parent)
    require(not root.is_symlink() and all(not (d / ".git").exists() for d in (root, *root.resolve().parents)),
            "Keep the panel outside Git")
    files = panel()
    if not verify:
        root.mkdir(mode=0o700)
        (root / "inputs").mkdir(mode=0o700)
        for name, data in files.items():
            with open(root / name, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
                stream.write(data)
    private(root)
    private(root / "inputs")
    require({p.name for p in root.iterdir()} == {"inputs", "manifest.jsonl", "summary.json"} and
            {p.name for p in (root / "inputs").iterdir()} ==
            {Path(name).name for name in files if name.startswith("inputs/")}, "Unexpected files")
    for name, data in files.items():
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == data, "Changed panel")
    return digest(files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(stage(args.directory, args.verify))
