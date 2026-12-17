"""Make or verify private, paired receipt line crops. No recognizer, extractor or historical labels."""
import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageChops, ImageDraw, ImageFont, features

import receipt_pages_text as text
from receipt_pages_text import digest, require

VERSION = "receipt-pages-1"
DENIED = ("printed-scratch01/full/train", "printed-scratch01/full/dev",
          "printed-scratch01/syllables27/train", "printed-evidence01")
LISTS = "2af2a9610e32af985c7fd0d40b3e62f0bd5b812a88e876ad44a2189c2c794a4f"
FONTS = "cb91635262bf9c23c1bc2c2ee0434d1f1412c74fb5c3ebefe93f41ad8c88a4ca"
EXPECTED = dict(inputs_sha256="d8ef75dd42c971ac5f597a4ba4af2a3141fe92d420d55ff3018eba1e4efb13a1",
                refs_sha256="defd64d20a688af6ed790f6531d00115fd5c034723c9d11ef069bc1b0be2b7d2",
                receipts_sha256="024cb44177a9a99bc652bea82298e54b9befc93841afd17fa0e52f656a158d18")
FACES = Path("/usr/share/fonts/truetype/noto")
# Font size in pixels, visible interword gap, ink, paper.
DESIGN = {"sans-regular": (37, 13, 20, 255), "serif-regular": (41, 14, 40, 245),
          "sans-bold": (38, 15, 32, 250), "serif-bold": (42, 16, 22, 247)}
BLIND = ("id", "img", "image_sha256", "width", "height")


def encode(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def denied(root):
    """Only opaque digests from the four prior splits. Never consult their data."""
    masks, records = dict(labels=set(), images=set()), []
    for directory in DENIED:
        for kind in masks:
            name = f"{directory}/{kind}.sha256"
            path = root / name
            require(not path.is_symlink() and path.is_file(), "missing exclusion file")
            raw = path.read_bytes()
            records.append(f"{name} {digest(raw)}\n")
            entries = raw.decode("ascii").splitlines()
            require(entries == sorted(set(entries)) and all(re.fullmatch("[a-f0-9]{64}", s) for s in entries),
                    "invalid exclusion file")
            masks[kind].update(entries)
    require(digest("".join(records).encode()) == LISTS
            and (len(masks["labels"]), len(masks["images"])) == (81645, 96128), "exclusion history changed")
    return masks


def face(style, latin):
    family, weight = style.split("-")
    script = "" if latin else "Bengali"
    return FACES / f"Noto{family.title()}{script}-{weight.title()}.ttf"


def font_inventory():
    files = sorted(face(style, latin) for style in DESIGN for latin in (False, True))
    fonts = {p.name: digest(p.read_bytes()) for p in files}
    require(features.check("raqm") and digest("".join(f"{k} {v}\n" for k, v in fonts.items()).encode()) == FONTS,
            "expected pinned Noto fonts and RAQM")
    return fonts


@lru_cache(None)
def charset(path):
    ranges = subprocess.check_output(["fc-query", "-f", "%{charset}", str(path)], text=True)
    codes = set()
    for item in ranges.split():
        limits = item.split("-")
        codes.update(range(int(limits[0], 16), int(limits[-1], 16) + 1))
    return codes


@lru_cache(None)
def font(path, size):
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM)


def tile(word, style, size, ink, paper):
    """Measure the final visible antialiased ink on a generous independent word canvas."""
    path = face(style, word.isascii())
    require(word and all(ord(c) in charset(path) for c in word), "unsupported glyph")
    canvas = Image.new("L", (size * (len(word) + 5), size * 5), paper)
    baseline = size * 3
    ImageDraw.Draw(canvas).text((size, baseline), word, fill=ink, font=font(path, size), anchor="ls",
                                direction="ltr", language="en" if word.isascii() else "bn")
    box = ImageChops.difference(canvas, Image.new("L", canvas.size, paper)).getbbox()
    require(box and min(box[0], box[1], canvas.width - box[2], canvas.height - box[3]) > size // 3,
            "absent or clipped word")
    return canvas.crop(box), box[1] - baseline


def check_ink(image, words, paper):
    """Re-measure disjoint strips of the assembled line, independent of tile placement."""
    require(image.mode == "L" and 4 <= image.width <= 2048 and 4 <= image.height <= 256 and words,
            "unsupported line image")
    support = ImageChops.difference(image, Image.new("L", image.size, paper))
    boxes = [word["box"] for word in words]
    edges = [0, *((a[2] + b[0]) // 2 for a, b in zip(boxes, boxes[1:])), image.width]
    for i, (x, y, u, v) in enumerate(boxes):
        left, right = edges[i:i+2]
        strip = support.crop((left, 0, right, image.height))
        require(left < x < u < right and 0 < y < v < image.height
                and strip.getbbox() == (x - left, y, u - left, v), "inexact or overlapping ink")


def draw_pair(left, right, style, heading=False):
    """Share baseline and slot boundaries. Unchanged ink and its coordinates must be identical."""
    size, gap, ink, paper = DESIGN[style]
    size += 4 * int(heading)
    texts = [left.split(), right.split()]
    require(len(texts[0]) == len(texts[1]), "unpaired words")
    rows = [[tile(w, style, size, ink, paper) for w in words] for words in texts]
    widths = [max(a[0].width, b[0].width) for a, b in zip(*rows, strict=True)]
    pad = 16
    baseline = pad - min(offset for row in rows for _, offset in row)
    height = baseline + pad + max(offset + chip.height for row in rows for chip, offset in row)
    width = 2 * pad + sum(widths) + gap * (len(widths) - 1)
    output = []
    for tokens, row in zip(texts, rows, strict=True):
        canvas = Image.new("L", (width, height), paper)
        cursor, words = pad, []
        for i, ((chip, offset), word) in enumerate(zip(row, tokens, strict=True)):
            x = cursor + (widths[i] - chip.width if not i else 0)
            y = baseline + offset
            canvas.paste(chip, (x, y))
            words.append(dict(text=word, box=[x, y, x + chip.width, y + chip.height]))
            cursor += widths[i] + gap
        check_ink(canvas, words, paper)
        output.append((canvas, words))
    delta = ImageChops.difference(output[0][0], output[1][0])
    for a, b in zip(output[0][1], output[1][1], strict=True):
        if a["text"] == b["text"]:
            require(a == b, "moved a control word")
        else:
            require(delta.crop(a["box"]).getbbox() or delta.crop(b["box"]).getbbox(), "invisible change")
            for box in (a["box"], b["box"]):
                delta.paste(0, box)
    require(not delta.getbbox(), "nonlocal pixel change")
    return output


def disjoint(labels, images, exclusions):
    require(not labels.intersection(exclusions["labels"]) and not images.intersection(exclusions["images"]),
            "collision with a prior complete line or image")


def assemble(exclusions):
    fonts = font_inventory()
    refs, images, documents, pixels = [], {}, [], set()
    for group in text.pairs():
        (a, left), (b, right) = group
        a["lines"], b["lines"] = [], []
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            twins = draw_pair(x, y, a["style"], not i)
            for row, label, (canvas, words) in zip((a, b), (x, y), twins, strict=True):
                if row is b and x == y:
                    b["lines"].append(a["lines"][-1])
                    continue
                buffer = BytesIO()
                canvas.save(buffer, format="PNG", compress_level=6)
                raw = buffer.getvalue()
                key = digest(raw)
                raster = canvas.size, digest(canvas.tobytes())
                require(key not in images and raster not in pixels, "duplicate unpaired image")
                pixels.add(raster)
                images[key] = raw
                refs.append(dict(id=key, img=key + ".png", image_sha256=key, width=canvas.width,
                                 height=canvas.height, label=label, words=words))
                row["lines"].append(key)
        documents.extend((a, b))
    refs.sort(key=lambda r: r["id"])
    labels = {digest(r["label"].encode()) for r in refs}
    require(len(refs) == len(labels) == 432 and len({r["source"] for r in documents}) == 96,
            "changed receipt inventory")
    disjoint(labels, set(images), exclusions)
    counts = dict(pairs=len(documents) // 2, receipts=len(documents), images=len(images), labels=len(labels),
                  words=sum(len(r["words"]) for r in refs), line_uses=sum(len(r["lines"]) for r in documents),
                  word_uses=sum(len(r["source"].split()) for r in documents),
                  duplicate=sum(d["duplicate"] for d in documents),
                  missing={k: sum(d["reference"][k] is None for d in documents) for k in text.FIELDS},
                  styles=Counter(d["style"] for d in documents), kinds=Counter(d["kind"] for d in documents))
    files = {"inputs/manifest.jsonl": b"".join(encode({k: r[k] for k in BLIND}) for r in refs),
             "refs.jsonl": b"".join(map(encode, refs)), "receipts.jsonl": b"".join(map(encode, documents))}
    for key, values in (("labels", labels), ("images", images)):
        files[key + ".sha256"] = "".join(s + "\n" for s in sorted(values)).encode()
    names = ("inputs", "refs", "receipts", "labels", "images")
    hashes = {key + "_sha256": digest(raw) for key, raw in zip(names, files.values(), strict=True)}
    require(all(hashes[k] == v for k, v in EXPECTED.items()), "changed frozen receipt fixtures")
    metadata = dict(version=VERSION, **hashes, counts=counts, exclusions_sha256=LISTS, fonts=fonts,
                    scripts={p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(text.__file__))},
                    cases_sha256=text.CASES, extract_sha256=text.EXTRACT, line_alphabet_sha256=text.INVENTORY,
                    alphabet_sha256=digest(text.ALPHABET.replace(" ", "").encode()),
                    pillow=Image.__version__, freetype=features.version("freetype2"), raqm=features.version("raqm"))
    files["metadata.json"] = encode(metadata)
    files.update({f"inputs/{key}.png": raw for key, raw in images.items()})
    return files, metadata


def verify(directory, files):
    names = {p.relative_to(directory).as_posix() for p in directory.rglob("*")}
    require(not directory.is_symlink() and names == set(files) | {"inputs"}
            and not any((directory / n).is_symlink() for n in names)
            and all((directory / name).read_bytes() == raw for name, raw in files.items()),
            "stage content changed")


def stage(directory, files):
    parent = directory.parent.resolve(strict=True)
    require(parent.stat().st_uid == os.getuid() and not parent.stat().st_mode & 0o077
            and not any((d / ".git").exists() for d in (parent, *parent.parents)), "use private storage outside Git")
    directory.mkdir(mode=0o700)
    (directory / "inputs").mkdir(mode=0o700)
    for name, raw in files.items():
        with (directory / name).open("xb") as stream:
            stream.write(raw)
    verify(directory, files)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger_root", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stage", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    files, metadata = assemble(denied(args.ledger_root))
    if args.stage:
        stage(args.stage, files)
    if args.verify:
        verify(args.verify, files)
    print(json.dumps(dict(metadata_sha256=digest(files["metadata.json"]), counts=metadata["counts"],
                          inputs_sha256=metadata["inputs_sha256"], refs_sha256=metadata["refs_sha256"],
                          receipts_sha256=metadata["receipts_sha256"])))
