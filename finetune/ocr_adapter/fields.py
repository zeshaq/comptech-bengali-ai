"""Fixed-size experiment replacing half the training blanks with invented printed fields."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import shutil

from PIL import Image, ImageDraw, ImageFont

from prepare import ROOT, digest, records

PAPER = "34cdc30fec99bed04f968ef9106d1b2196950ef09fbcc6b390032a8d6d2a1106"
FONTS = {
    "HindSiliguri-Regular.ttf": "45071a7da902a74877f432722f525d00502d61aef71fca4cab3da8a23156c33d",
    "NotoSerifBengali-Regular.ttf": "32b4aeb731e3819d7a31216c885208a96e402ceeebb30fc39723b99220708fef",
}
WORDS = ("কলম", "ভাত", "মেঘ", "লাল", "সাদা", "নদী", "শত", "দশ",
         "কাঠ", "সময়", "জল", "বরফ", "ফুল", "ধান", "খাতা", "পথ")
DIGITS = "০১৪৫৬৮৯৩"
SIZES = (18, 22, 32, 38)
OPACITIES = (70, 112, 192, 248)
KINDS = ("empty", "rule", "shadow", "specks")


def labels():
    """Fixed vocabulary, separate from evaluation fixtures. Preserve leading zeroes."""
    rng = random.Random(4607)
    fields = []
    for i in range(64):
        fields.extend([DIGITS[i % len(DIGITS)],
                       "০" + "".join(rng.choices(DIGITS, k=2 + i % 3)),
                       WORDS[i % len(WORDS)],
                       WORDS[(i + 3) % len(WORDS)] + " " + rng.choice(DIGITS)])
    rng.shuffle(fields)
    return fields


def assignments(rows):
    """Balance ink, size, font and opacity independently within each paper kind."""
    rng = random.Random(4608)
    texts = labels()
    specs = {}
    for kind in KINDS:
        candidates = [i for i, row in enumerate(rows) if row["condition"] == kind]
        if len(candidates) != 128:
            raise ValueError("expected 128 examples per paper condition")
        rng.shuffle(candidates)
        settings = list(product(FONTS, SIZES, OPACITIES)) * 2
        for i, setting in zip(candidates[:64], settings, strict=True):
            specs[i] = (texts.pop(), *setting, rng.randrange(-8, 9))
    return specs


def overlay(background, text, font_name, size, opacity, jitter):
    font = ImageFont.truetype(str(ROOT / "eval/fonts" / font_name), size,
                              layout_engine=ImageFont.Layout.RAQM)
    mask = Image.new("L", background.size)
    pen = ImageDraw.Draw(mask)
    left, top, right, bottom = pen.textbbox((0, 0), text, font=font)
    x = (mask.width - left - right) // 2 + jitter
    y = (mask.height - top - bottom) // 2
    if x + left < 12 or x + right > mask.width - 12 or y + top < 4 or y + bottom > mask.height - 4:
        raise ValueError("field would be clipped")
    pen.text((x, y), text, font=font, fill=opacity)
    if not mask.getbbox():
        raise ValueError("empty field raster")
    return Image.composite(Image.new("L", mask.size, 18), background, mask)


def prepare(source, destination):
    """Read the original 512 training images only. Keep their index and canvas size."""
    manifest = source / "manifest.jsonl"
    if digest(manifest) != PAPER:
        raise ValueError("expected the original blank training controls")
    for name, sha in FONTS.items():
        if digest(ROOT / "eval/fonts" / name) != sha:
            raise ValueError("unexpected font revision")
    rows = list(records(manifest))
    specs = assignments(rows)
    destination.mkdir(mode=0o700)
    seen = set()
    with (destination / "manifest.jsonl").open("x", encoding="utf-8") as stream:
        for i, row in enumerate(rows):
            image = source / row["img"]
            if digest(image) != row["image_sha256"] or row["ref"] or row["split"] != "negative":
                raise ValueError("altered paper input")
            if i in specs:
                row.update(id=f"field_train_{i}", img=f"field_train_{i}.png",
                           ref=specs[i][0], split="synthetic", language="bn")
                with Image.open(image) as background:
                    overlay(background, *specs[i]).save(destination / row["img"])
            else:
                shutil.copyfile(image, destination / row["img"])
            sha = digest(destination / row["img"])
            if sha in seen or (sha == row["image_sha256"]) != (i not in specs):
                raise ValueError("unexpected image reuse")
            seen.add(sha)
            row.update(image_sha256=sha)
            print(json.dumps(row, ensure_ascii=False), file=stream)
    return dict(count=len(seen), ink=len(specs), manifest=digest(destination / "manifest.jsonl"),
                fonts=Counter(v[1] for v in specs.values()), sizes=Counter(v[2] for v in specs.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_train", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.paper_train, args.destination)))
