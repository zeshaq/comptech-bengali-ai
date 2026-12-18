"""Matched printed fields on invented backgrounds. Development use only.

Render and score locally. Only transfer the anonymous inputs directory to
inference. Recreate every PNG at scoring time so a stale label join fails.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from score_ocr_lines import load_run, measure

FONT = Path("/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf")
FONT_SHA = "9bb35b3547829ecc42041b6017e87fd4c5f1da1edcd00f59171777050f346018"
VALUES = ("২", "৭", "০৩", "৫৯", "রং", "ঘর", "দাগ ৬", "কক্ষ ৮")
BACKGROUNDS = ("frame", "double", "fold", "stain", "dust", "grid")
MODES = ("blank", "normal", "faint", "small")
SEED = 181217


def paper(kind, rng):
    w, h = rng.randrange(344, 524), rng.randrange(98, 143)
    base = rng.randint(225, 250)
    image = Image.new("L", (w, h), base)
    draw = ImageDraw.Draw(image)
    if kind == "frame":
        draw.rectangle((7, 6, w - 7, h - 6), outline=80, width=2)
    elif kind == "double":
        for y in (h - 16, h - 10):
            draw.line((4, y, w - 5, y + 2), fill=114, width=2)
    elif kind == "fold":
        for x in range(w):
            draw.line((x, 0, x, h), fill=base - max(0, 56 - abs(x - w // 3)))
    elif kind == "stain":
        for _ in range(22):
            x, y, r = rng.randrange(w), rng.randrange(h), rng.randrange(6, 28)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=base - rng.randint(10, 52))
        image = image.filter(ImageFilter.GaussianBlur(5))
    elif kind == "dust":
        for _ in range(w):
            draw.point((rng.randrange(w), rng.randrange(h)), fill=rng.randint(48, 202))
    elif kind == "grid":
        for x in range(0, w, 31):
            draw.line((x, 0, x, h), fill=base - 42)
        for y in range(0, h, 31):
            draw.line((0, y, w, y), fill=base - 42)
    else:
        raise ValueError("unknown background")
    return image


def render(background, ref, mode, font):
    if mode == "blank":
        return background.copy()
    size = 16 if mode == "small" else 42
    face = ImageFont.truetype(str(font), size, layout_engine=ImageFont.Layout.RAQM)
    mask = Image.new("L", background.size)
    draw = ImageDraw.Draw(mask)
    x0, y0, x1, y1 = draw.textbbox((0, 0), ref, font=face)
    pos = ((mask.width - x0 - x1) // 2, (mask.height - y0 - y1) // 2)
    draw.text(pos, ref, font=face, fill=48 if mode == "faint" else 245)
    if mask.getbbox() is None or x1 - x0 > mask.width - 32 or y1 - y0 > mask.height - 36:
        raise ValueError("blank or crowded text")
    return Image.composite(Image.new("L", mask.size, 10), background, mask)


def build(font=FONT):
    if sha256(font.read_bytes()).hexdigest() != FONT_SHA:
        raise ValueError("wrong font revision")
    rng = random.Random(SEED)
    cases = []
    for kind in BACKGROUNDS:
        for value in VALUES:
            image = paper(kind, rng)
            for mode in MODES:
                out = BytesIO()
                render(image, value, mode, font).save(out, format="PNG")
                raw = out.getvalue()
                digest = sha256(raw).hexdigest()
                item = dict(id=digest, img=digest + ".png", image_sha256=digest)
                cases.append((item, raw, (kind, value, mode)))
    if len({case[0]["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate image")
    rng.shuffle(cases)
    return cases


def write(folder, cases):
    folder.mkdir(mode=0o700)
    with (folder / "manifest.jsonl").open("x", encoding="utf-8") as f:
        for item, raw, _ in cases:
            (folder / item["img"]).write_bytes(raw)
            print(json.dumps(item), file=f)
    return sha256((folder / "manifest.jsonl").read_bytes()).hexdigest()


def compare(labels, rows):
    modes, backgrounds, pairs = defaultdict(Counter), defaultdict(Counter), defaultdict(dict)
    for (kind, value, mode), row in zip(labels, rows, strict=True):
        group = pairs[kind, value]
        if mode in group or mode not in MODES:
            raise ValueError("unexpected or repeated field")
        blank = mode == "blank"
        counted = measure(dict(row, ref="" if blank else value, split="negative" if blank else "dev"))
        if blank:
            counted["eos_only"] = int(not row["raw_hyp"] and row["tokens"] == 1)
        modes[mode].update(counted)
        backgrounds[kind][mode] += counted["nonempty" if blank else "empty"]
        group[mode] = counted
    paired = Counter()
    for group in pairs.values():
        if set(group) != set(MODES):
            raise ValueError("incomplete set of matched fields")
        rejected = group["blank"]["empty"]
        paired["blank_rejected"] += rejected
        for mode in MODES[1:]:
            paired[mode + "_exact_and_blank_rejected"] += rejected * group[mode]["exact"]
            paired[mode + "_lost_exact"] += group["normal"]["exact"] * (1 - group[mode]["exact"])
            paired[mode + "_lost_to_empty"] += group["normal"]["exact"] * group[mode]["empty"]
        paired["all_four_correct"] += int(rejected and all(group[m]["exact"] for m in MODES[1:]))
    return dict(modes=modes, paired=paired, background_failures=backgrounds)


def score(cases, run):
    manifest, _, labels = zip(*cases, strict=True)
    meta, rows = load_run(run, manifest, allow_adapter=True, adapter_parents=("base", "v1"))
    if meta["batch_size"] != 8:
        raise ValueError("expected batch eight")
    return dict(run=run.name, parent=meta["revision"], adapter=meta.get("adapter_sha256"),
                **compare(labels, rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=FONT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path)
    action.add_argument("--score", type=Path, nargs="+")
    args = parser.parse_args()
    items = build(args.font)
    if args.prepare:
        print(len(items), write(args.prepare, items))
    else:
        for folder in args.score:
            print(json.dumps(score(items, folder)))
