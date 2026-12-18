"""Prospective small-table geometry challenge. Render independently of any detector."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from spotting_pages import face, raster, write

TABLES = ("full", "holes", "spans", "wrapped", "faint", "tilted", "surrounded")
CONTROLS = ("notice", "ruled", "open", "detached", "blank")
SHAPES = ((2, 2), (3, 2), (3, 4), (4, 3))
FIELDS = (
    "হাতি ছাপ", "চন্দন সুতা", "০১৭ গজ", "তামাটে লেস", "পাতলা খাদি", "গোলাপি পাড়",
    "খাঁটি তসর", "নীলাভ বুটি", "৭টি বোতাম", "নকশি ফিতা", "মিহি পশম", "গাঢ় মেরুন",
    "নমুনা ০৪", "আকাশি জমিন", "সোনালি জরি", "জোড়া ১১", "লাল রেশম", "কাতান ৬২",
    "সাদা ঝালর", "ফিকে বেগুনি", "রুপালি সুই", "পিতল বাকল", "গুটির মালা", "খয়েরি কাপড়",
)


def owners(kind, rows, cols):
    """Physical cells in row-major order. Blank cells still own their slots."""
    occupied = set()
    for r in range(rows):
        for c in range(cols):
            if (r, c) in occupied:
                continue
            h = w = 1
            if kind == "spans":
                if (r, c) == (0, 0):
                    w = 2
                if (r, c) == (1, 0) and rows >= 3:
                    h = 2
            occupied.update((y, x) for y in range(r, r + h) for x in range(c, c + w))
            empty = kind == "holes" and (r, c) in {(0, 1), (rows - 1, 0)}
            yield r, c, h, w, 0 if empty else 1 + int(kind == "wrapped" and r == c)


def render(kind, index):
    rows, cols = SHAPES[index]
    table = kind in TABLES
    angle = (1.5, -2, 3.5, -3)[index] if kind == "tilted" else 0
    size = (26, 29, 31, 28)[index]
    font = face(("HindSiliguri", "NotoSansBengali")[index % 2], size)
    bg, width = (255, 239, 248, 252)[index], (1, 3, 2, 4)[index]
    shade = (173, 190, 205, 224)[index] if kind == "faint" else (35, 114, 94, 50)[index]
    xs, ys = [54 + index * 8], [124 if kind == "surrounded" else 62]
    for c in range(cols):
        xs.append(xs[-1] + (259, 287, 230)[(index + c) % 3])
    for r in range(rows):
        ys.append(ys[-1] + (115, 141, 125)[(index + r) % 3])
    W, H = xs[-1] + 81, ys[-1] + ys[0]
    page = Image.new("L", (W, H), bg)
    draw = ImageDraw.Draw(page)
    cells, lines = [], []
    theta = math.radians(angle)
    a, b = math.cos(theta), math.sin(theta)

    def quad(box):
        l, t, r, d = box
        return [[round(a * (x - W/2) + b * (y - H/2) + W/2, 5),
                 round(a * (y - H/2) - b * (x - W/2) + H/2, 5)]
                for x, y in ((l, t), (r, t), (r, d), (l, d))]

    def line(text, left, right, cy, align=0, cell=None, part=0):
        masks = [raster(w, font, 0) for w in text.split()]
        gap = round(size * .35)
        total = sum(m.width for m in masks) + (len(masks) - 1) * gap
        if right - left < total + 26:
            raise ValueError("Insufficient horizontal margin")
        x = (left + 14, (left + right - total) // 2, right - total - 14)[align]
        boxes = []
        for mask in masks:
            y = cy - mask.height // 2
            box = (x, y, x + mask.width, y + mask.height)
            if page.crop(box).getextrema() != (bg, bg):
                raise ValueError("Overlapping rule or word")
            page.paste(16, box, mask)
            boxes.append(box)
            x += mask.width + gap
        ink = boxes[0][0], min(w[1] for w in boxes), boxes[-1][2], max(w[3] for w in boxes)
        lines.append(dict(ref=text, cell=cell, part=part, quad=quad(ink), words=list(map(quad, boxes))))

    start = 7 * index + 3 * (TABLES + CONTROLS).index(kind)
    def field(i):
        return FIELDS[(start + i) % len(FIELDS)]

    if table:
        if kind == "surrounded":
            line("তাঁতঘরের বুনন খাতা", 22, W - 22, 46, 1)
        layout = list(owners(kind, rows, cols))
        for i, (r, c, h, w, count) in enumerate(layout):
            l, t, u, d = xs[c], ys[r], xs[c + w], ys[r + h]
            draw.line([(l, t), (u, t), (u, d), (l, d), (l, t)], shade, width)
            cells.append(dict(cell=[r, c], span=[h, w], quad=quad((l, t, u, d)), count=count))
            for p in range(count):
                # Same value at two distinct coordinates, including on sparse forms.
                label = field(0 if i == len(layout) - 1 else i + p * 13)
                line(label, l, u, (t + d) // 2 + (2*p - count + 1)*24, (r + c + index) % 3, [r, c], p)
        if kind == "surrounded":
            line("মোট গাঁট ০০৯", 22, W - 22, H - 50, 2)
    else:
        # Open borders and missing junctions are ambiguous. The safe action is deferral.
        if kind != "notice":
            for y in ys:
                draw.line((xs[0], y, xs[-1], y), shade, width)
            verticals = xs[:1] if kind == "ruled" else xs[:-1] if kind == "open" else xs
            for x in verticals:
                for t, d in zip(ys, ys[1:]):
                    gap = (4, 9, 16, 6)[index] if kind == "detached" else 0
                    draw.line((x, t + gap, x, d - gap), shade, width)
        if kind != "blank":
            for r, (t, d) in enumerate(zip(ys, ys[1:])):
                if kind in ("notice", "ruled"):
                    line(" ".join(field(2*r + j) for j in range(2)), xs[0], xs[-1], (t + d) // 2, r % 3)
                else:
                    for c in range(cols):
                        line(field(r*cols + c), xs[c], xs[c + 1], (t + d) // 2, c % 3)
    if angle:
        page = page.rotate(angle, Image.Resampling.BICUBIC, fillcolor=bg)
    return page, dict(kind=kind, table=table, shape=[rows, cols], angle=angle, cells=cells, lines=lines)


def prepare(root):
    if any((p / ".git").exists() for p in (root.resolve(), *root.resolve().parents)):
        raise ValueError("Keep challenge images and annotations outside Git")
    root.mkdir(mode=0o700)
    inputs = root / "inputs"
    inputs.mkdir(mode=0o700)
    refs = []
    for kind in TABLES + CONTROLS:
        for index in range(len(SHAPES)):
            image, page = render(kind, index)
            buf = BytesIO()
            image.save(buf, "PNG")
            key = sha256(buf.getvalue()).hexdigest()
            write(inputs / (key + ".png"), buf.getvalue())
            refs.append(dict(id=key, width=image.width, height=image.height, **page))
    random.Random(86391).shuffle(refs)
    items = [dict(id=r["id"], img=r["id"] + ".png", image_sha256=r["id"]) for r in refs]
    manifest = "".join(json.dumps(r) + "\n" for r in items).encode()
    return dict(pages=len(refs), manifest=write(inputs / "manifest.jsonl", manifest),
                refs=write(root / "refs.json", (json.dumps(refs, ensure_ascii=False) + "\n").encode()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(prepare(parser.parse_args().root)))
