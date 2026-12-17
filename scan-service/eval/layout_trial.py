"""Offline v3/v5 diagnosis on invented layouts. Never generates Reader evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scan-service"))
sys.path.insert(0, str(ROOT / "eval"))
from app import segment, segment_v5
import gcer

LINES = (
    "বুধবার থেকে বই বিতরণ শুরু হবে।",
    "প্রথম দিনে শুধুমাত্র পঞ্চম শ্রেণির পালা।",
    "বই নিতে সকাল সাড়ে দশটায় আসুন।",
    "সঙ্গে আনতে হবে পরিচয়পত্র।",
    "নির্ধারিত কক্ষ নম্বর ৩০৪।",
    "কক্ষের বাইরে ভিড় করবেন না।",
    "বাকি বই পাওয়া যাবে আগামী সপ্তাহে।",
    "দায়িত্বে আছেন গ্রন্থাগারিক।",
)
COLUMNS = ("শাখা", "দপ্তর", "মজুত", "দর")
WORDS = ("উত্তর", "পূর্ব", "দক্ষিণ", "পশ্চিম")


def page(kind, font_name):
    if not features.check("raqm"):
        raise RuntimeError("Pillow must support Bengali shaping with RAQM")
    image = Image.new("L", (1120, 940), 255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(ROOT / f"eval/fonts/{font_name}-Regular.ttf", 38,
                              layout_engine=ImageFont.Layout.RAQM)
    regions = []

    def write(x, y, text):
        # An isolated ink box keeps identity independent of both the OCR and crop detector.
        layer = Image.new("L", image.size, 0)
        ImageDraw.Draw(layer).text((x, y), text, fill=255, font=font, language="bn")
        box = layer.getbbox()
        if not box or box[2] >= image.width or box[3] >= image.height:
            raise ValueError("invalid source region")
        image.paste(0, mask=layer)
        regions.append(dict(text=text, box=box))

    if kind == "grid":
        for r in range(8):
            for c in range(4):
                if (r, c) in ((2, 1), (6, 2)):
                    continue
                span = 2 if (r, c) in ((2, 0), (6, 1)) else 1
                x, y = 60 + c * 250, 50 + r * 105
                draw.rectangle((x, y, x + span * 250, y + 105), outline=0, width=2)
                row = (WORDS[r % 4], "গুদাম", "২৪০", "৩৫০")
                text = COLUMNS[c] if r == 0 else "বিশেষ শাখা" if span == 2 else row[c]
                write(x + 35, y + 25, text)
    else:
        if kind == "dark":
            draw.rectangle((0, 0, 1119, 939), outline=10, width=33)
            draw.polygon([(33, 0), (75, 0), (51, 940), (32, 940)], fill=54)
        if kind == "scribbles":
            # Freehand-like marks in the margin. They are never part of the transcript.
            for y in (119, 433, 743):
                draw.line([(864, y), (950, y + 57), (916, y - 23), (889, y + 12),
                           (992, y + 30), (971, y - 19), (1040, y + 17)], fill=32, width=4)
        for i, text in enumerate(LINES):
            write(110 + (i % 3) * 16, 65 + 104 * i, text)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_GRAY2BGR), regions


def coverage(lines, regions):
    """Map original-frame polygons to centres. Count combined and repeated hits separately."""
    hits = []
    for line in lines:
        polygon = np.asarray(line["poly"], np.float32)
        if polygon.shape != (4, 2) or not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon):
            raise ValueError("invalid crop polygon")
        matches = []
        for i, region in enumerate(regions):
            x0, y0, x1, y1 = region["box"]
            if cv2.pointPolygonTest(polygon, ((x0+x1)/2, (y0+y1)/2), False) >= 0:
                matches.append(i)
        hits.append(matches)
    counts = Counter(i for group in hits for i in group)
    unique = [g[0] for g in hits if len(g) == 1 and counts[g[0]] == 1]
    return dict(regions=len(regions), crops=len(lines), distinct=len(counts),
                missed=len(regions) - len(counts), repeated=sum(n > 1 for n in counts.values()),
                duplicate_hits=sum(n - 1 for n in counts.values()), combined=sum(len(g) > 1 for g in hits),
                unmatched=hits.count([]), single=len(unique), tagged=sum("cell" in l for l in lines),
                inversions=sum(a > b for i, a in enumerate(unique) for b in unique[i+1:]))


def prepare(directory):
    cv2.setNumThreads(1)
    directory.mkdir(mode=0o700)
    crops = directory / "crops"
    crops.mkdir()
    trials = []
    methods = {"v3": (segment.segment_lines, segment.crops),
               "v5": (segment_v5.segment_lines_v5, segment_v5.crops_v5)}
    with (crops / "manifest.jsonl").open("x") as out:
        for font in ("NotoSansBengali", "NotoSerifBengali"):
            for kind in ("paragraph", "dark", "scribbles", "grid"):
                image, regions = page(kind, font)
                for method, (detect, cut) in methods.items():
                    name = f"{font}-{kind}-{method}"
                    result = detect(image)
                    lines = result["lines"]
                    stats = coverage(lines, regions)
                    print(name, stats)
                    ids = []
                    for i, (line, crop) in enumerate(zip(lines, cut(image, result), strict=True)):
                        key = f"{name}-{i:03d}"
                        ids.append(key)
                        path = crops / f"{key}.png"
                        if not cv2.imwrite(str(path), crop):
                            raise OSError("failed to write crop")
                        sha = hashlib.sha256(path.read_bytes()).hexdigest()
                        print(json.dumps(dict(id=key, img=path.name, image_sha256=sha)), file=out)
                    trials.append(dict(name=name, kind=kind, method=method, regions=regions,
                                       lines=lines, ids=ids, stats=stats))
    (directory / "geometry.json").write_text(json.dumps(trials, ensure_ascii=False), encoding="utf-8")


def score(directory, run):
    trials = json.loads((directory / "geometry.json").read_bytes())
    manifest = list(map(json.loads, (directory / "crops/manifest.jsonl").read_bytes().splitlines()))
    summary = json.loads((run / "summary.json").read_bytes())
    rows = list(map(json.loads, (run / "predictions.jsonl").read_bytes().splitlines()))
    if summary["n"] != len(manifest) or [k for t in trials for k in t["ids"]] != [m["id"] for m in manifest]:
        raise ValueError("unexpected inventory")
    predictions = {}
    for src, row in zip(manifest, rows, strict=True):
        if (row["id"] in predictions or row["revision"] != summary["revision"]
                or not src.items() <= row.items()):
            raise ValueError("duplicate or mismatched prediction")
        predictions[row["id"]] = row
    totals = defaultdict(Counter)
    for trial in trials:
        c = totals[trial["kind"], trial["method"]]
        c.update(coverage(trial["lines"], trial["regions"]))
        output = [predictions[key] for key in trial["ids"]]
        c.update(truncated=sum(o["truncated"] for o in output), empty=sum(not o["hyp"] for o in output))
        expected = gcer.norm(" ".join(region["text"] for region in trial["regions"]))
        actual = gcer.norm(" ".join(o["hyp"] for o in output))
        for label, units in (("cp", list), ("g", gcer.seg)):
            truth = units(expected)
            c[label + "_ref"] += len(truth)
            c[label + "_err"] += gcer.levenshtein_ops(truth, units(actual))[0]
    for key, counts in sorted(totals.items()):
        print(*key, json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score:
        score(args.directory, args.score)
    else:
        prepare(args.directory)
