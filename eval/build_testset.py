#!/usr/bin/env python3
"""Build the juktakkhor printed test set: line images + pages, clean and mildly degraded.

Usage:
  python3 build_testset.py [--out DIR]

Reads conjunct_seed_words.tsv and fonts/ (see fonts/FONT-LICENCES.md).
Writes:
  OUT/lines/*.png, OUT/pages/*.png, OUT/manifest.jsonl, OUT/stats.json, OUT/README.md
Manifest fields: id, img, kind (line|page), condition (clean|degraded), font, font_licence,
bucket, ref, classes (list), class_str, width, height.
"""
from __future__ import annotations
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import csv, json, os, sys, random, argparse
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance, ImageOps
sys.path.insert(0, str(Path(__file__).parent))
from gcer import seg, conj_class, norm

ROOT = Path(__file__).parent
FONT_DIR = ROOT / "fonts"
TSV = ROOT / "conjunct_seed_words.tsv"

# Only Regular print faces, with licence short-tags.
FONTS = [
    ("Kalpurush", "Kalpurush.ttf", "SIL OFL 1.0/1.1"),
    ("SolaimanLipi", "SolaimanLipi.ttf", "SIL OFL 1.0"),
    ("SiyamRupali", "SiyamRupali.ttf", "GNU GPL"),
    ("NotoSansBengali", "NotoSansBengali-Regular.ttf", "SIL OFL 1.1"),
    ("NotoSerifBengali", "NotoSerifBengali-Regular.ttf", "SIL OFL 1.1"),
    ("HindSiliguri", "HindSiliguri-Regular.ttf", "SIL OFL 1.1"),
    ("LohitBengali", "Lohit-Bengali.ttf", "SIL OFL 1.1"),
]

def load_rows():
    rows = list(csv.DictReader(open(TSV, encoding="utf-8"), delimiter="\t"))
    out = []
    for r in rows:
        text = r["text"]
        bucket = r["bucket"]
        classes = []
        for c in seg(norm(text)):
            k = conj_class(c)
            if k:
                classes.append({"cluster": c, "class": k})
        out.append({"bucket": bucket, "text": text, "classes": classes,
                    "class_str": "|".join(x["class"] for x in classes)})
    return out

def font_obj(path, size):
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM)

def render_line(text, font, pad=20):
    l, t, r, b = font.getbbox(text, language="bn")
    w, h = max(1, r - l), max(1, b - t)
    im = Image.new("L", (w + pad * 2, h + pad * 2), 255)
    ImageDraw.Draw(im).text((pad - l, pad - t), text, font=font, fill=0, language="bn")
    return im

def degrade(im, rng):
    """Mild scan-like degradation: slight skew, blur, downscale, noise, contrast."""
    im = im.convert("L")
    angle = rng.uniform(-1.5, 1.5)
    im = im.rotate(angle, expand=True, fillcolor=255, resample=Image.BICUBIC)
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    scale = rng.uniform(0.55, 0.70)
    im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
    # upscale back a bit so it looks like a 200 dpi scan of small type, then leave at that size
    # Additive Gaussian-ish noise via a second image (no numpy required)
    noise = Image.effect_noise(im.size, rng.uniform(8, 18)).convert("L")
    im = Image.blend(im, noise, rng.uniform(0.08, 0.16))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.85, 1.15))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.92, 1.05))
    # very mild JPEG-like banding: save through a temp? skip to keep PNG only
    return im

def render_page(lines, font, font_size=40, dpi_w=1654, dpi_h=2339, margin=80, leading=1.45):
    """A4-ish 200 dpi page. Returns (image, actually_fitted_lines)."""
    im = Image.new("L", (dpi_w, dpi_h), 255)
    dr = ImageDraw.Draw(im)
    y = margin
    fitted = []
    for text in lines:
        l, t, r, b = font.getbbox(text, language="bn")
        h = b - t
        w = r - l
        # wrap if wider than the page
        if w > (dpi_w - 2 * margin):
            # simple character-group wrap on spaces
            words = text.split(" ")
            acc = ""
            for w_i, word in enumerate(words):
                trial = word if not acc else acc + " " + word
                tl, tt, tr, tb = font.getbbox(trial, language="bn")
                if (tr - tl) > (dpi_w - 2 * margin) and acc:
                    l2, t2, r2, b2 = font.getbbox(acc, language="bn")
                    if y + (b2 - t2) > dpi_h - margin:
                        return im, fitted
                    dr.text((margin - l2, y - t2), acc, font=font, fill=0, language="bn")
                    y += int((b2 - t2) * leading)
                    acc = word
                else:
                    acc = trial
            if acc:
                l2, t2, r2, b2 = font.getbbox(acc, language="bn")
                if y + (b2 - t2) > dpi_h - margin:
                    return im, fitted
                dr.text((margin - l2, y - t2), acc, font=font, fill=0, language="bn")
                y += int((b2 - t2) * leading)
                fitted.append(text)
        else:
            if y + h > dpi_h - margin:
                return im, fitted
            dr.text((margin - l, y - t), text, font=font, fill=0, language="bn")
            y += int(h * leading)
            fitted.append(text)
    return im, fitted

def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i+n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "testset"))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "lines").mkdir(parents=True, exist_ok=True)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    font_paths = []
    for name, fname, lic in FONTS:
        p = FONT_DIR / fname
        if not p.is_file():
            raise SystemExit(f"missing font {p}")
        font_paths.append((name, p, lic))

    man_path = out / "manifest.jsonl"
    man = open(man_path, "w", encoding="utf-8")
    stats = Counter()
    class_counts = Counter()
    per_font = Counter()
    per_cond = Counter()
    n = 0

    # --- line images ---
    line_font_size = 48
    for i, row in enumerate(rows):
        for fname, fpath, lic in font_paths:
            f = font_obj(fpath, line_font_size)
            clean = render_line(row["text"], f)
            for cond, im, seed in (("clean", clean, 1000 + i), ("degraded", None, 2000 + i)):
                rng = random.Random(seed + hash(fname) % 100000)
                img = clean if cond == "clean" else degrade(clean, rng)
                rel = f"lines/{i:03d}_{row['bucket']}_{fname}_{cond}.png"
                img.save(out / rel)
                rec = {
                    "id": f"{i:03d}_{fname}_{cond}",
                    "img": rel,
                    "kind": "line",
                    "condition": cond,
                    "font": fname,
                    "font_licence": lic,
                    "bucket": row["bucket"],
                    "ref": row["text"],
                    "classes": row["classes"],
                    "class_str": row["class_str"],
                    "width": img.width,
                    "height": img.height,
                    "seed_index": i,
                }
                man.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                stats["lines"] += 1
                stats[f"lines_{cond}"] += 1
                per_font[fname] += 1
                per_cond[cond] += 1
                for c in row["classes"]:
                    class_counts[c["class"]] += 1

    # --- pages: seed words in groups of 10, all buckets in order ---
    page_i = 0
    groups = list(chunks(rows, 10))
    # extra document-like pages per phrase bucket
    by_bucket = defaultdict(list)
    for r in rows:
        by_bucket[r["bucket"]].append(r)
    doc_pages = []
    for b in ("phrase_cheque", "phrase_nid", "phrase_letter"):
        if by_bucket[b]:
            doc_pages.append((b, by_bucket[b]))

    page_specs = [("mixed", g) for g in groups] + doc_pages

    for fname, fpath, lic in font_paths:
        f = font_obj(fpath, 40)
        for label, group in page_specs:
            texts = [r["text"] for r in group]
            ref = "\n".join(texts)
            classes = []
            for r in group:
                classes.extend(r["classes"])
            clean, fitted = render_page(texts, f)
            # if a line didn't fit (shouldn't for 10 short lines), still use what fitted
            if len(fitted) != len(texts):
                ref = "\n".join(fitted)
                classes = []
                for r in group:
                    if r["text"] in fitted:
                        classes.extend(r["classes"])
            for cond in ("clean", "degraded"):
                rng = random.Random(5000 + page_i + hash(fname + label) % 100000)
                img = clean if cond == "clean" else degrade(clean, rng)
                rel = f"pages/p{page_i:03d}_{label}_{fname}_{cond}.png"
                img.save(out / rel)
                rec = {
                    "id": f"page{page_i:03d}_{fname}_{cond}",
                    "img": rel,
                    "kind": "page",
                    "condition": cond,
                    "font": fname,
                    "font_licence": lic,
                    "bucket": label,
                    "ref": ref,
                    "classes": classes,
                    "class_str": "|".join(c["class"] for c in classes),
                    "width": img.width,
                    "height": img.height,
                    "n_lines": len(fitted),
                }
                man.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                stats["pages"] += 1
                stats[f"pages_{cond}"] += 1
                per_font[fname] += 1
                per_cond[cond] += 1
                # don't double-count class occurrences into the headline line totals;
                # keep a separate page class count
                for c in classes:
                    class_counts[f"page:{c['class']}"] += 1
            page_i += 1  # increment once per (font, group)? we want unique page_i per file family
        # actually we incremented per group inside font loop after both conditions — good if page_i unique

    man.close()

    # The page_i increment is inside the font loop after each group, so IDs are unique.
    summary = {
        "n_items": n,
        "n_seed_texts": len(rows),
        "n_fonts": len(font_paths),
        "fonts": [x[0] for x in font_paths],
        "counts": dict(stats),
        "per_font": dict(per_font),
        "per_condition": dict(per_cond),
        "line_conjunct_occurrences_across_images": {k: v for k, v in class_counts.items() if not k.startswith("page:")},
        "page_conjunct_occurrences_across_images": {k.split(":",1)[1]: v for k, v in class_counts.items() if k.startswith("page:")},
        "seed_conjunct_occurrences_unique_texts": dict(Counter(c["class"] for r in rows for c in r["classes"])),
    }
    (out / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    readme = f"""# Juktakkhor printed test set

Built from `conjunct_seed_words.tsv` ({len(rows)} seed texts) × {len(font_paths)} print fonts × clean+degraded.

- Line images: `{stats['lines']}` under `lines/`
- Page images: `{stats['pages']}` under `pages/` (groups of 10 seed lines, plus cheque / NID / letter document pages)
- Manifest: `manifest.jsonl` (one record per image, with `ref` and per-cluster `classes`)
- Fonts and licences: `../fonts/FONT-LICENCES.md` (Kalpurush, SolaimanLipi, Siyam Rupali/GPL, Noto Sans/Serif Bengali, Hind Siliguri, Lohit Bengali)
- Seed-word proof-read flags: `../suspect_seed_words.md` (17 items; 0 auto-class mismatches)
- Degraded condition: rotation ±1.5°, Gaussian blur, 0.55–0.70× downscale, mild scan noise, slight contrast/brightness (deterministic per id)

No real handwriting slice is included in this folder unless `real/` is added later (BN-HTRd / BanglaLekha).
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
