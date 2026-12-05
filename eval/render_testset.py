#!/usr/bin/env python3
"""Render conjunct_seed_words.tsv lines to line images (PIL + raqm for correct Bengali shaping).
python render_testset.py FONT_DIR OUT_DIR [--degrade]   # one image per (text, font); writes manifest.jsonl {id,ref,font,img}
Needs: pillow built with libraqm (check: PIL.features.check('raqm')). Use real Bengali print fonts
(Kalpurush, SolaimanLipi, Nikosh, Siyam Rupali, Noto Sans/Serif Bengali, Hind Siliguri, Lohit Bengali) - NOT only display fonts.
"""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import sys, os, csv, json, glob, random
from PIL import Image, ImageDraw, ImageFont, ImageFilter
fdir, out = sys.argv[1], sys.argv[2]; degrade = "--degrade" in sys.argv
os.makedirs(out, exist_ok=True); random.seed(7)
fonts = sorted(glob.glob(os.path.join(fdir, "**/*.ttf"), recursive=True))
rows = list(csv.reader(open(os.path.join(os.path.dirname(__file__), "conjunct_seed_words.tsv"), encoding="utf-8"), delimiter="\t"))[1:]
man = open(os.path.join(out, "manifest.jsonl"), "w", encoding="utf-8")
for i, (bucket, text, _) in enumerate(rows):
    for fp in fonts:
        f = ImageFont.truetype(fp, 48, layout_engine=ImageFont.Layout.RAQM)
        l, t, r, b = f.getbbox(text, language="bn")
        im = Image.new("L", (r - l + 40, b - t + 40), 255)
        ImageDraw.Draw(im).text((20 - l, 20 - t), text, font=f, fill=0, language="bn")
        if degrade:
            im = im.rotate(random.uniform(-1.5, 1.5), expand=True, fillcolor=255).filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
            im = im.resize((int(im.width * .6), int(im.height * .6)), Image.BILINEAR)  # low-res scan look
        name = f"{i:03d}_{os.path.splitext(os.path.basename(fp))[0]}.png"; im.save(os.path.join(out, name))
        man.write(json.dumps({"id": name, "bucket": bucket, "ref": text, "font": os.path.basename(fp), "img": name}, ensure_ascii=False) + "\n")
