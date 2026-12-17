#!/usr/bin/env python3
"""Printed Bangla training lines (anti printed-regression + digits). Text: Bangladeshi-register LLM SFT answers + BN-HTRd train refs
+ synthetic numeric lines. Any chunk containing a juktakkhor test seed word is dropped (keeps printed eval clean)."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "finetune"))
from bn_integrity import eligible_rows
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import json, random, re, os, sys, unicodedata, glob
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
OUT = str(_DATA / "train" / "printed_lines"); os.makedirs(OUT + "/lines", exist_ok=True)
FD = str(_REPO / "eval" / "fonts")
FONTS = sorted(glob.glob(FD + "/*.ttf"))
seeds = set()
for l in open(str(_REPO / "eval" / "conjunct_seed_words.tsv"), encoding="utf-8").read().splitlines()[1:]:
    p = l.split("\t")
    if len(p) > 1 and p[1].strip(): seeds.add(unicodedata.normalize("NFC", p[1].strip()))
rng = random.Random(5)
texts = []
for l in open(str(_DATA / "llm" / "train.jsonl"), encoding="utf-8"):
    for m in json.loads(l)["messages"]:
        if m["role"] == "assistant": texts.append(m["content"])
    if len(texts) > 4000: break
for row in eligible_rows(_DATA / "finetune/sft_train.ernie.jsonl"):
    texts.append(row["text_info"][1]["text"])
chunks = []
for t in texts:
    t = re.sub(r"[*#_`>\[\]|]", " ", t)
    for para in re.split(r"[\n]+", t):
        ws = [w for w in para.split() if re.search(r"[\u0980-\u09FF\d]", w)]
        i = 0
        while i < len(ws):
            n = rng.randint(2, 9); c = " ".join(ws[i:i + n]); i += n
            if len(c) < 4 or len(c) > 70: continue
            c = unicodedata.normalize("NFC", c)
            if any(w.strip("।,;:?!()\"'") in seeds for w in c.split()): continue
            chunks.append(c)
rng.shuffle(chunks)
D = "০১২৩৪৫৬৭৮৯"
def bn(n): return "".join(D[int(c)] for c in str(n))
NUM_T = [lambda: f"{bn(rng.randint(1,150))}। " + rng.choice(chunks)[:40],
         lambda: f"{bn(rng.randint(1,31))}/{bn(rng.randint(1,12))}/{bn(rng.randint(1950,2026))}",
         lambda: f"{bn(rng.randint(1,31))} {rng.choice(['জানুয়ারি','ফেব্রুয়ারি','মার্চ','এপ্রিল','মে','জুন','জুলাই','আগস্ট','সেপ্টেম্বর','অক্টোবর','নভেম্বর','ডিসেম্বর'])} {bn(rng.randint(1950,2026))}",
         lambda: f"{rng.choice(['মোট','টাকা','দাম','পরিমাণ','বয়স','ক্রমিক নং','মোবাইল'])}: {bn(rng.randint(0,99999999))}",
         lambda: f"{bn(rng.randint(1,9))} প্রকার, {bn(rng.randint(2,500))} টি, {bn(rng.randint(1,99))}%",
         lambda: " ".join(bn(rng.randint(0, 10**rng.randint(1,6))) for _ in range(rng.randint(2,6)))]
recs = []
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
for k in range(N):
    txt = rng.choice(NUM_T)() if rng.random() < .35 else chunks[k % len(chunks)]
    txt = unicodedata.normalize("NFC", txt.strip())
    fp = rng.choice(FONTS); size = rng.randint(28, 52)
    f = ImageFont.truetype(fp, size, layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = f.getbbox(txt)
    pad = rng.randint(6, 20)
    im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), rng.randint(225, 255))
    ImageDraw.Draw(im).text((pad - l, pad - t), txt, font=f, fill=rng.randint(0, 70))
    cond = "clean"
    if rng.random() < .5:
        cond = "degraded"
        im = im.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=int(np.asarray(im)[0, 0])).filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.1)))
        a = np.asarray(im).astype(np.float32)
        if rng.random() < .5: a = 255 - (255 - a) * rng.uniform(.35, .8)   # faint print
        a += np.random.default_rng(k).normal(0, rng.uniform(2, 9), a.shape)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    rid = f"pr_{k:05d}"
    im.convert("RGB").save(f"{OUT}/lines/{rid}.jpg", quality=rng.randint(70, 95))
    recs.append(dict(id=rid, img=f"lines/{rid}.jpg", kind="line", condition=cond, font=os.path.basename(fp), ref=txt, sample=["printed_synth"]))
with open(OUT + "/manifest.jsonl", "w", encoding="utf-8") as fo:
    for r in recs: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("printed", len(recs), "chunks", len(chunks), "seeds", len(seeds))
