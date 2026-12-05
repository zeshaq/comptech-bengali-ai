#!/usr/bin/env python3
"""Faint / low-contrast / blurred copies of BN-HTRd TRAIN lines (same labels) to teach reading faint ink instead of inventing text."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import json, random, os, cv2, numpy as np
SRC = str(_DATA / "finetune"); OUT = str(_DATA / "train" / "bnhtrd_faint"); os.makedirs(OUT + "/lines", exist_ok=True)
rng = random.Random(3)
recs = [json.loads(l) for l in open(SRC + "/sft_train.ernie.jsonl", encoding="utf-8")]
rng.shuffle(recs); out = []
for k, r in enumerate(recs[:2500]):
    g = cv2.imread(SRC + "/" + r["image_info"][0]["image_url"], cv2.IMREAD_GRAYSCALE)
    if g is None: continue
    a = g.astype(np.float32); bg = np.percentile(a, 90)
    a = bg - (bg - a) * rng.uniform(.2, .55)            # fade ink toward background
    a = a * rng.uniform(.8, 1.0) + rng.uniform(0, 30)     # paper tone
    if rng.random() < .5: a = cv2.GaussianBlur(a, (0, 0), rng.uniform(.6, 1.6))
    if rng.random() < .4:  # downscale (low-res phone photo)
        s = rng.uniform(.4, .7); h, w = a.shape
        a = cv2.resize(cv2.resize(a, (max(8, int(w * s)), max(8, int(h * s)))), (w, h))
    a += np.random.default_rng(k).normal(0, rng.uniform(2, 8), a.shape)
    rid = f"faint_{k:05d}"
    cv2.imwrite(f"{OUT}/lines/{rid}.jpg", np.clip(a, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 90)])
    out.append(dict(id=rid, img=f"lines/{rid}.jpg", ref=r["text_info"][1]["text"], page=r["meta"]["page"], sample=["bnhtrd_faint"]))
with open(OUT + "/manifest.jsonl", "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("faint", len(out))
