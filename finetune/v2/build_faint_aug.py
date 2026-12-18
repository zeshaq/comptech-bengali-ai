#!/usr/bin/env python3
"""Faint / low-contrast / blurred copies of BN-HTRd TRAIN lines (same labels) to teach reading faint ink instead of inventing text."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "finetune"))
from bn_integrity import eligible_rows
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import json, random, os, cv2, numpy as np
SRC = str(_DATA / "finetune")
OUT = _DATA / "train" / "bnhtrd_faint"
rng = random.Random(3)
recs = list(eligible_rows(_DATA / "finetune/sft_train.ernie.jsonl"))
# Sequential names would alias different sources after filtering. Never
# reuse old images or publish a manifest after an unsuccessful write.
OUT.mkdir(mode=0o700, parents=True, exist_ok=False)
(OUT / "lines").mkdir()
rng.shuffle(recs); out = []
for k, r in enumerate(recs[:2500]):
    g = cv2.imread(SRC + "/" + r["image_info"][0]["image_url"], cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError("unreadable source crop")
    a = g.astype(np.float32); bg = np.percentile(a, 90)
    a = bg - (bg - a) * rng.uniform(.2, .55)            # fade ink toward background
    a = a * rng.uniform(.8, 1.0) + rng.uniform(0, 30)     # paper tone
    if rng.random() < .5: a = cv2.GaussianBlur(a, (0, 0), rng.uniform(.6, 1.6))
    if rng.random() < .4:  # downscale (low-res phone photo)
        s = rng.uniform(.4, .7); h, w = a.shape
        a = cv2.resize(cv2.resize(a, (max(8, int(w * s)), max(8, int(h * s)))), (w, h))
    a += np.random.default_rng(k).normal(0, rng.uniform(2, 8), a.shape)
    rid = f"faint_{k:05d}"
    if not cv2.imwrite(f"{OUT}/lines/{rid}.jpg", np.clip(a, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 90)]):
        raise OSError("failed to save faint crop")
    out.append(dict(id=rid, img=f"lines/{rid}.jpg", ref=r["text_info"][1]["text"], page=r["meta"]["page"], sample=["bnhtrd_faint"]))
with (OUT / "manifest.jsonl").open("x", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("faint", len(out))
