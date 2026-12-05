#!/usr/bin/env python3
"""BanglaWriting (CC BY-NC 3.0, EVAL ONLY) -> line-level unseen-writer test set.
Group labelme word boxes into lines by vertical overlap, crop union box from RAW image."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import json, glob, os, sys, unicodedata
from PIL import Image
sys.path.insert(0, str(_REPO / "eval"))
from gcer import norm
SRC = str(_DATA / "BanglaWriting")
OUT = str(_DATA / "testsets" / "bw_lines")
os.makedirs(OUT + "/lines", exist_ok=True)
man = open(OUT + "/manifest.jsonl", "w", encoding="utf-8")
n = skipped = 0
for jf in sorted(glob.glob(SRC + "/*.json")):
    pid = os.path.basename(jf)[:-5]
    writer, age, gender = pid.split("_")
    d = json.load(open(jf))
    img = Image.open(jf[:-5] + ".jpg").convert("RGB")
    W, H = img.size
    import numpy as np
    BG = tuple(int(v) for v in np.percentile(np.asarray(img).reshape(-1, 3)[::7], 88, axis=0))
    words = []
    for s in d["shapes"]:
        (x0, y0), (x1, y1) = s["points"][0], s["points"][-1]
        x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
        lab = (s["label"] or "").strip()
        words.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, cy=(y0 + y1) / 2, h=y1 - y0, t=lab))
    words.sort(key=lambda w: w["x0"])
    lines = []
    for w in words:
        best, bd = None, 1e9
        for L in lines:
            last = L["ws"][-1]
            if last["x1"] > w["x0"] + 0.5 * (w["x1"] - w["x0"]):
                continue  # overlaps horizontally with this line's tail -> different line
            dy = abs(last["cy"] - w["cy"])
            if dy < 0.55 * max(w["h"], last["h"]) and dy < bd:
                best, bd = L, dy
        if best is None:
            lines.append(dict(ws=[w]))
        else:
            best["ws"].append(w)
    for L in lines:
        L["cy"] = sum(x["cy"] for x in L["ws"]) / len(L["ws"])
        L["y0"] = min(x["y0"] for x in L["ws"]); L["y1"] = max(x["y1"] for x in L["ws"])
    lines.sort(key=lambda L: L["cy"])
    for i, L in enumerate(lines, 1):
        ws = sorted(L["ws"], key=lambda w: w["x0"])
        # strike-outs / illegible labels in BanglaWriting are marked with symbols; drop lines with any non-Bangla-ish label
        txt = " ".join(w["t"] for w in ws)
        bad = any(not w["t"] or any(c in w["t"] for c in "#*?$@") for w in ws)
        if bad or len(ws) < 3:
            skipped += 1; continue
        x0 = max(0, min(w["x0"] for w in ws) - 6); x1 = min(W, max(w["x1"] for w in ws) + 6)
        y0 = max(0, L["y0"] - 6); y1 = min(H, L["y1"] + 6)
        crop = img.crop((int(x0), int(y0), int(x1), int(y1)))
        bg = Image.new("RGB", crop.size, BG)
        for w in ws:
            bx = (int(w["x0"] - x0 - 5), int(w["y0"] - y0 - 5), int(w["x1"] - x0 + 5), int(w["y1"] - y0 + 5))
            bg.paste(crop.crop(bx), bx[:2])
        crop = bg
        rid = f"bw_{pid}_{i}"
        crop.save(f"{OUT}/lines/{rid}.jpg", quality=92)
        man.write(json.dumps(dict(id=rid, img=f"lines/{rid}.jpg", kind="line", condition="handwritten", font=f"bw-writer-{writer}",
                                  bucket="", ref=unicodedata.normalize("NFC", txt), classes=[], class_str="", n_conj=0, sample=["bw_line"],
                                  page=pid, writer=writer, age=age, gender=gender, width=crop.size[0], height=crop.size[1]), ensure_ascii=False) + "\n")
        n += 1
print("lines", n, "skipped", skipped)
man.close()
import random
random.seed(7)
recs = [json.loads(l) for l in open(OUT + "/manifest.jsonl", encoding="utf-8")]
by = {}
for r in recs: by.setdefault(r["writer"], []).append(r)
sub = []
for w in sorted(by, key=int):
    rs = by[w]; random.shuffle(rs); sub += sorted(rs[:4], key=lambda r: r["id"])
os.replace(OUT + "/manifest.jsonl", OUT + "/manifest_all.jsonl")
with open(OUT + "/manifest.jsonl", "w", encoding="utf-8") as f:
    for r in sub: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("subset", len(sub), "writers", len(by))
