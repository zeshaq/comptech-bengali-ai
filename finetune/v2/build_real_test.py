#!/usr/bin/env python3
"""Build a real-document line test set (evaluation only) from page-level ground truth.

Crops the scan service's line boxes (out/<page>.json: angle + box_deskewed) for each ground-truth line.
Usage: build_real_test.py SCANS_DIR OUT_DIR GT_JSON [ID_PREFIX]
  SCANS_DIR holds render/<page>.jpg (or the source PDFs), out/<page>.json and GT_JSON.
"""
import json, sys, os, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scan-service" / "app"))
from segment import deskew_full
U = sys.argv[1]; OUT = sys.argv[2]; GT = sys.argv[3]
PREFIX = sys.argv[4] if len(sys.argv) > 4 else os.path.basename(OUT.rstrip("/"))
OUT = OUT; os.makedirs(OUT + "/lines", exist_ok=True)
gt = json.load(open(U + "/" + GT)); man = open(OUT + "/manifest.jsonl", "w", encoding="utf-8"); n = 0
for k, g in enumerate(gt):
    p = json.load(open(f"{U}/out/{g['page']}.json")); W, H = p["width"], p["height"]
    if "box" in g: L = next((l for l in p["lines"] if l["i"] == g["box"]), None)
    else:
        pt = (g["x"] * W, g["y"] * H); best = None
        for l in p["lines"]:
            poly = np.array(l["poly"], np.float32)
            if cv2.pointPolygonTest(poly, pt, False) >= 0:
                d = abs(poly[:, 1].mean() - pt[1])
                if best is None or d < best[0]: best = (d, l)
        L = best[1] if best else None
    if L is None: print("no box", g); continue
    img = cv2.imread(f"{U}/render/{g['page']}.jpg")
    if img.shape[1] != W or img.shape[0] != H:
        import pypdfium2 as pdfium, glob as _g
        doc, pg = g["page"].rsplit("_", 1)
        pdf = pdfium.PdfDocument(sorted(_g.glob(f"{U}/{doc}*.pdf"))[0])
        img = cv2.cvtColor(np.asarray(pdf[int(pg) - 1].render(scale=300 / 72).to_pil().convert("RGB")), cv2.COLOR_RGB2BGR)
        assert img.shape[1] == W and img.shape[0] == H, (img.shape, W, H)
    rot = deskew_full(img, p["angle"]); x0, y0, x1, y1 = L["box_deskewed"]
    rid = f"{PREFIX}_{k:03d}"; cv2.imwrite(f"{OUT}/lines/{rid}.jpg", rot[y0:y1, x0:x1])
    man.write(json.dumps(dict(id=rid, img=f"lines/{rid}.jpg", kind="line", condition="handwritten", font="real", ref=g["text"], page=g["page"],
                              gt_conf=g.get("conf"), cat=g.get("cat", "real"), v1_service_hyp=L["text"], classes=[], class_str="", n_conj=0, sample=["real"]), ensure_ascii=False) + "\n"); n += 1
print("lines", n)
