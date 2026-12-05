#!/usr/bin/env python3
"""Run Tesseract (Bengali) on a handwriting test-set manifest and write jsonl."""
import json, subprocess, sys, time, os, tempfile, concurrent.futures as cf
from pathlib import Path
from PIL import Image

_REPO = Path(__file__).resolve().parent.parent
_DATA = Path(os.environ.get("DATA_ROOT", _REPO / "data"))
TS = os.environ.get("TESSDATA_BEST", "/usr/share/tesseract-ocr/5/tessdata_best")
D = Path(sys.argv[1] if len(sys.argv) > 1 else _DATA / "hwtestset")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else _DATA / "hw-tesseract-best.jsonl")
os.environ["OMP_THREAD_LIMIT"] = "1"
recs = [json.loads(l) for l in open(D / "manifest.jsonl", encoding="utf-8")]

def run(r):
    psm = 7 if r["kind"] == "line" else 8
    im = Image.open(D / r["img"]).convert("L")
    H = 48 if r["kind"] == "line" else 56
    w = max(8, int(im.width * H / im.height))
    im = im.resize((w, H), Image.LANCZOS)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False, dir="/tmp") as t:
        p_ = t.name
    im.save(p_)
    try:
        p = subprocess.run(["tesseract", p_, "stdout", "-l", "ben", "--tessdata-dir", TS, "--psm", str(psm)],
                           capture_output=True, text=True, timeout=60)
        out = (p.stdout or "").strip().replace("\n", " ")
    except subprocess.TimeoutExpired:
        out = ""
    if not out:
        try:
            p = subprocess.run(["tesseract", str(D / r["img"]), "stdout", "-l", "ben", "--tessdata-dir", TS, "--psm", "6"],
                               capture_output=True, text=True, timeout=90)
            out = (p.stdout or "").strip().replace("\n", " ")
        except subprocess.TimeoutExpired:
            out = ""
    os.remove(p_)
    return out

t0 = time.time()
with cf.ThreadPoolExecutor(6) as ex:
    hyps = list(ex.map(run, recs))
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    for r, h in zip(recs, hyps):
        f.write(json.dumps({**r, "hyp": h, "engine": "tesseract-best"}, ensure_ascii=False) + "\n")
print("done", len(recs), "->", OUT, "in", round(time.time() - t0, 1), "s")
