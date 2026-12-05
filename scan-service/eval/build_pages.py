"""Held-out BN-HTRd test pages (75): page image + page GT (all xlsx lines in order, joined by newline)
+ GT line-crop list (for the 'oracle segmentation' baseline)."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import sys, os, json, collections, glob, re
sys.path.insert(0, str(_REPO / "eval")); sys.path.insert(0, str(_REPO / "eval"))
import openpyxl
from gcer import norm
ROOT = str(_DATA / "BN-HTRd" / "Dataset")
OUT = str(_DATA / "eval-pages")
ids = open(str(_REPO / "eval" / "test_split_page_ids.txt")).read().split()
def clean(s):
    s = norm(s); s = re.sub(r"\s+([,.;:?!।)\]”’])", r"\1", s); return re.sub(r"([(\[“‘])\s+", r"\1", s)
os.makedirs(OUT, exist_ok=True)
man = []
for pid in ids:
    folder = pid.split("_")[0]
    img = None
    for ext in ("jpg", "JPG", "png", "PNG", "jpeg"):
        c = f"{ROOT}/{folder}/{pid}.{ext}"
        if os.path.exists(c): img = c; break
    if not img: print("NO IMG", pid); continue
    ws = openpyxl.load_workbook(f"{ROOT}/{folder}/{folder}.xlsx", read_only=True).active
    byline = collections.defaultdict(list)
    for r in list(ws.iter_rows(values_only=True))[1:]:
        if not r or not r[0] or r[1] is None: continue
        p = str(r[0]).strip().split("_")
        if len(p) != 4 or "_".join(p[:2]) != pid: continue
        try: byline[int(p[2])].append((int(p[3]), str(r[1])))
        except ValueError: pass
    lines = []
    for L in sorted(byline):
        ref = clean(" ".join(w for _, w in sorted(byline[L])))
        crop = f"{ROOT}/{folder}/Lines/{pid}/{pid}_{L}.jpg"
        lines.append({"L": L, "ref": ref, "crop": crop if os.path.exists(crop) else None})
    dst = f"{OUT}/{pid}{os.path.splitext(img)[1].lower()}"
    if not os.path.exists(dst): os.link(img, dst) if os.stat(img).st_dev == os.stat(OUT).st_dev else __import__("shutil").copy(img, dst)
    man.append({"page": pid, "img": os.path.basename(dst), "ref": "\n".join(l["ref"] for l in lines), "n_lines": len(lines), "lines": lines})
json.dump(man, open(f"{OUT}/../pages_manifest.json", "w"), ensure_ascii=False, indent=0)
print(len(man), "pages", sum(m["n_lines"] for m in man), "lines", sum(1 for m in man for l in m["lines"] if l["crop"]), "with crops")
