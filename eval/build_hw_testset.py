#!/usr/bin/env python3
"""Build handwritten juktakkhor test sets from BN-HTRd (Mendeley, CC-BY-4.0) held-out test-split pages.
Lines: Lines/<p>/<p>_<L>.jpg, GT = words of line L from <folder>.xlsx joined by spaces.
Words: Words/<p>/<p>_<L>_<W>.JPG, GT = xlsx word.
Tags conjunct classes with juktakkhor-eval/gcer.py."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import sys, os, re, json, random, collections, shutil, unicodedata, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(_REPO / "eval"))
import openpyxl
from PIL import Image
from gcer import norm, seg, conj_class

ROOT = str(_DATA / "BN-HTRd" / "Dataset")
OUT = str(_DATA / "hwtestset")
test_ids = set(open(str(_REPO / "eval" / "test_split_page_ids.txt")).read().split())
random.seed(20261204)
LATIN = re.compile(r"[A-Za-z0-9]")
BN = re.compile(r"[\u0980-\u09FF]")

def clean(s):
    s = norm(s)
    s = re.sub(r"\s+([,.;:?!।)\]”’])", r"\1", s)   # BN-HTRd tokenised: ' ,' -> ','
    s = re.sub(r"([(\[“‘])\s+", r"\1", s)
    return s

def classes_of(text):
    out = []
    for c in seg(text):
        k = conj_class(c)
        if k: out.append({"cluster": c, "class": k})
    return out

lines, words = [], []
miss = 0
bad_ids = []
for folder in sorted(os.listdir(ROOT), key=lambda x: int(x)):
    fx = f"{ROOT}/{folder}/{folder}.xlsx"
    if not os.path.exists(fx): continue
    pages = {p for p in test_ids if p.split("_")[0] == folder}
    if not pages: continue
    ws = openpyxl.load_workbook(fx, read_only=True).active
    byline = collections.defaultdict(list)
    for r in list(ws.iter_rows(values_only=True))[1:]:
        if not r or not r[0] or r[1] is None: continue
        p = str(r[0]).strip().split("_")
        if len(p) != 4: continue
        page = "_".join(p[:2])
        if page in pages:
            try: byline[(page, int(p[2]))].append((int(p[3]), str(r[1])))
            except ValueError: bad_ids.append(r[0])
    for (page, L), ww in sorted(byline.items()):
        ww.sort()
        for wi, w in ww:
            wimg = f"{ROOT}/{folder}/Words/{page}/{page}_{L}_{wi}.JPG"
            if not os.path.exists(wimg):
                wimg = wimg[:-3] + "jpg"
            if os.path.exists(wimg):
                words.append({"id": f"w_{page}_{L}_{wi}", "src": wimg, "ref": clean(w), "page": page})
        limg = f"{ROOT}/{folder}/Lines/{page}/{page}_{L}.jpg"
        if not os.path.exists(limg): miss += 1; continue
        lines.append({"id": f"l_{page}_{L}", "src": limg, "ref": clean(" ".join(w for _, w in ww)), "page": page})
print("bad ids", len(bad_ids), bad_ids[:5]); print("raw lines", len(lines), "raw words", len(words), "missing line imgs", miss)

def ok_text(t, maxlen):
    return t and not LATIN.search(t) and len(BN.findall(t)) >= 1 and (maxlen is None or len(t) <= maxlen)
lines = [r for r in lines if ok_text(r["ref"], 120)]
words = [r for r in words if ok_text(r["ref"], 25) and BN.search(r["ref"])]
for r in lines + words:
    r["classes"] = classes_of(r["ref"]); r["n_conj"] = len(r["classes"])
    r["class_str"] = "+".join(sorted({c["class"] for c in r["classes"]})) or "none"
print("filtered lines", len(lines), "words", len(words))
print("lines with conj", sum(1 for r in lines if r["n_conj"]), "words with conj", sum(1 for r in words if r["n_conj"]))
cc = collections.Counter(c["class"] for r in lines for c in r["classes"]); print("line conj clusters by class", dict(cc))
cc = collections.Counter(c["class"] for r in words for c in r["classes"]); print("word conj clusters by class", dict(cc))

# ---- sampling
sel = {}
def take(pool, n, tag):
    for r in pool[:n]:
        r.setdefault("sample", []).append(tag); sel[r["id"]] = r
# conjunct-rich lines: most conjuncts per line (>=3), cap 1000
rich = sorted([r for r in lines if r["n_conj"] >= 3], key=lambda r: (-r["n_conj"], r["id"]))
take(rich, 1000, "conj_rich_line")
rest = [r for r in lines if r["id"] not in sel]; random.shuffle(rest)
take(rest, 500, "random_line")
# words: stratified by class — up to 250 words per class (primary class = rarest class in word), + random 400
byclass = collections.defaultdict(list)
for r in words:
    for k in {c["class"] for c in r["classes"]}: byclass[k].append(r)
for k, pool in byclass.items():
    pool = sorted(pool, key=lambda r: r["id"]); random.shuffle(pool)
    take(pool, 250, f"conj_word_{k}")
rest = [r for r in words if r["id"] not in sel and r["n_conj"] == 0]; random.shuffle(rest)
take(rest, 400, "random_word_noconj")

shutil.rmtree(OUT, ignore_errors=True); os.makedirs(f"{OUT}/lines"); os.makedirs(f"{OUT}/words")
man = []
for r in sorted(sel.values(), key=lambda r: r["id"]):
    kind = "line" if r["id"].startswith("l_") else "word"
    dst = f"{kind}s/{r['id']}.jpg"
    im = Image.open(r["src"]).convert("RGB"); im.save(f"{OUT}/{dst}", quality=95)
    man.append({"id": r["id"], "img": dst, "kind": kind, "condition": "handwritten", "font": r["page"].split("_")[0] + "(writer-folder)",
                "bucket": r["class_str"], "ref": r["ref"], "classes": r["classes"], "class_str": r["class_str"],
                "n_conj": r["n_conj"], "sample": r["sample"], "page": r["page"], "width": im.size[0], "height": im.size[1]})
with open(f"{OUT}/manifest.jsonl", "w", encoding="utf-8") as f:
    for m in man: f.write(json.dumps(m, ensure_ascii=False) + "\n")
st = {"n": len(man), "lines": sum(m["kind"] == "line" for m in man), "words": sum(m["kind"] == "word" for m in man),
      "test_pages": len({m["page"] for m in man}),
      "conj_clusters": dict(collections.Counter(c["class"] for m in man for c in m["classes"])),
      "by_sample": dict(collections.Counter(s for m in man for s in m["sample"]))}
json.dump(st, open(f"{OUT}/stats.json", "w"), indent=1); print(st)
