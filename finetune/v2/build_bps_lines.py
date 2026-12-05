#!/usr/bin/env python3
"""BPS2025 (CC BY 4.0) isolated glyphs -> synthetic handwritten digit/letter lines.
Writer = sheet id imgN. Writer-disjoint split: N % 5 == 0 -> test, else train (all orig splits pooled)."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import glob, os, re, random, json, sys, unicodedata
import numpy as np, cv2
R = str(_DATA / "BPS2025" / "Raw data")
CH = list("অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ") + ["ড়", "ঢ়", "য়", "ৎ", "ং", "ঃ", "ঁ"] + list("১২৩৪৫৬৭৮৯০")
assert len(CH) == 60, len(CH)
VOW = set(range(0, 11)); CONS = set(range(11, 46)) - {46}; DIG = list(range(50, 60))
def glyph(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None: return None
    h, w = g.shape
    _, b = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    keep = np.zeros_like(b)
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < 12: continue
        if x <= 1 or y <= 1 or x + ww >= w - 1 or y + hh >= h - 1:
            if ww > 0.6 * w or hh > 0.6 * h or a < 150: continue  # grid lines / border junk
        keep[lab == i] = 255
    ys, xs = np.nonzero(keep)
    if len(xs) < 30: return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    m = keep[y0:y1, x0:x1] > 0
    gi = g[y0:y1, x0:x1].astype(np.float32)
    alpha = np.where(m, np.clip((255 - gi) / 255 * 1.6, 0.35, 1.0), 0)  # ink opacity
    return alpha
def load(split_test):
    W = {}
    for f in glob.glob(f"{R}/*/*/*"):
        m = re.match(r"img(\d+)", os.path.basename(f)); n = int(m.group(1))
        if (n % 5 == 0) != split_test: continue
        c = int(os.path.basename(os.path.dirname(f)))
        W.setdefault(n, {}).setdefault(c, []).append(f)
    return W
def token(rng, kind):
    if kind == "num":
        L = rng.choice([1, 2, 2, 3, 3, 4, 4, 4, 5, 6, 7, 8, 10, 11])
        return [rng.choice(DIG) for _ in range(L)]
    L = rng.randint(1, 5); t = []
    for i in range(L):
        t.append(rng.choice(sorted(CONS)) if (i or rng.random() < .75) else rng.choice(sorted(VOW)))
    if rng.random() < .12: t.append(rng.choice([46, 47, 48]))  # ৎ ং ঃ
    return t
def render(rng, glyphs, toks):
    xh = rng.randint(34, 58); gap = rng.uniform(.05, .2) * xh; sp = rng.uniform(.6, 1.2) * xh
    pieces = []
    for t in toks:
        for i, c in enumerate(t):
            a = glyphs[c]
            s = xh * rng.uniform(.85, 1.15) / max(a.shape[0], 1)
            if c in (47, 48): s *= .7
            a = cv2.resize(a, (max(2, int(a.shape[1] * s)), max(2, int(a.shape[0] * s))), interpolation=cv2.INTER_AREA)
            pieces.append((a, gap if i else (sp if pieces else 0), rng.randint(-4, 4)))
    Wd = int(sum(p[0].shape[1] + p[1] for p in pieces)) + 40; Ht = int(xh * 1.9) + 20
    bgv = rng.randint(185, 245)
    can = np.full((Ht, Wd), bgv, np.float32) + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(1, 6), (Ht, Wd))
    ink = rng.randint(10, 90) if rng.random() < .8 else rng.randint(90, 150)  # some faint ink
    x = 20.0
    for a, g, dy in pieces:
        x += g; h, w = a.shape; y = int((Ht - h) / 2 + dy)
        y = max(0, min(Ht - h, y)); xi = int(x)
        reg = can[y:y + h, xi:xi + w]; can[y:y + h, xi:xi + w] = reg * (1 - a) + ink * a
        x += w
    img = np.clip(can, 0, 255).astype(np.uint8)
    if rng.random() < .3: img = cv2.GaussianBlur(img, (3, 3), rng.uniform(.3, 1.0))
    return img
def text(toks):
    return unicodedata.normalize("NFC", " ".join("".join(CH[c] for c in t) for t in toks))
def build(out, split_test, n_lines, seed):
    rng = random.Random(seed); W = load(split_test); os.makedirs(out + "/lines", exist_ok=True)
    cache = {}; writers = sorted(W); recs = []
    for k in range(n_lines):
        w = rng.choice(writers)
        if w not in cache:
            cache[w] = {c: glyph(rng.choice(fs)) for c, fs in W[w].items()}
            cache[w] = {c: a for c, a in cache[w].items() if a is not None}
        G = cache[w]
        mode = rng.random()
        kinds = ["num"] * rng.randint(1, 4) if mode < .45 else [rng.choice(["num", "let", "let"]) for _ in range(rng.randint(2, 6))]
        toks = [token(rng, kd) for kd in kinds]
        toks = [[c for c in t if c in G] for t in toks]; toks = [t for t in toks if t]
        if not toks: continue
        img = render(rng, G, toks)
        rid = f"bps_{'te' if split_test else 'tr'}_{k:05d}"
        cv2.imwrite(f"{out}/lines/{rid}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)])
        recs.append(dict(id=rid, img=f"lines/{rid}.jpg", kind="line", condition="handwritten", font=f"bps-writer-{w}", bucket="digits" if mode < .45 else "mixed",
                         ref=text(toks), classes=[], class_str="", n_conj=0, sample=["bps_synth"], page=f"bps_{w}", writer=str(w), width=img.shape[1], height=img.shape[0]))
    with open(out + "/manifest.jsonl", "w", encoding="utf-8") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(out, len(recs), "writers", len(writers))
if __name__ == "__main__":
    which = sys.argv[1]
    if which == "test": build(str(_DATA / "testsets" / "bps_lines"), True, 500, 11)
    else: build(str(_DATA / "train" / "bps_lines"), False, int(sys.argv[2]) if len(sys.argv) > 2 else 3500, 12)
