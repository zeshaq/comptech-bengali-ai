#!/usr/bin/env python3
"""Score /eval/results/v2/<tag>-<set>.jsonl (copied to results-v2/). GER/CER/WER/conj via gcer.evaluate with hw_score normalisation;
notes use a form-field normalisation (digits to ASCII, leading numbers/bullets dropped).
Hallucination = share of lines with non-empty output whose character overlap with the truth is < 30%
(overlap = multiset char intersection / max(len ref, len hyp), spaces ignored)."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import json, sys, os, re, collections, glob
sys.path.insert(0, str(_REPO / "eval")); sys.path.insert(0, str(_REPO / "eval"))
from gcer import evaluate, norm
from hw_score import hn
BD = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
def hn_notes(s):
    s = norm(s or "").translate(BD)
    s = re.sub(r"[\"“”‘’'`▪•■]", "", s); s = re.sub(r"^[\s\-–—=>⇒)(\[\]]+", "", s); s = re.sub(r"^\d+\s*[।.]\s*", "", s)
    s = re.sub(r"[\[\]()]", "", s); s = re.sub(r"\s*[-–—]\s*", " - ", s).strip(" -"); s = re.sub(r"\s+([,.;:?!।])", r"\1", s)
    return norm(s)
def overlap(r, h):
    a = collections.Counter(r.replace(" ", "")); b = collections.Counter(h.replace(" ", ""))
    return sum((a & b).values()) / max(1, max(sum(a.values()), sum(b.values())))
D = sys.argv[1] if len(sys.argv) > 1 else str(_DATA / "results-v2")
rows = {}
for f in sorted(glob.glob(D + "/*.jsonl")):
    tag, st = os.path.basename(f)[:-6].split("-", 1)
    recs = [json.loads(l) for l in open(f, encoding="utf-8")]
    N = hn_notes if st in ("notes", "r2") else hn
    pairs = [(N(r["ref"]), N(r.get("hyp", ""))) for r in recs]
    s = evaluate(pairs)
    hall = sum(1 for a, b in pairs if b.strip() and overlap(a, b) < .30) / max(1, len(pairs))
    empty = sum(1 for a, b in pairs if not b.strip()) / max(1, len(pairs))
    rows[(st, tag)] = dict(n=len(pairs), CER=s["CER_%"], GER=s["GER_%"], WER=s["WER_%"], conj=s.get("conjunct_recall_all_%"), hall=100 * hall, empty=100 * empty)
    cats = sorted({r.get("cat") for r in recs if r.get("cat")})
    for cat in cats:
        cp = [(a, b) for (a, b), r in zip(pairs, recs) if r.get("cat") == cat]
        if cp:
            e = evaluate(cp)
            rows[(f"{st}-{cat}", tag)] = dict(
                n=len(cp), CER=e["CER_%"], GER=e["GER_%"], WER=e["WER_%"],
                conj=e.get("conjunct_recall_all_%"),
                hall=100 * sum(1 for a, b in cp if b.strip() and overlap(a, b) < .3) / len(cp),
                empty=0,
            )
    if st == "bps":  # digits-only lines
        dp = [(a, b) for (a, b), r in zip(pairs, recs) if r.get("bucket") == "digits"]
        if dp: rows[("bps-digits", tag)] = dict(n=len(dp), **{k: v for k, v in zip(["CER", "GER", "WER"], [evaluate(dp)[x] for x in ["CER_%", "GER_%", "WER_%"]])}, conj=None, hall=100 * sum(1 for a, b in dp if b.strip() and overlap(a, b) < .3) / len(dp), empty=0)
# pooled real lines (notes + r2)
for tag in sorted({k[1] for k in rows}):
    P = []
    for st in ("notes", "r2"):
        f = f"{D}/{tag}-{st}.jsonl"
        if os.path.exists(f):
            P += [(hn_notes(json.loads(l)["ref"]), hn_notes(json.loads(l).get("hyp", ""))) for l in open(f, encoding="utf-8")]
    if len(P) == 170:
        e = evaluate(P); h = sum(1 for a, b in P if b.strip() and overlap(a, b) < .3)
        rows[("real-170", tag)] = dict(n=len(P), CER=e["CER_%"], GER=e["GER_%"], WER=e["WER_%"], conj=e.get("conjunct_recall_all_%"), hall=100 * h / len(P), empty=0, hall_n=h)
json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()}, open(D + "/scores.json", "w"), indent=1)
print(f"{'set':12s} {'model':5s} {'n':>5s} {'CER':>6s} {'GER':>6s} {'WER':>6s} {'conj':>6s} {'hall%':>6s} {'empty%':>6s}")
for k in sorted(rows):
    v = rows[k]; c = f"{v['conj']:6.2f}" if v["conj"] is not None else "   -  "
    print(f"{k[0]:12s} {k[1]:5s} {v['n']:5d} {v['CER']:6.2f} {v['GER']:6.2f} {v['WER']:6.2f} {c} {v['hall']:6.2f} {v['empty']:6.2f}")
