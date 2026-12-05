#!/usr/bin/env python3
"""Grapheme-cluster (akshara) error rate + conjunct (juktakkhor) recall for Bengali OCR.

Usage:
  python gcer.py ref.txt hyp.txt            # line-aligned files
  python gcer.py --jsonl pairs.jsonl        # {"id","ref","hyp"} per line
Outputs: CER (code points), GER (grapheme clusters), WER, conjunct recall by class.
Stdlib only. Text is NFC-normalised, whitespace collapsed, danda forms unified first.
"""
import re, sys, json, unicodedata
from collections import Counter

VIRAMA = "\u09CD"
CONS = "\u0995-\u09B9\u09DC\u09DD\u09DF\u09CE"      # ক..হ, ড় ঢ় য় , ৎ
C_UNIT = f"[{CONS}]\u09BC?"
MATRA = "[\u09BE-\u09CC\u09D7\u09E2\u09E3]"          # া ি ী ু ূ ৃ ৄ ে ৈ ো ৌ ৗ
SIGN = "[\u0981\u0982\u0983]"                       # ঁ ং ঃ
ZW = "[\u200C\u200D]"
CLUSTER = re.compile(
    rf"(?:{C_UNIT}(?:{VIRAMA}{ZW}?{C_UNIT})*(?:{VIRAMA}{ZW}?)?{MATRA}*{SIGN}*"   # consonant cluster (+ trailing hasanta)
    rf"|[\u0985-\u0994]{MATRA}?{SIGN}*"                                               # independent vowel
    rf"|[\u09E6-\u09EF]|\S)", re.S)

def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\u09F7", "\u0964")                # ৷ -> ।
    return re.sub(r"\s+", " ", s).strip()

def seg(s: str):
    out = []
    for w_i, w in enumerate(s.split(" ")):
        if w_i: out.append(" ")
        out.extend(CLUSTER.findall(w))
    return out

def conj_class(c: str):
    """Classify a cluster if it is a conjunct (>=2 consonants joined by hasanta).
    Priority: reph (র্ first) > 3+consonant (e.g. ন্ত্র ষ্ট্র স্থ্য জ্জ্ব ক্ষ্ম) > ya-phala (্য last) > ra-phala (্র last) > other-2c."""
    cons = re.findall(f"[{CONS}]", c)
    if len(cons) < 2 or VIRAMA not in c:
        return None
    if c.startswith("\u09B0" + VIRAMA):
        return "reph"
    if len(cons) >= 3:
        return "3+consonant"
    if re.search("\u09CD\u09AF[^\u0995-\u09B9]*$", c):
        return "ya-phala"
    if re.search("\u09CD\u09B0[^\u0995-\u09B9]*$", c):
        return "ra-phala"
    return "other-2c"

def levenshtein_ops(a, b):
    """Return (distance, list of (ref_idx, ok)) via DP with backtrace over sequences a(ref), b(hyp)."""
    n, m = len(a), len(b)
    D = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): D[i][0] = i
    for j in range(m+1): D[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            D[i][j] = min(D[i-1][j]+1, D[i][j-1]+1, D[i-1][j-1]+(a[i-1] != b[j-1]))
    ok = [False]*n; i, j = n, m
    while i > 0 and j > 0:
        if D[i][j] == D[i-1][j-1] + (a[i-1] != b[j-1]):
            ok[i-1] = (a[i-1] == b[j-1]); i -= 1; j -= 1
        elif D[i][j] == D[i-1][j] + 1: i -= 1
        else: j -= 1
    return D[n][m], ok

def evaluate(pairs):
    tot = Counter(); conj_tot = Counter(); conj_ok = Counter(); confusions = Counter()
    for ref, hyp in pairs:
        ref, hyp = norm(ref), norm(hyp)
        d_c, _ = levenshtein_ops(list(ref), list(hyp)); tot["cp_err"] += d_c; tot["cp_ref"] += len(ref)
        rs, hs = seg(ref), seg(hyp)
        d_g, ok = levenshtein_ops(rs, hs); tot["g_err"] += d_g; tot["g_ref"] += len(rs)
        d_w, _ = levenshtein_ops(ref.split(), hyp.split()); tot["w_err"] += d_w; tot["w_ref"] += len(ref.split())
        for c, good in zip(rs, ok):
            k = conj_class(c)
            if k:
                conj_tot[k] += 1; conj_ok[k] += good
                if not good: confusions[c] += 1
    r = {"CER_%": 100*tot["cp_err"]/max(1, tot["cp_ref"]),
         "GER_%": 100*tot["g_err"]/max(1, tot["g_ref"]),
         "WER_%": 100*tot["w_err"]/max(1, tot["w_ref"]),
         "conjunct_recall_%": {k: 100*conj_ok[k]/conj_tot[k] for k in conj_tot},
         "conjunct_n": dict(conj_tot),
         "conjunct_recall_all_%": 100*sum(conj_ok.values())/max(1, sum(conj_tot.values())),
         "top_missed_conjuncts": confusions.most_common(15)}
    return r

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--jsonl":
        pairs = [(j["ref"], j["hyp"]) for j in map(json.loads, open(sys.argv[2], encoding="utf-8"))]
    else:
        pairs = list(zip(open(sys.argv[1], encoding="utf-8").read().splitlines(),
                         open(sys.argv[2], encoding="utf-8").read().splitlines()))
    print(json.dumps(evaluate(pairs), ensure_ascii=False, indent=2))
