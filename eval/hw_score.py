#!/usr/bin/env python3
"""Score handwriting jsonl with gcer.evaluate after handwriting-specific normalisation of both sides:
quote marks removed, spaces before punctuation removed (BN-HTRd refs are tokenised)."""
import sys, json, re, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gcer import evaluate, norm
import html
def strip_html(s):
    s = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</tr>", " ", s or "")
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(s)
def hn(s):
    s = norm(strip_html(s) if "<" in (s or "") else (s or ""))
    s = re.sub(r"[\"“”‘’'`]", "", s)
    s = re.sub(r"\s+([,.;:?!।)\]])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    return s.strip()
def score(recs):
    return evaluate([(hn(r["ref"]), hn(r["hyp"])) for r in recs])
def slices(recs):
    S = {"ALL": recs}
    S["lines_all"] = [r for r in recs if r["kind"] == "line"]
    S["lines_conj_rich"] = [r for r in recs if "conj_rich_line" in r["sample"]]
    S["lines_random"] = [r for r in recs if "random_line" in r["sample"]]
    S["words_all"] = [r for r in recs if r["kind"] == "word"]
    S["words_with_conj"] = [r for r in recs if r["kind"] == "word" and r["n_conj"] > 0]
    S["words_no_conj"] = [r for r in recs if r["kind"] == "word" and r["n_conj"] == 0]
    return S
if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    recs = [json.loads(l) for l in open(src, encoding="utf-8")]
    out = {"engine": recs[0].get("engine"), "n": len(recs), "slices": {}}
    for k, v in slices(recs).items():
        if v: out["slices"][k] = {"n": len(v), **score(v)}
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in out["slices"].items():
        print(f"{k:16s} n={v['n']:5d} CER={v['CER_%']:6.2f} GER={v['GER_%']:6.2f} WER={v['WER_%']:6.2f} conj={v['conjunct_recall_all_%']:6.2f} {({c: round(x,1) for c,x in v['conjunct_recall_%'].items()})}")
