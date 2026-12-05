from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import sys, json
sys.path.insert(0, str(_REPO / "eval")); sys.path.insert(0, str(_REPO / "eval"))
from hw_score import hn
from gcer import evaluate, seg
recs=[json.loads(l) for l in open(sys.argv[1])]
rows=[]
for r in recs:
    s=evaluate([(hn(r["ref"]),hn(r["hyp"]))])
    rows.append((s["GER_%"], r["page"], r["n_lines_ref"], r["n_lines_out"], len(seg(hn(r["ref"]))), len(seg(hn(r["hyp"])))))
rows.sort(reverse=True)
for x in rows[:15]: print("GER %.1f page %s ref_lines %d out_lines %d ref_g %d hyp_g %d"%x)
import statistics; print("median GER", statistics.median(x[0] for x in rows))
