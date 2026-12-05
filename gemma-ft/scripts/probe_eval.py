from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
"""Held-out register probes: 3 samples each at T=0.3 (+1 greedy), count Kolkata vs BD lexicon hits. Env: OUTDIR, SERVED, BASE."""
import os, json, re, concurrent.futures as cf
import eval_llm as E
P = json.load(open(os.path.join(E.SCRIPTS, "probe_prompts.json"), encoding="utf-8"))
KOL = E.KOL + [r"তেষ্টা", r"পিসি", r"জেঠু", r"জেঠিমা", r"কাকু", r"বৌদি", r"দিদিমা", r"ঠাকুমা", r"দাদু", r"জামাইবাবু", r"দিদি", r"লুচি"]
def hits(pats, t): return [m for p in pats for m in re.findall(E.BNW % p, t)]
jobs = [(p, s) for p in P for s in range(4)]
def one(x):
    p, s = x
    t, ct, pt = E.chat([{"role": "user", "content": p["prompt"]}], max_tokens=800, temperature=0.0 if s == 0 else 0.3)
    t = E.strip_think(t)
    return dict(id=p["id"], cat=p["cat"], sample=s, response=t, kol=hits(KOL, t), bd=len(hits(E.BDM, t)))
with cf.ThreadPoolExecutor(16) as ex: res = list(ex.map(one, jobs))
n = len(res); slips = sum(1 for r in res if r["kol"])
summ = dict(n=n, responses_with_slip=slips, slip_rate=slips / n, kol_tokens=sum(len(r["kol"]) for r in res), bd_tokens=sum(r["bd"] for r in res),
            by_cat={c: dict(n=sum(1 for r in res if r["cat"] == c), slips=sum(1 for r in res if r["cat"] == c and r["kol"])) for c in sorted({r["cat"] for r in res})},
            words={})
from collections import Counter
summ["words"] = dict(Counter(w for r in res for w in r["kol"]).most_common())
json.dump(dict(summary=summ, rows=res), open(os.path.join(E.OUT, "probes.json"), "w"), ensure_ascii=False, indent=1)
E.log("probes", summ)
