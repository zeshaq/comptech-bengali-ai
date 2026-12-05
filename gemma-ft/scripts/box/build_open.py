from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[3]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
import json, random, collections, pandas as pd, sys
sys.path.insert(0, str(_REPO / "gemma-ft" / "scripts" / "box")); from lex import *
R = str(_DATA / "llm" / "raw") + "/"; OUT = str(_DATA / "llm" / "open_filtered.jsonl")
stats = collections.Counter(); rows = []
def check(src, p, r, minlen=1):
    p, r = str(p).strip(), str(r).strip()
    if not p or not r or len(r) < minlen or len(r) > 4000 or len(p) > 3000: stats[src, "len"] += 1; return
    if kol_hits(p + " " + r): stats[src, "kolkata"] += 1; return
    if other(p + r) or pct_bn(r) < 0.6: stats[src, "script"] += 1; return
    if rep4(r) > 0.3: stats[src, "repeat"] += 1; return
    ov = overlaps_eval(p, r)
    if ov: stats[src, "eval_overlap_" + ov] += 1; return
    stats[src, "kept"] += 1
    return dict(messages=[{"role": "user", "content": p}, {"role": "assistant", "content": r}], src=src, bd=bd_hits(r))
a = pd.read_parquet(R + "aya_train.parquet"); a = a[a.language_code == "ben"]
aya = [x for x in (check("aya_dataset", r.inputs, r.targets) for r in a.itertuples()) if x]
c = pd.read_csv(R + "Bangla_INST_400K.csv").sample(frac=1, random_state=42)
bi = []
for r in c.head(40000).itertuples():
    x = check("bangla_instruct", r.instruction, r.response, minlen=20)
    if x: bi.append(x)
rng = random.Random(42)
bd = [x for x in bi if x["bd"] > 0]; nbd = [x for x in bi if x["bd"] == 0]
sel = bd[:1200] + nbd[:1800]
seen = set(); final = []
for x in aya + sel:
    k = " ".join(norm(x["messages"][0]["content"]))[:200]
    if k in seen: stats[x["src"], "dup"] += 1; continue
    seen.add(k); final.append(x)
with open(OUT, "w", encoding="utf-8") as f:
    for x in final: f.write(json.dumps(x, ensure_ascii=False) + "\n")
print({f"{a}|{b}": v for (a, b), v in sorted(stats.items())})
print("aya kept", len(aya), "bangla_instruct pool", len(bi), "(bd-marked", len(bd), ") selected", len(sel), "final", len(final))
json.dump({f"{a}|{b}": v for (a, b), v in sorted(stats.items())}, open(OUT.replace(".jsonl", "_stats.json"), "w"), indent=1)
