from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[3]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
import json, glob, random, collections, sys
sys.path.insert(0, str(_REPO / "gemma-ft" / "scripts" / "box")); from lex import *
D = str(_DATA / "llm") + "/"
st = collections.Counter(); syn = []; seen = set(); percat = collections.Counter()
for f in sorted(glob.glob(D + "gen/shard*.jsonl")):
    for line in open(f, encoding="utf-8"):
        x = json.loads(line); c = x["cat"]; p = x["p"].strip(); r = x["r"].strip(); j = x.get("judge") or {}
        st[c, "raw"] += 1
        if x.get("finish") != "stop" or not r: st[c, "unfinished"] += 1; continue
        if kol_hits(r): st[c, "kolkata"] += 1; continue
        short_ok = c == "short" and len(r) <= 40
        if other(r) or (pct_bn(r) < 0.75 and not short_ok): st[c, "script"] += 1; continue
        if rep4(r) > 0.2: st[c, "repeat"] += 1; continue
        try: sc = [int(j.get(k, 0)) for k in ("bd_naturalness", "accuracy", "fluency")]
        except Exception: sc = [0, 0, 0]
        if min(sc) < 4: st[c, "judge<4"] += 1; continue
        if overlaps_eval(p, r): st[c, "eval_overlap"] += 1; continue
        k = " ".join(norm(p))[:160]
        if k in seen: st[c, "dup"] += 1; continue
        seen.add(k); st[c, "kept"] += 1
        syn.append(dict(messages=[{"role": "user", "content": p}, {"role": "assistant", "content": r}], src="synthetic-gemma4-31b-fp8", cat=c))
opn = [json.loads(l) for l in open(D + "open_filtered.jsonl", encoding="utf-8")]
for x in opn:
    k = " ".join(norm(x["messages"][0]["content"]))[:160]
    if k in seen: continue
    if overlaps_eval(x["messages"][0]["content"], x["messages"][1]["content"]): st["open", "eval_or_probe_overlap"] += 1; continue
    seen.add(k); syn.append(x)
random.Random(42).shuffle(syn)
nval = min(200, len(syn) // 50)
val, train = syn[:nval], syn[nval:]
for name, rows in (("train", train), ("val", val)):
    with open(D + f"{name}.jsonl", "w", encoding="utf-8") as f:
        for x in rows: f.write(json.dumps(dict(messages=x["messages"], src=x["src"], cat=x.get("cat")), ensure_ascii=False) + "\n")
summ = dict(stats={f"{a}|{b}": v for (a, b), v in sorted(st.items())}, train=len(train), val=len(val),
            by_src=collections.Counter(x["src"] for x in train), by_cat=collections.Counter(x.get("cat") or x["src"] for x in train))
json.dump(summ, open(D + "final_stats.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
