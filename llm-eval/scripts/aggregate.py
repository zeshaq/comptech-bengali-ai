from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
import json, glob, os, statistics as st, collections, math
G = str(_DATA / "llm-eval" / "gen")
models = sorted(d for d in os.listdir(G) if os.path.exists(f"{G}/{d}/summary.json"))
S = {m: json.load(open(f"{G}/{m}/summary.json")) for m in models}
C = {m: json.load(open(f"{G}/{m}/custom.json")) for m in models}
def ci(p, n): return 1.96 * math.sqrt(p * (1 - p) / n)
out = {}
for m in models:
    s = S[m]; r = dict(model=m)
    for k in ("belebele_ben", "globalmmlu_bn", "mmmlu_bnbd", "titulm_bnmmlu"):
        r[k] = s[k]["acc"] * 100; r[k + "_ci"] = ci(s[k]["acc"], s[k]["n"]) * 100; r[k + "_unp"] = s[k]["unparsed"] * 100
    r["indicqa_f1"] = s["indicqa_bn"]["f1"] * 100; r["indicqa_em"] = s["indicqa_bn"]["em"] * 100
    r["tok_per_word"] = s["tokenizer"]["tokens_per_word"]; r["tok_per_char"] = s["tokenizer"]["tokens_per_char"]
    r["out_tok_per_word"] = s["custom_tokens_per_word"]
    th = s["throughput"]; sg = th["single"]
    r["single_tps"] = st.mean(x["tps"] for x in sg) if sg else float("nan"); r["ttft"] = st.mean(x["ttft"] for x in sg) if sg else float("nan")
    r["b16_tps"] = th["batch16"]["tps"]; r["b64_tps"] = th["batch64"]["tps"]
    c = C[m]; a = [x["auto"] for x in c]
    # script purity only for non-banglish prompts
    pure = [x["auto"]["pct_bn"] for x in c if x["cat"] != "banglish"]
    r["pct_bn"] = 100 * st.mean(pure)
    r["other_script_items"] = sum(1 for x in c if x["auto"]["other_script"] > 0)
    r["other_script_chars"] = sum(x["auto"]["other_script"] for x in c)
    r["kolkata_hits"] = sum(x["auto"]["kolkata_hits"] for x in c); r["kolkata_items"] = sum(1 for x in c if x["auto"]["kolkata_hits"] > 0)
    r["bd_hits"] = sum(x["auto"]["bd_hits"] for x in c)
    voc = [x for x in c if x["cat"] in ("vocab", "islamic", "letter", "misc")]
    r["avoid_viol_items"] = sum(1 for x in c if x["auto"]["avoid_violations"])
    ex = [x["auto"]["expect_ok"] for x in c if x["auto"]["expect_ok"] is not None] + [x["auto"]["expect_any_ok"] for x in c if x["auto"]["expect_any_ok"] is not None]
    r["expect_pass"] = 100 * sum(ex) / len(ex) if ex else float("nan"); r["expect_n"] = len(ex)
    mu = [x["auto"]["must_ok"] for x in c if x["auto"]["must_ok"] is not None]
    r["fact_must"] = 100 * st.mean(mu) if mu else float("nan")
    r["empty"] = sum(1 for x in c if not x["response"].strip()); r["repetitive"] = sum(1 for x in c if x["auto"]["repetition"] > 0.3)
    r["resp_words"] = st.mean(x["auto"]["words"] for x in c)
    out[m] = r
# judge
J = collections.defaultdict(dict)  # judge -> model -> dims
for f in glob.glob(f"{G}/_judge/judge_*.json"):
    rows = json.load(open(f)); jn = rows[0]["judge"] if rows else os.path.basename(f)
    by = collections.defaultdict(list); cat = collections.defaultdict(lambda: collections.defaultdict(list))
    unp = collections.Counter()
    for x in rows:
        if x["score"] is None: unp[x["model"]] += 1; continue
        by[x["model"]].append(x["score"]); 
        sc = x["score"]
        try: cat[x["model"]][x["cat"]].append(sum(float(sc[k]) for k in ("bd_naturalness", "accuracy", "fluency", "register")) / 4)
        except Exception: pass
    for m, L in by.items():
        d = {k: st.mean(float(s[k]) for s in L if k in s) for k in ("bd_naturalness", "accuracy", "fluency", "register")}
        d["overall"] = st.mean(d.values()); d["n"] = len(L); d["unparsed"] = unp[m]
        d["bycat"] = {k: st.mean(v) for k, v in cat[m].items()}
        J[jn][m] = d
json.dump(dict(auto=out, judge=J), open(str(_DATA / "llm-eval" / "aggregate.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, indent=1)[:6000]); print(json.dumps(J, indent=1)[:3000])
