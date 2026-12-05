from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[3]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
import json, os, collections, statistics as st
R = str(_DATA / "llm-results") + "/"
M = {"base": "gemma4-31b-fp8-rerun", "ft": "gemma4-31b-bnbd-ft"}
out = {}
for k, m in M.items():
    d = R + m + "/"
    s = json.load(open(d + "summary.json")); c = json.load(open(d + "custom.json"))
    p = json.load(open(d + "probes.json"))["summary"] if os.path.exists(d + "probes.json") else None
    a = [r["auto"] for r in c]
    if os.path.exists(d + "probes.json"):
        import re, sys
        sys.path.insert(0, str(_REPO / "llm-eval" / "scripts"))
        rows = json.load(open(d + "probes.json"))["rows"]
        EK = [r"জল(?:ের|ে|কে)?", r"স্নান(?:ের|ে|কে)?", r"নমস্কার", r"প্রণাম", r"ঈশ্বর(?:ের|কে)?", r"ভগবান(?:ের|কে)?", r"উপবাস(?:ের|ে)?", r"লঙ্কা", r"মাসিমা", r"মাসি", r"পিসিমা", r"কাকিমা", r"রুপি", r"ঠাকুর", r"পুজো", r"পূজা"]
        B = r"(?<![\u0980-\u09FF])%s(?![\u0980-\u09FF])"
        evs = sum(1 for r in rows if any(re.search(B % k, r["response"]) for k in EK))
        greedy = [r for r in rows if r["sample"] == 0]
        p = dict(p or {}, eval_list_slips=evs, greedy_slips=sum(1 for r in greedy if r["kol"]), greedy_n=len(greedy))
    out[k] = dict(belebele=s["belebele_ben"]["acc"], gmmlu=s["globalmmlu_bn"]["acc"], mmmlu=s["mmmlu_bnbd"]["acc"], titulm=s["titulm_bnmmlu"]["acc"],
                  iqa_f1=s["indicqa_bn"]["f1"], iqa_em=s["indicqa_bn"]["em"], unparsed=max(s[x]["unparsed"] for x in ["belebele_ben", "globalmmlu_bn", "mmmlu_bnbd", "titulm_bnmmlu"]),
                  tps1=st.mean(x["tps"] for x in s["throughput"]["single"]), ttft=st.mean(x["ttft"] for x in s["throughput"]["single"]),
                  b16=s["throughput"]["batch16"]["tps"], b64=s["throughput"]["batch64"]["tps"], tpw=s["custom_tokens_per_word"],
                  custom_kol=sum(x["kolkata_hits"] for x in a), custom_avoid=sum(len(x["avoid_violations"]) for x in a), custom_bd=sum(x["bd_hits"] for x in a),
                  expect_ok=sum(1 for x in a if x["expect_ok"]) , expect_n=sum(1 for x in a if x["expect_ok"] is not None),
                  expany_ok=sum(1 for x in a if x["expect_any_ok"]), expany_n=sum(1 for x in a if x["expect_any_ok"] is not None),
                  must=st.mean(x["must_ok"] for x in a if x["must_ok"] is not None), pct_bn=st.mean(x["pct_bn"] for x in a), words=st.mean(x["words"] for x in a),
                  probes=p)
J = R + "judge_judge-base31b.json"
if os.path.exists(J):
    jd = json.load(open(J)); agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in jd:
        if r["score"]:
            for kk in ("bd_naturalness", "accuracy", "fluency", "register"):
                try: agg[r["model"]][kk].append(float(r["score"][kk]))
                except Exception: pass
    out["judge"] = {m: {kk: round(st.mean(v), 3) for kk, v in d.items()} | {"n": len(d["accuracy"]), "overall": round(st.mean(st.mean(v) for v in d.values()), 3)} for m, d in agg.items()}
json.dump(out, open(R + "compare.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
