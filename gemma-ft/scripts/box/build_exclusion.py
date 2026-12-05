from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[3]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# Build exclusion n-gram set from FULL eval benchmarks (not just sampled items) + 40 custom prompts.
import json, re, unicodedata, pickle, os
import pandas as pd
from huggingface_hub import hf_hub_download
def norm(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"[^\w\u0980-\u09FF]+", " ", s)
    return s.split()
texts = []
src = hf_hub_download("facebook/belebele", "data/ben_Beng.jsonl", repo_type="dataset")
for x in open(src, encoding="utf-8"):
    r = json.loads(x); texts += [r["flores_passage"], r["question"]] + [r["mc_answer%d" % k] for k in range(1,5)]
for split in ["test", "dev"]:
    try:
        d = pd.read_parquet(hf_hub_download("CohereLabs/Global-MMLU", f"bn/{split}-00000-of-00001.parquet", repo_type="dataset"))
        for r in d.itertuples(): texts += [r.question, r.option_a, r.option_b, r.option_c, r.option_d]
    except Exception as e: print("gmmlu", split, e)
d = pd.read_csv(hf_hub_download("openai/MMMLU", "test/mmlu_BN-BD.csv", repo_type="dataset"))
for _, r in d.iterrows(): texts += [str(r["Question"]), str(r["A"]), str(r["B"]), str(r["C"]), str(r["D"])]
d = pd.read_parquet(hf_hub_download("hishab/bangla-mmlu", "data/test-00000-of-00001.parquet", repo_type="dataset"))
for _, r in d.iterrows(): texts += [r["question"]] + list(r["choices"])
j = json.load(open(hf_hub_download("ai4bharat/IndicQA", "data/indicqa.bn.json", repo_type="dataset"), encoding="utf-8"))
for art in j["data"]:
    for par in art["paragraphs"]:
        texts.append(par["context"])
        for qa in par["qas"]: texts.append(qa["question"])
P = json.load(open(str(_REPO / "llm-eval" / "scripts" / "custom_prompts.json"), encoding="utf-8"))
custom = [p["prompt"] for p in P] + [p["prompt"] for p in json.load(open(str(_REPO / "gemma-ft" / "scripts" / "probe_prompts.json"), encoding="utf-8"))]
N = 8
grams = set(); qset = set()
for t in texts + custom:
    w = norm(t)
    if len(w) >= 4: qset.add(" ".join(w))
    for i in range(len(w) - N + 1): grams.add(" ".join(w[i:i+N]))
cg = set()
for t in custom:
    w = norm(t)
    for i in range(len(w) - 5 + 1): cg.add(" ".join(w[i:i+5]))
pickle.dump(dict(grams=grams, qset=qset, custom5=cg, custom=custom), open(str(_DATA / "llm" / "exclusion.pkl"), "wb"))
print("texts", len(texts), "8grams", len(grams), "qset", len(qset), "custom5", len(cg))
