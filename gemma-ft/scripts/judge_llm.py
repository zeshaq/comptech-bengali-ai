from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
"""Judge all models' custom outputs with the served model (blind, shuffled, pointwise 1-5 rubric)."""
import os, re, json, random, glob, time, concurrent.futures as cf
os.environ.setdefault("MODEL_NAME", "judge")
import eval_llm as E

GEN = os.environ.get("GENDIR", "/eval/llm/gen"); JNAME = os.environ["MODEL_NAME"]
P = {p["id"]: p for p in json.load(open(os.path.join(E.SCRIPTS, "custom_prompts.json"), encoding="utf-8"))}
RUB = """You are a strict native-speaker evaluator of Bangla (Bengali) written in the standard of BANGLADESH (Dhaka standard colloquial/formal Bangla), not West Bengal / Kolkata usage.
Rate the RESPONSE to the PROMPT on four 1-5 scales (5 best):
- bd_naturalness: Does it sound like natural Bangladeshi Bangla? Penalise Kolkata/Indian vocabulary (e.g. জল for water, স্নান for bath, মাসি for mother's sister, নিমন্ত্রণ in casual speech, ঈশ্বর/ভগবান/প্রার্থনা/উপবাস for Muslim contexts), Sanskritised or stilted or machine-translated phrasing, and mixed-in non-Bangla scripts. 5 = indistinguishable from a Dhaka writer.
- accuracy: Is the content correct and does it follow the instruction (facts, numbers preserved, requested format/length)? Penalise invented facts. 
- fluency: Grammar, spelling, coherence, no repetition or truncation.
- register: Is the formality/register right for the task (formal letter vs colloquial dialogue vs summary), including correct Bangladeshi conventions where relevant (e.g. application format বরাবর/বিষয়/সবিনয় নিবেদন, Islamic terms নামাজ/রোজা/আল্লাহ/ওযু)?
Evaluator notes for this prompt (reference hints): {note}
Reply with ONLY a JSON object: {{"bd_naturalness":int,"accuracy":int,"fluency":int,"register":int,"comment":"<=20 words"}}

PROMPT:
{prompt}

RESPONSE:
{resp}
"""
def usable(resp):
    t = (resp or "").strip()
    if "</think>" in t:
        return bool(t.split("</think>", 1)[1].strip())
    if "<think>" in t:
        return False
    return bool(t)

rows = []
skipped = []
for f in sorted(glob.glob(f"{GEN}/*/custom.json")):
    m = os.path.basename(os.path.dirname(f))
    for r in json.load(open(f, encoding="utf-8")):
        if usable(r.get("response")):
            rows.append((m, r))
        else:
            skipped.append((m, r.get("id")))
print("skip_unusable", len(skipped), skipped[:8], flush=True)
random.Random(7).shuffle(rows)
log = E.log
def one(x):
    m, r = x
    pr = P[r["id"]]
    resp = r["response"].strip() or "(empty response)"
    t, ct, pt = E.chat([{"role": "user", "content": RUB.format(note=pr["note"], prompt=pr["prompt"], resp=resp[:5000])}], max_tokens=200, temperature=0.0)
    t = E.strip_think(t); sc = None
    mm = re.search(r"\{.*\}", t, flags=re.S)
    if mm:
        try: sc = json.loads(mm.group(0))
        except Exception: sc = None
    return dict(model=m, id=r["id"], cat=r["cat"], judge=JNAME, score=sc, raw=t[:300] if sc is None else None)
with cf.ThreadPoolExecutor(16) as ex: out = list(ex.map(one, rows))
os.makedirs(f"{GEN}/_judge", exist_ok=True)
json.dump(out, open(f"{GEN}/_judge/judge_{JNAME}.json", "w"), ensure_ascii=False, indent=1)
bad = sum(1 for o in out if o["score"] is None)
log("judged", len(out), "unparsed", bad)
open(f"{GEN}/_judge/DONE_{JNAME}", "w").write(time.strftime("%FT%T"))
