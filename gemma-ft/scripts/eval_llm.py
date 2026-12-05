from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
"""Bangla LLM eval against a running vLLM OpenAI endpoint.
env: MODEL_NAME (short id), SERVED (served model name), BASE (http://127.0.0.1:8000), OUTDIR, DATADIR, N_* sizes
"""
import os, re, json, time, random, sys, string, unicodedata, concurrent.futures as cf
import requests

BASE = os.environ.get("BASE", "http://127.0.0.1:8000")
SERVED = os.environ["SERVED"]; NAME = os.environ["MODEL_NAME"]
OUT = os.environ.get("OUTDIR", "/eval/llm/gen/" + NAME); os.makedirs(OUT, exist_ok=True)
DATA = os.environ.get("DATADIR", "/eval/llm/data"); os.makedirs(DATA, exist_ok=True)
NMCQ = int(os.environ.get("N_MCQ", "400")); NQA = int(os.environ.get("N_QA", "200"))
NOTHINK = os.environ.get("NOTHINK", "1") == "1"
CONC = int(os.environ.get("CONC", "32"))
SCRIPTS = os.environ.get("SCRIPTS", "/scripts")

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def chat(messages, max_tokens=512, temperature=0.0, extra=None, stream=False, timeout=600):
    body = {"model": SERVED, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if NOTHINK:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if extra: body.update(extra)
    for attempt in range(3):
        try:
            r = requests.post(BASE + "/v1/chat/completions", json=body, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(r.text[:300])
            j = r.json()
            return j["choices"][0]["message"].get("content") or "", j["usage"]["completion_tokens"], j["usage"]["prompt_tokens"]
        except Exception as e:
            err = str(e)
            time.sleep(2)
    return "", 0, 0

def strip_think(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    t = re.sub(r"<\|channel\>thought.*?<channel\|>", "", t, flags=re.S)
    return t.strip()

# ---------------- data prep (deterministic) ----------------
def prep():
    from huggingface_hub import hf_hub_download
    import pandas as pd
    def fin(path, rows):
        tmp = path + ".tmp%d" % os.getpid()
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    rng = random.Random(42)
    L = "ABCD"
    p = os.path.join(DATA, "belebele_ben.jsonl")
    if not os.path.exists(p):
        src = hf_hub_download("facebook/belebele", "data/ben_Beng.jsonl", repo_type="dataset")
        rows = [json.loads(x) for x in open(src, encoding="utf-8")]
        rng.shuffle(rows); rows = rows[:NMCQ]
        fin(p, [dict(id="bel%d" % i, ctx=r["flores_passage"], q=r["question"],
                     opts=[r["mc_answer%d" % k] for k in range(1, 5)], ans=L[int(r["correct_answer_num"]) - 1]) for i, r in enumerate(rows)])
    p = os.path.join(DATA, "globalmmlu_bn.jsonl")
    if not os.path.exists(p):
        src = hf_hub_download("CohereLabs/Global-MMLU", "bn/test-00000-of-00001.parquet", repo_type="dataset")
        d = pd.read_parquet(src).sample(n=NMCQ, random_state=42)
        fin(p, [dict(id=r.sample_id, q=r.question, opts=[r.option_a, r.option_b, r.option_c, r.option_d], ans=r.answer, subj=r.subject,
                     cs=r.cultural_sensitivity_label) for r in d.itertuples()])
    p = os.path.join(DATA, "mmmlu_bnbd.jsonl")
    if not os.path.exists(p):
        src = hf_hub_download("openai/MMMLU", "test/mmlu_BN-BD.csv", repo_type="dataset")
        d = pd.read_csv(src).sample(n=NMCQ, random_state=42)
        fin(p, [dict(id="mm%d" % i, q=str(r["Question"]), opts=[str(r["A"]), str(r["B"]), str(r["C"]), str(r["D"])], ans=r["Answer"], subj=r["Subject"]) for i, r in d.reset_index(drop=True).iterrows()])
    p = os.path.join(DATA, "titulm_bnmmlu.jsonl")
    if not os.path.exists(p):
        src = hf_hub_download("hishab/bangla-mmlu", "data/test-00000-of-00001.parquet", repo_type="dataset")
        d = pd.read_parquet(src)
        d = d[d["choices"].apply(len) == 4].sample(n=min(NMCQ // 2, 200), random_state=42)
        fin(p, [dict(id=str(r["id"]), q=r["question"], opts=list(r["choices"]), ans=r["answer"]) for _, r in d.iterrows()])
    p = os.path.join(DATA, "indicqa_bn.jsonl")
    if not os.path.exists(p):
        src = hf_hub_download("ai4bharat/IndicQA", "data/indicqa.bn.json", repo_type="dataset")
        j = json.load(open(src, encoding="utf-8")); items = []
        for art in j["data"]:
            for par in art["paragraphs"]:
                for qa in par["qas"]:
                    ans = [a["text"] for a in qa.get("answers", []) if a.get("text", "").strip()]
                    if ans and len(par["context"]) < 3500:
                        items.append(dict(id=qa["id"], ctx=par["context"], q=qa["question"], answers=ans))
        rng.shuffle(items); fin(p, items[:NQA])
    log("data prepared", {f: sum(1 for _ in open(os.path.join(DATA, f))) for f in os.listdir(DATA) if f.endswith(".jsonl")})

def load(f): return [json.loads(x) for x in open(os.path.join(DATA, f), encoding="utf-8")]

# ---------------- benchmarks ----------------
def parse_letter(t):
    t = strip_think(t).strip()
    m = re.match(r"^[\(\[\*\s]*([ABCD])(?![A-Za-z])", t)
    if m: return m.group(1)
    m = re.search(r"(?:উত্তর|Answer|answer|সঠিক)[^A-Za-z]{0,25}?\(?([ABCD])(?![A-Za-z])", t)
    if m: return m.group(1)
    m = re.search(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", t)
    if m: return m.group(1)
    bn = {"ক": "A", "খ": "B", "গ": "C", "ঘ": "D"}
    m = re.search(r"([কখগঘ])", t[:6])
    return bn.get(m.group(1)) if m else None

def run_mcq(name, items, with_ctx=False):
    def one(it):
        o = it["opts"]
        body = ""
        if with_ctx: body += "Passage:\n" + it["ctx"] + "\n\n"
        body += "Question: " + it["q"] + "\n" + "\n".join("%s. %s" % (l, x) for l, x in zip("ABCD", o))
        prompt = ("The following is a multiple-choice question written in Bengali (Bangla). Choose the single correct option. "
                  "Reply with only the letter (A, B, C or D).\n\n" + body + "\n\nAnswer:")
        t, ct, pt = chat([{"role": "user", "content": prompt}], max_tokens=64)
        pred = parse_letter(t)
        return dict(id=it["id"], pred=pred, ans=it["ans"], ok=pred == it["ans"], raw=t[:80], subj=it.get("subj"))
    with cf.ThreadPoolExecutor(CONC) as ex: res = list(ex.map(one, items))
    acc = sum(r["ok"] for r in res) / len(res)
    unparsed = sum(r["pred"] is None for r in res) / len(res)
    json.dump(res, open(f"{OUT}/bench_{name}.json", "w"), ensure_ascii=False)
    log(name, "acc=%.3f n=%d unparsed=%.3f" % (acc, len(res), unparsed))
    return dict(acc=acc, n=len(res), unparsed=unparsed)

def norm_tok(s):
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[\u0964\u0965.,;:!?\"'‘’“”()\[\]{}\-–—]", " ", s)
    return s.split()

def f1(pred, gold):
    p, g = norm_tok(pred), norm_tok(gold)
    if not p or not g: return float(p == g)
    from collections import Counter
    c = sum((Counter(p) & Counter(g)).values())
    if c == 0: return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)

def run_qa(items):
    def one(it):
        prompt = ("Read the Bengali passage and answer the question. The answer is a short span copied exactly from the passage "
                  "(a few words). Output only the answer, nothing else.\n\nPassage:\n" + it["ctx"] + "\n\nQuestion: " + it["q"] + "\nAnswer:")
        t, ct, pt = chat([{"role": "user", "content": prompt}], max_tokens=64)
        t = strip_think(t).strip().split("\n")[0]
        best = max(f1(t, g) for g in it["answers"]); em = max(float(" ".join(norm_tok(t)) == " ".join(norm_tok(g))) for g in it["answers"])
        return dict(id=it["id"], pred=t, golds=it["answers"], f1=best, em=em)
    with cf.ThreadPoolExecutor(CONC) as ex: res = list(ex.map(one, items))
    out = dict(f1=sum(r["f1"] for r in res) / len(res), em=sum(r["em"] for r in res) / len(res), n=len(res))
    json.dump(res, open(f"{OUT}/bench_indicqa.json", "w"), ensure_ascii=False)
    log("indicqa", out); return out

# ---------------- custom set + automatic checks ----------------
BN = re.compile(r"[\u0980-\u09FF]")
OTHER = re.compile(r"[\u0900-\u0963\u0966-\u097F\u0A00-\u0DFF\u0E00-\u0E7F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]|[\u09F0\u09F1]")  # Devanagari, Gurmukhi..Sinhala, Thai, CJK, Kana, Hangul, Cyrillic, Assamese ৰ ৱ
LAT = re.compile(r"[A-Za-z]")
AR = re.compile(r"[\u0600-\u06FF]")
BNW = r"(?<![\u0980-\u09FF])%s(?![\u0980-\u09FF])"
KOL = [r"জল(?:ের|ে|কে)?", r"স্নান(?:ের|ে|কে)?", r"নমস্কার", r"প্রণাম", r"ঈশ্বর(?:ের|কে)?", r"ভগবান(?:ের|কে)?", r"উপবাস(?:ের|ে)?",
       r"লঙ্কা", r"মাসিমা", r"মাসি", r"পিসিমা", r"কাকিমা", r"রুপি", r"ঠাকুর", r"পুজো", r"পূজা"]
BDM = [r"পানি(?:র|তে|কে)?", r"গোসল", r"আল্লাহ", r"নামাজ", r"নামায", r"রোজা", r"দাওয়াত", r"ওযু", r"অজু", r"অযু", r"খালা", r"চাচা", r"চাচি", r"ফুফু", r"আব্বা", r"আম্মা", r"ইফতার", r"সেহরি", r"মরিচ", r"টাকা"]
def count_pat(pats, t): return sum(len(re.findall(BNW % p, t)) for p in pats)
def auto_checks(t, pr):
    lets = len(BN.findall(t)) + len(LAT.findall(t)) + len(OTHER.findall(t)) + len(AR.findall(t))
    bn = len(BN.findall(t))
    words = t.split(); n = len(words)
    toks4 = [tuple(words[i:i + 4]) for i in range(max(0, n - 3))]
    rep = 1 - (len(set(toks4)) / len(toks4)) if toks4 else 0
    exp_hit = [bool(re.search(BNW % re.escape(e), t)) for e in pr["expect"]]
    expa = (not pr["expect_any"]) or any(re.search(BNW % re.escape(e), t) for e in pr["expect_any"])
    av_hit = [a for a in pr["avoid"] if re.search(BNW % (re.escape(a) + r"(?:ের|ে|কে)?"), t)]
    must_ok = [any(k in t for k in grp) for grp in pr["must"]]
    return dict(pct_bn=bn / lets if lets else 0, pct_latin=len(LAT.findall(t)) / lets if lets else 0, other_script=len(OTHER.findall(t)),
                kolkata_hits=count_pat(KOL, t), bd_hits=count_pat(BDM, t), repetition=rep, words=n,
                expect_ok=(all(exp_hit) if exp_hit else None), expect_any_ok=(expa if pr["expect_any"] else None),
                avoid_violations=av_hit, must_ok=(sum(must_ok) / len(must_ok) if must_ok else None))

def run_custom():
    P = json.load(open(os.path.join(SCRIPTS, "custom_prompts.json"), encoding="utf-8"))
    def one(pr):
        t0 = time.time()
        t, ct, pt = chat([{"role": "user", "content": pr["prompt"]}], max_tokens=1200, temperature=0.3)
        raw = t; t = strip_think(t)
        return dict(id=pr["id"], cat=pr["cat"], prompt=pr["prompt"], response=t, completion_tokens=ct, auto=auto_checks(t, pr), secs=time.time() - t0)
    with cf.ThreadPoolExecutor(8) as ex: res = list(ex.map(one, P))
    json.dump(res, open(f"{OUT}/custom.json", "w"), ensure_ascii=False, indent=1)
    log("custom done", len(res), "empty:", sum(1 for r in res if not r["response"].strip()))
    return res

# ---------------- tokenizer + throughput ----------------
def tok_count(text):
    r = requests.post(BASE + "/tokenize", json={"model": SERVED, "prompt": text, "add_special_tokens": False}, timeout=120)
    return r.json()["count"]

def tokenizer_eff():
    items = load("belebele_ben.jsonl")[:150]
    txt = [it["ctx"] for it in items]
    toks = words = chars = graph = 0
    for t in txt:
        toks += tok_count(t); words += len(t.split()); chars += len(t)
    out = dict(tokens_per_word=toks / words, tokens_per_char=toks / chars, words=words, chars=chars, tokens=toks)
    log("tokenizer", out); return out

def throughput():
    prompt = "বাংলাদেশের অর্থনীতি, কৃষি ও তৈরি পোশাক শিল্প নিয়ে একটি বিস্তারিত প্রবন্ধ লিখো।"
    ex = {"min_tokens": 256, "ignore_eos": True}
    # warmup
    chat([{"role": "user", "content": prompt}], max_tokens=32)
    single = []
    for _ in range(3):
        body = {"model": SERVED, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256, "temperature": 0.0, "stream": True,
                "min_tokens": 256, "ignore_eos": True, "stream_options": {"include_usage": True}}
        if NOTHINK: body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time(); first = None; n = 0
        with requests.post(BASE + "/v1/chat/completions", json=body, stream=True, timeout=300) as r:
            for line in r.iter_lines():
                if not line or not line.startswith(b"data: "): continue
                d = line[6:]
                if d == b"[DONE]": break
                j = json.loads(d)
                if j.get("usage"): n = j["usage"]["completion_tokens"]
                elif j["choices"] and (j["choices"][0]["delta"].get("content") or j["choices"][0]["delta"].get("reasoning_content") or j["choices"][0]["delta"].get("reasoning")) and first is None:
                    first = time.time()
        t1 = time.time()
        if first and n > 1: single.append(dict(ttft=first - t0, tps=(n - 1) / (t1 - first), n=n))
    res = dict(single=single)
    for c in (16, 64):
        t0 = time.time()
        def one(_):
            t, ct, pt = chat([{"role": "user", "content": prompt}], max_tokens=256, extra=ex); return ct
        with cf.ThreadPoolExecutor(c) as exr: toks = sum(exr.map(one, range(c)))
        el = time.time() - t0
        res["batch%d" % c] = dict(total_tokens=toks, secs=el, tps=toks / el)
    log("throughput", res); return res

if __name__ == "__main__":
    t0 = time.time()
    prep()
    summary = dict(model=NAME, served=SERVED)
    only = os.environ.get("ONLY", "")
    summary["belebele_ben"] = run_mcq("belebele", load("belebele_ben.jsonl"), with_ctx=True)
    summary["globalmmlu_bn"] = run_mcq("globalmmlu", load("globalmmlu_bn.jsonl"))
    summary["mmmlu_bnbd"] = run_mcq("mmmlu", load("mmmlu_bnbd.jsonl"))
    summary["titulm_bnmmlu"] = run_mcq("titulm", load("titulm_bnmmlu.jsonl"))
    summary["indicqa_bn"] = run_qa(load("indicqa_bn.jsonl"))
    summary["tokenizer"] = tokenizer_eff()
    custom = run_custom()
    summary["custom_tokens_per_word"] = sum(r["completion_tokens"] for r in custom) / max(1, sum(r["auto"]["words"] for r in custom))
    summary["throughput"] = throughput()
    summary["elapsed"] = time.time() - t0
    json.dump(summary, open(f"{OUT}/summary.json", "w"), ensure_ascii=False, indent=1)
    open(f"{OUT}/DONE", "w").write(time.strftime("%FT%T"))
    log("ALL DONE", NAME)
