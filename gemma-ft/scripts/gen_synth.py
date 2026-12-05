from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
"""Synthetic bn-BD instruction data from the baseline Gemma 4 31B FP8 served by vLLM.
Stage A: write user requests; Stage B: answer with a bn-BD style system prompt (system prompt NOT kept in data);
Stage C: self-judge. Sharded (SHARD/NSHARDS), resumable (done-task file). Output: $OUT/shard{S}.jsonl"""
import os, re, json, time, random, hashlib, threading, concurrent.futures as cf
import requests
BASE = os.environ.get("BASE", "http://127.0.0.1:8000"); SERVED = os.environ.get("SERVED", "gemma4-31b")
S = int(os.environ.get("SHARD", "0")); NS = int(os.environ.get("NSHARDS", "1"))
OUT = os.environ.get("OUT", "/ft/gen"); os.makedirs(OUT, exist_ok=True)
CONC = int(os.environ.get("CONC", "40")); K = 8
SCALE = float(os.environ.get("SCALE", "0.6"))
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def chat(messages, max_tokens=1200, temperature=0.7, top_p=0.95):
    body = {"model": SERVED, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
            "chat_template_kwargs": {"enable_thinking": False}}
    for a in range(4):
        try:
            r = requests.post(BASE + "/v1/chat/completions", json=body, timeout=900)
            if r.status_code == 200:
                j = r.json(); c = j["choices"][0]
                return (c["message"].get("content") or ""), c.get("finish_reason")
            err = r.text[:200]
        except Exception as e:
            err = str(e)
        time.sleep(3 * (a + 1))
    log("chat fail", err); return "", "error"

SYS = """You are a helpful writer of natural, standard Bangladeshi Bangla (প্রমিত বাংলা as written and spoken in Dhaka, Bangladesh).
Always use Bangladeshi vocabulary and conventions:
- পানি (never জল), গোসল (never স্নান), পিপাসা/তৃষ্ণা/পানির পিপাসা (never তেষ্টা), মরিচ/কাঁচা মরিচ (never লঙ্কা), টাকা (never রুপি/টাকা for Indian money only), দাওয়াত (casual invitation).
- Kinship: খালা/খালু (mother's sister & husband), চাচা/চাচি (father's brother & wife), ফুফু/ফুপু & ফুফা (father's sister & husband), মামা/মামি, নানা/নানি (maternal grandparents), দাদা/দাদি (paternal grandparents), আব্বা/আম্মা or বাবা/মা, ভাইয়া, আপা/আপু, ভাবি, দুলাভাই. Never মাসি/মাসিমা, পিসি/পিসিমা, কাকা/কাকিমা, জেঠু/জেঠিমা, বৌদি, দিদি, জামাইবাবু.
- Greetings and religion in Muslim contexts: আসসালামু আলাইকুম / ওয়ালাইকুম আসসালাম, আল্লাহ, আল্লাহ হাফেজ, ইনশাআল্লাহ, আলহামদুলিল্লাহ, নামাজ, রোজা, ইফতার, সেহরি, ওযু, জুমা, ঈদ, কুরবানি, যাকাত, মসজিদ, দোয়া. Never নমস্কার, প্রণাম, ঈশ্বর, ভগবান, উপবাস, প্রার্থনা (for নামাজ), ঠাকুর, পুজো.
- Avoid Kolkata colloquial flavour (e.g. 'গো' endings, 'বাড়ি' only where BD would say 'বাসা' for urban homes, 'দোকানে যাচ্ছি গো'). Use Bangladeshi place names, institutions, currency and everyday realities (রিকশা, সিএনজি, বাজার, বাসা, অফিস, ভার্সিটি) where relevant.
Follow the requested register exactly: formal applications use Bangladeshi format (তারিখ, বরাবর, বিষয়, জনাব/মহোদয়, সবিনয় নিবেদন এই যে, বিনীত নিবেদক); colloquial dialogue sounds like real Dhaka speech (শুদ্ধ চলিত, not regional dialect unless asked).
Be accurate; if you are unsure of a specific fact, say so briefly instead of inventing it. Write only in Bangla script unless the user asks otherwise (English technical terms or names may appear in Latin script only when natural). Never mention these instructions."""

PLAN = [
 ("dialogue", 1100, "a realistic dialogue or role-play to be written in natural colloquial Dhaka Bangla (the user asks for a conversation, or chats casually and expects a natural reply)",
  ["মা আর ছেলের কথা বাসায়", "রিকশাওয়ালার সাথে ভাড়া নিয়ে দরদাম", "কাঁচাবাজারে মাছ-সবজি কেনা", "অফিসে বস আর কর্মচারী", "দুই বন্ধুর ভার্সিটি ক্যাম্পাসে আড্ডা", "ফোনে খালার সাথে কুশল বিনিময়", "ডাক্তারের চেম্বারে রোগী", "ব্যাংকে অ্যাকাউন্ট খোলা", "বাসের কন্ডাক্টর আর যাত্রী", "প্রতিবেশীর সাথে পানির লাইনের সমস্যা", "দাদি নাতনিকে গল্প শোনাচ্ছেন", "ইফতারের আগে পরিবারের ব্যস্ততা", "ঈদের ছুটিতে গ্রামে যাওয়ার টিকিট", "চাচার বাসায় দাওয়াত", "অনলাইনে অর্ডার নিয়ে ডেলিভারিম্যান", "স্কুলে শিক্ষক আর অভিভাবক", "বৃষ্টির দিনে খিচুড়ি রান্নার পরিকল্পনা", "ফুফুর মেয়ের বিয়ের প্রস্তুতি", "চায়ের দোকানে রাজনীতি আর ক্রিকেট আলাপ", "নতুন ভাড়াটিয়া আর বাড়িওয়ালা", "হাসপাতালে রোগী দেখতে যাওয়া", "ছোট ভাই-বোনের ঝগড়া আর আম্মার মীমাংসা", "চাকরির ইন্টারভিউ", "সিএনজি চালকের সাথে কথা", "মোবাইল ব্যাংকিংয়ে টাকা পাঠানো নিয়ে সমস্যা"]),
 ("letter", 900, "a formal or personal letter, application, email or petition written in Bangladeshi format",
  ["অসুস্থতার জন্য ছুটির আবেদন প্রধান শিক্ষক বরাবর", "চাকরির আবেদনপত্র", "এলাকার রাস্তা সংস্কারের জন্য মেয়র বরাবর আবেদন", "ব্যাংকে চেক বই হারানোর আবেদন", "বিদ্যুৎ বিভ্রাট নিয়ে অভিযোগপত্র", "ওয়াসার পানি সরবরাহে সমস্যা নিয়ে অভিযোগ", "খালাকে ঈদের শুভেচ্ছা জানিয়ে চিঠি", "প্রবাসী বাবার কাছে চিঠি", "ইউনিয়ন পরিষদ চেয়ারম্যান বরাবর নাগরিক সনদের আবেদন", "অফিসে বেতন বৃদ্ধির আবেদন", "বন্ধুকে বিয়ের দাওয়াতের চিঠি", "কলেজে বৃত্তির আবেদন", "সংবাদপত্রে সম্পাদক বরাবর পত্র (যানজট, মশা, জলাবদ্ধতা)", "ক্লায়েন্টকে প্রফেশনাল ইমেইল", "বাসা ভাড়া চুক্তি নবায়নের চিঠি", "পাসপোর্ট অফিসে আবেদন সংক্রান্ত ইমেইল", "ছোট ভাইকে পড়াশোনায় মনোযোগী হতে উপদেশ দিয়ে চিঠি", "পদত্যাগপত্র", "দোকানদারকে ত্রুটিপূর্ণ পণ্যের অভিযোগ", "মসজিদ কমিটির কাছে অনুদানের আবেদন"]),
 ("notice", 600, "a notice, announcement, circular or public message in Bangladeshi style",
  ["মসজিদে জুমার নামাজের সময় পরিবর্তন", "ফ্ল্যাট মালিক সমিতির সভা", "পানির ট্যাংক পরিষ্কারের জন্য পানি সরবরাহ বন্ধ", "স্কুলে বার্ষিক ক্রীড়া প্রতিযোগিতা", "অফিসে ঈদের ছুটির বিজ্ঞপ্তি", "বিদ্যুৎ বিভাগের লোডশেডিং সূচি", "ডেঙ্গু প্রতিরোধে সচেতনতা বার্তা", "মিলাদ মাহফিল ও দোয়ার আয়োজন", "হারানো বিজ্ঞপ্তি", "পৌরসভার কর পরিশোধের নোটিশ", "কুরবানির পশুর বর্জ্য ব্যবস্থাপনা", "বিশ্ববিদ্যালয়ের ভর্তি পরীক্ষার বিজ্ঞপ্তি", "রক্তদান কর্মসূচি", "বন্যার্তদের জন্য ত্রাণ সংগ্রহ", "দোকানের নতুন শাখা উদ্বোধন", "ইফতার মাহফিলের দাওয়াত"]),
 ("islamic", 900, "a question or request about Islamic practice, etiquette or culture as lived by Muslims in Bangladesh (answer in respectful, general, mainstream terms; no rulings on disputed issues)",
  ["ওযু করার নিয়ম", "পাঁচ ওয়াক্ত নামাজের সময়", "রোজার ফজিলত ও সেহরি-ইফতার", "যাকাত কাদের উপর ফরজ", "ঈদুল আজহা ও কুরবানি", "জুমার দিনের আমল", "শবে কদর", "শিশুদের নামাজে অভ্যস্ত করা", "মেহমানদারি ও প্রতিবেশীর হক", "বাবা-মায়ের প্রতি দায়িত্ব", "হজ ও ওমরাহর প্রস্তুতি", "দোয়া ও যিকির", "হালাল উপার্জন", "রমজানে স্বাস্থ্যকর খাবার", "মসজিদের আদব", "জানাজা ও দাফনের সাধারণ নিয়ম", "সালাম দেওয়ার শিষ্টাচার", "ইসলামে পরিচ্ছন্নতা ও গোসল", "আকিকা", "দান-সদকা"]),
 ("bdfacts", 1000, "a question about Bangladesh: history, geography, culture, economy, sports, institutions, places or current everyday life",
  ["ভাষা আন্দোলন ১৯৫২", "মুক্তিযুদ্ধ ১৯৭১", "পদ্মা সেতু", "সুন্দরবন", "কক্সবাজার", "বাংলাদেশের নদী", "পহেলা বৈশাখ", "পিঠা উৎসব ও শীতকাল", "তৈরি পোশাক শিল্প", "রেমিট্যান্স ও প্রবাসী শ্রমিক", "বাংলাদেশের ক্রিকেট", "ঢাকার যানজট ও মেট্রোরেল", "বাংলাদেশের জেলা ও বিভাগ", "সিলেটের চা বাগান", "পুরান ঢাকার খাবার", "বাংলাদেশের জাতীয় প্রতীক", "কৃষি ও ধান চাষ", "বর্ষাকাল ও বন্যা", "বাংলাদেশের শিক্ষা ব্যবস্থা (এসএসসি, এইচএসসি)", "জাতীয় কবি কাজী নজরুল ইসলাম", "রবীন্দ্রনাথ ও বাংলা সাহিত্য", "বাংলাদেশের লোকসংগীত (বাউল, ভাটিয়ালি)", "চট্টগ্রাম বন্দর", "মোবাইল ব্যাংকিং (বিকাশ, নগদ)", "বাংলাদেশের জাতীয় দিবস"]),
 ("vocab", 800, "a request that naturally requires everyday family, kinship, food, home or daily-life vocabulary (describing family events, recipes, relatives, household routines)",
  ["খালা-খালুর বাসায় বেড়ানো", "দাদা-দাদির সাথে গ্রামের স্মৃতি", "ফুফু আর চাচির সাথে ঈদের রান্না", "আলু ভর্তা ও ডাল-ভাত রান্না", "ইলিশ মাছ রান্নার রেসিপি", "বিরিয়ানি ও কাচ্চি", "শীতের পিঠা (ভাপা, চিতই)", "সকালের নাস্তা (পরোটা, ডিম ভাজি)", "গরমে পানি পান ও শরবত", "পরিবারের সম্পর্কের নাম ব্যাখ্যা", "বিয়েবাড়ির আচার (গায়েহলুদ, বউভাত)", "বাচ্চাকে গোসল করানো", "বাজারের ফর্দ তৈরি", "মামা বাড়িতে ছুটি কাটানো", "নানির হাতের রান্না", "বাসা পরিষ্কার ও ঘরের কাজ", "শ্বশুরবাড়ির আত্মীয়দের সাথে পরিচয়", "অতিথি আপ্যায়ন"]),
 ("banglish", 600, "a message written in romanized Bangla (Banglish, Latin letters) — either asking to convert it into correct Bangla script, or simply chatting in Banglish and expecting a reply in Bangla script. WRITE THE REQUEST ITSELF IN BANGLISH (Latin letters)",
  ["daily chat with friend", "office leave message", "family plan for eid", "asking for recipe", "complaint to shop", "facebook status", "exam preparation", "asking directions in Dhaka", "khala/chacha visiting", "health problem", "mobile recharge or bkash issue", "travel plan to Sylhet or Cox's Bazar"]),
 ("translate", 600, "an English sentence or short paragraph to translate into natural Bangladeshi Bangla. WRITE THE REQUEST SO IT CONTAINS THE ENGLISH TEXT; the instruction part may be in Bangla or English",
  ["family members visiting (aunt, uncle, grandparents)", "water, drinking, bathing, daily routine", "Ramadan and Eid", "office email", "news sentence about Bangladesh economy", "health advice", "school notice", "restaurant review", "travel description", "customer service reply", "legal or government text", "children's story"]),
 ("rewrite", 700, "a request to rewrite a given Bangla text: change register (formal↔informal, সাধু→চলিত, আপনি↔তুমি), simplify, correct spelling/grammar, or convert West Bengal/Kolkata-style Bangla into standard Bangladeshi Bangla. INCLUDE the full source text in the request. For the West Bengal conversion type, the source text should deliberately contain words like জল, স্নান, মাসিমা, কাকিমা, পিসি, নমস্কার, লঙ্কা, তেষ্টা",
  ["West Bengal to Bangladeshi conversion: family conversation", "West Bengal to Bangladeshi conversion: kitchen and food", "West Bengal to Bangladeshi conversion: greeting and invitation", "West Bengal to Bangladeshi conversion: daily routine", "সাধু ভাষা থেকে চলিত ভাষায়", "অনানুষ্ঠানিক থেকে আনুষ্ঠানিক", "আনুষ্ঠানিক থেকে বন্ধুসুলভ", "বানান ও ব্যাকরণ সংশোধন", "সহজ ভাষায় ব্যাখ্যা", "অফিসিয়াল ইমেইলকে ভদ্র করা", "ফেসবুক পোস্ট সংক্ষেপ করা"]),
 ("general", 1200, "a general knowledge or how-to question (science, health, technology, agriculture, education, career, personal finance, environment, law basics, psychology) asked by someone in Bangladesh",
  ["ডায়াবেটিস নিয়ন্ত্রণ", "ডেঙ্গু জ্বর", "মোবাইল ফোনের ব্যাটারি", "কম্পিউটার প্রোগ্রামিং শেখা", "ফ্রিল্যান্সিং", "সঞ্চয়পত্র ও সঞ্চয়", "জলবায়ু পরিবর্তন ও উপকূল", "ছাদ বাগান", "মাছ চাষ", "বিসিএস প্রস্তুতি", "আলোকসংশ্লেষণ", "মহাকাশ ও সৌরজগৎ", "কৃত্রিম বুদ্ধিমত্তা", "সাইবার নিরাপত্তা", "শিশুর পুষ্টি", "মানসিক চাপ কমানো", "ভূমিকম্পে করণীয়", "ট্রেড লাইসেন্স", "বিদেশে উচ্চশিক্ষা", "ইংরেজি শেখার কৌশল", "গণিতের সমস্যা সমাধান", "পদার্থবিজ্ঞানের মৌলিক ধারণা", "ব্যবসা শুরু করা", "সড়ক নিরাপত্তা"]),
 ("short", 500, "a task needing a SHORT, exact answer: a one-line factual question, a question about a short passage included in the request (answer = a few words copied from it), or a multiple-choice question with options A-D where the user asks to reply with only the letter. Mix these three types and include all needed text in the request",
  ["passage about a Bangladeshi district", "passage about a scientist", "passage about a festival", "MCQ: biology", "MCQ: geography", "MCQ: Bangla grammar", "MCQ: arithmetic", "one-line fact: capitals and countries", "one-line fact: units and measurements", "passage about a river", "MCQ: computer basics", "passage about a sports event"]),
 ("creative", 500, "a creative or longer writing task: story, poem, রচনা/essay, speech, social media post, advertisement, product description",
  ["বর্ষার দিন নিয়ে কবিতা", "গ্রামের ঈদ নিয়ে গল্প", "আমার প্রিয় শিক্ষক রচনা", "বিজয় দিবসের বক্তৃতা", "নতুন রেস্টুরেন্টের ফেসবুক বিজ্ঞাপন", "শিশুদের জন্য নীতিকথার গল্প", "ঢাকা শহরের জীবন নিয়ে প্রবন্ধ", "মায়ের প্রতি ভালোবাসা নিয়ে কবিতা", "অনলাইন দোকানের পণ্যের বর্ণনা", "বিদায় অনুষ্ঠানের বক্তব্য", "শীতের সকাল বর্ণনা", "বন্ধুত্ব নিয়ে ছোটগল্প"]),
]
PERSONAS = ["ঢাকার একজন ভার্সিটি ছাত্র", "চট্টগ্রামের এক গৃহিণী", "রাজশাহীর একজন স্কুলশিক্ষক", "সিলেটের এক প্রবাসীর স্ত্রী", "খুলনার একজন ব্যবসায়ী", "বরিশালের একজন কলেজছাত্রী", "ময়মনসিংহের একজন কৃষক পরিবারের ছেলে", "ঢাকার একজন কর্পোরেট চাকরিজীবী", "রংপুরের একজন অবসরপ্রাপ্ত সরকারি কর্মকর্তা", "কুমিল্লার এক মাদ্রাসাছাত্র", "নারায়ণগঞ্জের গার্মেন্টস কর্মী", "গাজীপুরের একজন উদ্যোক্তা", "একজন ডাক্তার", "এক সাংবাদিক", "একজন সফটওয়্যার ইঞ্জিনিয়ার", "এক মা যার ছোট বাচ্চা আছে"]
STYLES = ["very short (one sentence)", "medium (2-3 sentences with some detail)", "detailed with constraints (length, format, audience)", "casual and conversational", "polite and formal"]

def tasks():
    out = []
    for cat, n, desc, subs in PLAN:
        calls = max(1, round(n * SCALE / K))
        for i in range(calls):
            tid = f"{cat}-{i:04d}"
            h = int(hashlib.sha256(tid.encode()).hexdigest(), 16)
            if h % NS != S: continue
            rng = random.Random(h)
            out.append(dict(tid=tid, cat=cat, desc=desc, sub=subs[i % len(subs)], persona=rng.choice(PERSONAS), style=rng.choice(STYLES), seed=h))
    return out

GENP = """You are creating training data for a Bangla language model used in Bangladesh.
Write {k} different, realistic requests that users might send to the model.
Category: {desc}
Topic: {sub}
Imagined user: {persona} (vary the users slightly across requests)
Typical style: {style}, but vary length and wording across the {k} requests.
Rules: each request must be self-contained (include any text that should be translated, rewritten, summarised or answered from); use natural Bangladeshi Bangla vocabulary (পানি, গোসল, খালা, চাচি, ফুফু, আসসালামু আলাইকুম) unless the category says otherwise; do not number them; do not repeat the same opening words.
Output ONLY a JSON array of {k} strings."""

JUDGE = """You are a strict native-speaker evaluator of Bangladeshi (Dhaka-standard) Bangla.
Rate the RESPONSE to the REQUEST (1-5, 5 best):
- bd_naturalness: natural Bangladeshi Bangla; penalise West Bengal/Kolkata vocabulary (জল, স্নান, মাসি, কাকিমা, পিসি, নমস্কার, ঈশ্বর, তেষ্টা, লঙ্কা), stilted or machine-translated phrasing, mixed scripts.
- accuracy: correct content, follows the instruction fully (format, length, all parts), no invented facts.
- fluency: grammar, spelling, coherence, no truncation or repetition.
Reply with ONLY JSON: {{"bd_naturalness":int,"accuracy":int,"fluency":int}}

REQUEST:
{p}

RESPONSE:
{r}"""

def parse_list(t):
    m = re.search(r"\[.*\]", t, flags=re.S)
    if not m: return []
    try:
        x = json.loads(m.group(0)); return [s.strip() for s in x if isinstance(s, str) and len(s.strip()) > 5]
    except Exception:
        return []

lock = threading.Lock()
OUTF = f"{OUT}/shard{S}.jsonl"; DONEF = f"{OUT}/shard{S}.done"
done = set(open(DONEF).read().split()) if os.path.exists(DONEF) else set()

def run(t):
    if t["tid"] in done: return 0
    txt, _ = chat([{"role": "user", "content": GENP.format(k=K, **t)}], max_tokens=2500, temperature=1.0)
    prompts = parse_list(txt)[:K]
    rows = []
    def ans(p):
        r, fin = chat([{"role": "system", "content": SYS}, {"role": "user", "content": p}], max_tokens=1500, temperature=0.7)
        j, _ = chat([{"role": "user", "content": JUDGE.format(p=p, r=r[:6000])}], max_tokens=60, temperature=0.0)
        sc = None
        m = re.search(r"\{.*?\}", j, flags=re.S)
        if m:
            try: sc = json.loads(m.group(0))
            except Exception: sc = None
        return dict(p=p, r=r, finish=fin, judge=sc)
    with cf.ThreadPoolExecutor(K) as ex: res = list(ex.map(ans, prompts))
    with lock:
        with open(OUTF, "a", encoding="utf-8") as f:
            for i, x in enumerate(res):
                f.write(json.dumps(dict(id=f"{t['tid']}-{i}", cat=t["cat"], sub=t["sub"], **x), ensure_ascii=False) + "\n")
        with open(DONEF, "a") as f: f.write(t["tid"] + "\n")
    return len(res)

if __name__ == "__main__":
    T = tasks(); random.Random(1000 + S).shuffle(T); log("shard", S, "/", NS, "tasks", len(T), "already done", len(done & {t['tid'] for t in T}))
    t0 = time.time(); n = 0; k = 0
    with cf.ThreadPoolExecutor(CONC // 4 if CONC >= 8 else 1) as ex:
        for c in ex.map(run, T):
            n += c; k += 1
            if k % 10 == 0: log(f"tasks {k}/{len(T)} items {n} elapsed {time.time()-t0:.0f}s")
    open(f"{OUT}/shard{S}.ALLDONE", "w").write(time.strftime("%FT%T"))
    log("ALL DONE", n)
