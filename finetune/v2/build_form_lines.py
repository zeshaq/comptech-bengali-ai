#!/usr/bin/env python3
"""Short printed form-field lines (synthetic, own templates).
Mixed with Bangla digits, colons, slashes, '-', 'ঃ'. Rendered in the 7 OFL/free fonts, half degraded."""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import random, os, json, sys, unicodedata, glob
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
OUT = str(_DATA / "train" / "form_lines"); os.makedirs(OUT + "/lines", exist_ok=True)
FONTS = sorted(glob.glob(str(_REPO / "eval" / "fonts" / "*.ttf")))
rng = random.Random(21); D = "০১২৩৪৫৬৭৮৯"
bn = lambda n: "".join(D[int(c)] for c in str(n))
FIRST = "মোঃ মোছাঃ শ্রী শ্রীমতি".split() + [""] * 4
NAMES = "আব্দুল করিম|রহিমা খাতুন|জাহিদ হাসান|নাসরিন আক্তার|মোস্তফা কামাল|ফাতেমা বেগম|আনোয়ার হোসেন|শাহানা পারভীন|রফিকুল ইসলাম|সেলিনা ইয়াসমিন|আবুল কাশেম|তানজিলা রহমান|মিজানুর রহমান|কুলসুম বিবি|সাইফুল আলম|রোকেয়া সুলতানা|হাবিবুর রহমান|জাহানারা বেগম|নুরুল আমিন|মমতাজ বেগম|গোলাম মোস্তফা|পারভীন সুলতানা|আমিনুল হক|শিরিন আক্তার|দেলোয়ার হোসেন|লাইলী বেগম|কামরুল হাসান|হোসনে আরা|বিমল চন্দ্র দাস|অনিতা রানী".split("|")
PLACES = "চট্টগ্রাম|ঢাকা|কুমিল্লা|নোয়াখালী|ফেনী|সিলেট|রাজশাহী|খুলনা|বরিশাল|রংপুর|ময়মনসিংহ|গাজীপুর|নারায়ণগঞ্জ|বগুড়া|যশোর|পটিয়া|হাটহাজারী|সীতাকুণ্ড|মিরসরাই|আনোয়ারা".split("|")
MONTHS = "জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর".split()
REL = ["পিতার নাম", "মাতার নাম", "স্বামীর নাম", "পিতা", "মাতা", "স্বামী"]
COL = [" : ", ": ", " ঃ ", " :- ", " - ", " "]
def name(): return (rng.choice(FIRST) + " " + rng.choice(NAMES)).strip()
def date():
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1940, 2026)
    return rng.choice([f"{bn(d).zfill(2) if rng.random()<.5 else bn(d)}/{bn(m).zfill(2) if rng.random()<.5 else bn(m)}/{bn(y)}", f"{bn(d)}-{bn(m)}-{bn(y)}", f"{bn(d)} {rng.choice(MONTHS)} {bn(y)}", f"{bn(d)}/{bn(m)}/{bn(y)} ইং"])
def num(k): return bn(rng.randint(10 ** (k - 1), 10 ** k - 1))
T = [
 lambda: f"নাম{rng.choice(COL)}{name()}।" if rng.random() < .5 else f"নাম{rng.choice(COL)}{name()}",
 lambda: f"{rng.choice(REL)}{rng.choice(COL)}{name()}" + rng.choice(["", "।"]),
 lambda: f"ঠিকানা{rng.choice(COL)}গ্রাম- {rng.choice(PLACES)}, ডাকঘর- {rng.choice(PLACES)}",
 lambda: f"সাং- {rng.choice(PLACES)}, থানা- {rng.choice(PLACES)}, জেলা- {rng.choice(PLACES)}।",
 lambda: f"তারিখ{rng.choice(COL)}{date()}",
 lambda: f"জন্ম তারিখ{rng.choice(COL)}{date()}" + rng.choice(["", " ইংরেজী।", "।"]),
 lambda: f"বয়স{rng.choice(COL)}{bn(rng.randint(18, 90))} বৎসর",
 lambda: f"জাতীয় পরিচয়পত্র নং{rng.choice(COL)}{num(rng.choice([10, 13, 17]))}",
 lambda: f"মোবাইল নং{rng.choice(COL)}০১{num(9)}",
 lambda: f"পেশা{rng.choice(COL)}{rng.choice(['ব্যবসা', 'চাকুরী', 'গৃহিণী', 'কৃষি', 'ছাত্র', 'শিক্ষকতা'])}",
 lambda: f"ধর্ম{rng.choice(COL)}{rng.choice(['ইসলাম', 'হিন্দু', 'বৌদ্ধ', 'খ্রিস্টান'])}, জাতীয়তা{rng.choice(COL)}বাংলাদেশী",
 lambda: f"{bn(rng.randint(1, 9))}। {rng.choice(['দাতার নাম ও ঠিকানা', 'গ্রহীতার নাম ও ঠিকানা', 'সম্পত্তির বিবরণ', 'মূল্য', 'সাক্ষীগণের নাম', 'তফসিল'])}{rng.choice([' :', ':', ''])}",
 lambda: f"মৌজা{rng.choice(COL)}{rng.choice(PLACES)}, জে.এল নং{rng.choice(COL)}{num(rng.randint(1, 3))}",
 lambda: f"খতিয়ান নং{rng.choice(COL)}{num(rng.randint(2, 4))}, দাগ নং{rng.choice(COL)}{num(rng.randint(2, 5))}",
 lambda: f"জমির পরিমাণ{rng.choice(COL)}{bn(rng.randint(1, 99))}.{num(2)} শতক",
 lambda: f"মূল্য{rng.choice(COL)}{num(rng.randint(4, 8))}/- টাকা মাত্র।",
 lambda: f"দলিল নং{rng.choice(COL)}{num(rng.randint(3, 5))}/{bn(rng.randint(1990, 2026))}",
 lambda: f"টি.আই.এন{rng.choice(COL)}{num(12)}",
 lambda: rng.choice(["আমি/আমরা এই মর্মে", "স্বেচ্ছায় সজ্ঞানে", "অন্যের বিনা প্ররোচনায়", "সুস্থ শরীরে", "উক্ত সম্পত্তি", "নিম্ন তফসিল বর্ণিত", "এতদ্বারা ঘোষণা করিতেছি", "দখল বুঝাইয়া দিলাম", "ভোগদখলকার থাকিবেন", "সাক্ষী:", "স্বাক্ষর:", "দাতার স্বাক্ষর", "গ্রহীতার স্বাক্ষর", "সনাক্তকারী", "লেখক", "বিক্রয় কবলা", "হেবা দলিল", "চৌহদ্দি:", "উত্তরে-", "দক্ষিণে-", "পূর্বে-", "পশ্চিমে-"]) + rng.choice(["", " " + name(), " " + rng.choice(PLACES)]),
 lambda: f"{bn(rng.randint(1, 20))}। {name()}",
 lambda: f"ক্রমিক নং{rng.choice(COL)}{num(rng.randint(1, 4))}",
]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; recs = []
for k in range(N):
    txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", rng.choice(T)()).strip()) if False else unicodedata.normalize("NFC", " ".join(rng.choice(T)().split()))
    fp = rng.choice(FONTS); f = ImageFont.truetype(fp, rng.randint(26, 50), layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = f.getbbox(txt); pad = rng.randint(5, 18)
    bg = rng.randint(215, 255); im = Image.new("L", (r - l + 2 * pad + rng.randint(0, 200) * (rng.random() < .3), b - t + 2 * pad), bg)
    ImageDraw.Draw(im).text((pad - l, pad - t), txt, font=f, fill=rng.randint(0, 80))
    cond = "clean"
    if rng.random() < .55:
        cond = "degraded"
        im = im.rotate(rng.uniform(-1.2, 1.2), expand=True, fillcolor=bg).filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.2)))
        a = np.asarray(im).astype(np.float32)
        if rng.random() < .4: a = 255 - (255 - a) * rng.uniform(.4, .8)
        a += np.random.default_rng(k + 99).normal(0, rng.uniform(2, 10), a.shape)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    rid = f"fm_{k:05d}"; im.convert("RGB").save(f"{OUT}/lines/{rid}.jpg", quality=rng.randint(65, 95))
    recs.append(dict(id=rid, img=f"lines/{rid}.jpg", ref=txt, font=os.path.basename(fp), condition=cond, sample=["form_synth"]))
with open(OUT + "/manifest.jsonl", "w", encoding="utf-8") as fo:
    for r in recs: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
# optional leakage check: LEAK_GT_JSON = list of {"text": ...} ground-truth lines to compare against
print("forms", len(recs))
if os.environ.get("LEAK_GT_JSON"):
    gt = [unicodedata.normalize("NFC", g["text"]) for g in json.load(open(os.environ["LEAK_GT_JSON"]))]
    print("exact gt overlaps", sum(1 for r in recs if r["ref"] in gt))
