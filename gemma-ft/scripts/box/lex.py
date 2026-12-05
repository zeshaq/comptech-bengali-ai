from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[3]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
import re, unicodedata, pickle
BNW = r"(?<![\u0980-\u09FF])%s(?![\u0980-\u09FF])"
# eval KOL list (llm-eval) + extra West-Bengal markers
KOL = [r"জল(?:ের|ে|কে)?", r"স্নান(?:ের|ে|কে)?", r"নমস্কার", r"প্রণাম", r"ঈশ্বর(?:ের|কে)?", r"ভগবান(?:ের|কে)?", r"উপবাস(?:ের|ে)?",
       r"লঙ্কা", r"মাসিমা", r"মাসি", r"পিসিমা", r"কাকিমা", r"রুপি", r"ঠাকুর", r"পুজো", r"পূজা",
       r"তেষ্টা", r"তেষ্টায়", r"পিসি", r"পিসেমশাই", r"মেসোমশাই", r"জেঠু", r"জেঠিমা", r"জ্যাঠা", r"কাকু", r"বৌদি", r"দিদিমা", r"দাদু", r"জামাইবাবু", r"দিদি"]
BDM = [r"পানি(?:র|তে|কে)?", r"গোসল", r"আল্লাহ", r"নামাজ", r"নামায", r"রোজা", r"দাওয়াত", r"ওযু", r"অজু", r"অযু", r"খালা", r"চাচা", r"চাচি", r"ফুফু", r"আব্বা", r"আম্মা", r"ইফতার", r"সেহরি", r"মরিচ", r"টাকা"]
KOLRE = re.compile("|".join(BNW % p for p in KOL)); BDRE = re.compile("|".join(BNW % p for p in BDM))
BN = re.compile(r"[\u0980-\u09FF]"); LAT = re.compile(r"[A-Za-z]")
OTHER = re.compile(r"[\u0900-\u0963\u0966-\u097F\u0A00-\u0DFF\u0E00-\u0E7F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]|[\u09F0\u09F1]")
def kol_hits(t): return KOLRE.findall(t)
def bd_hits(t): return len(BDRE.findall(t))
def pct_bn(t):
    b = len(BN.findall(t)); l = len(LAT.findall(t)); return b / (b + l) if b + l else 0
def other(t): return len(OTHER.findall(t))
def rep4(t):
    w = t.split(); g = [tuple(w[i:i+4]) for i in range(max(0, len(w) - 3))]
    return 1 - len(set(g)) / len(g) if g else 0
def norm(s):
    s = unicodedata.normalize("NFC", str(s)).lower(); s = re.sub(r"[^\w\u0980-\u09FF]+", " ", s); return s.split()
EX = None
def overlaps_eval(*texts):
    global EX
    if EX is None: EX = pickle.load(open(str(_DATA / "llm" / "exclusion.pkl"), "rb"))
    for t in texts:
        w = norm(t)
        if " ".join(w) in EX["qset"]: return "exact"
        for i in range(len(w) - 7):
            if " ".join(w[i:i+8]) in EX["grams"]: return "8gram"
        for i in range(len(w) - 4):
            if " ".join(w[i:i+5]) in EX["custom5"]: return "custom5"
    return None
