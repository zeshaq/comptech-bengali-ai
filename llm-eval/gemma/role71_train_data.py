"""Invented receipt lines for training only. Standard library, no external inputs.

verify(root,pin) returns train and dev lists of {id, lines, targets} after replay.
load(root,pin) returns the same lists with (row, annotation) pairs. The six
private occurrences have line (1..8), field, current, role and [start,end) in
NFC codepoints on that line. Null means zero or multiple current positions.
"""
import argparse
from calendar import monthrange
from collections import Counter, defaultdict
from datetime import date
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory
import unicodedata

if __package__:
    from . import line_roles_control as syntax
else:
    import line_roles_control as syntax

SYNTAX = "5d7f9ea5170882f63a8748e9569b8984a2078e09cbf4bc9ee4e64d1d08e3a3a9"

VERSION = "receipt-line-fit-71-v1"
FIELDS = ("id", "total", "date")
SPLITS = {"train":630, "dev":63}
CURRENT = {"claim", "corrected"}
DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def check(ok):
    if not ok:
        raise ValueError("Training grammar, pairing or inventory mismatch")


def nfc(s):
    return unicodedata.normalize("NFC", s)


def digest(b):
    return sha256(b).hexdigest()


def encode(x):
    return (json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()


# These phrases are nouns. Full statements and label forms are composed below.
# lower and higher are relative to the unique live claim, never inferred from a number.
FIT = {
    "id": {
        "claim": (
            "রসিদ নং|এই রসিদের নম্বর|চলতি রসিদ নম্বর|রশিদ নাম্বার|রসিদের ক্রমিক নম্বর|"
            "এই বিক্রয় রসিদের নম্বর|এই রসিদটির ক্রমিক|বর্তমান রসিদের নং|এই রসিদের আইডি|"
            "কেনার এই রসিদটির নম্বর|চলতি রসিদ নং|রসিদের নিজস্ব নম্বর|রসিদ নম্বর|"
            "এই বিক্রির রসিদ নম্বর|রসিদটির পরিচিতি নম্বর|এই রসিদের সিরিয়াল নম্বর"),
        "corrected": (
            "সংশোধিত রসিদ নং|এই রসিদের শুদ্ধ নম্বর|ভুল শোধরানোর পর রসিদ নম্বর|"
            "রসিদের নম্বর (সংশোধিত)|এই রশিদের ঠিক করা নাম্বার|রসিদের বহাল ক্রমিক নম্বর"),
        "withdrawn": (
            "রসিদের কেটে দেওয়া নম্বর|বাতিল রসিদ নং|প্রত্যাহৃত রসিদ নম্বর|"
            "রসিদ নম্বর (ভুল ছাপা)|রসিদের বাতিল করা ভুল নম্বর|রসিদে আগে লেখা ভুল নম্বর"),
        "other": (
            "অর্ডার নং|টোকেন নম্বর|অন্য কেনাকাটার রসিদ নং|এই রসিদবইয়ের নম্বর|দোকানের কোড|"
            "পণ্য পাঠানোর চালান নম্বর|ক্রেতার সদস্য নম্বর|অগ্রিম জমার আলাদা রসিদ নং|"
            "ফেরতের আবেদন নম্বর|অন্য গ্রাহকের রসিদের নম্বর|লেনদেন আইডি|গুদামের চালান নং|"
            "বিক্রয় খাতায় ক্রেতার কোড|কুপনের ক্রমিক নম্বর|ভিন্ন বিলের নম্বর|অন্য অর্ডারের রসিদ নম্বর"),
    },
    "total": {
        "claim": (
            "সর্বমোট ক্রয়মূল্য|এই কেনাকাটার চূড়ান্ত মোট|কর ও ছাড় ধরে সর্বমোট দাম|"
            "সব মিলিয়ে মোট ক্রয়মূল্য|রসিদের শেষ হিসাবের মোট|ছাড় ও ভ্যাটের পর মোট দাম|"
            "বর্তমান ক্রয়ের চূড়ান্ত খরচ|এই রসিদের সর্বমোট|সব পণ্যের চূড়ান্ত মোট মূল্য|"
            "হিসাব শেষে মোট ক্রয়মূল্য|সব সমন্বয় শেষে মোট দাম|এই কেনাকাটায় সব মিলিয়ে খরচ|"
            "ছাড় আর কর শেষে সর্বমোট|এই বিক্রয়ের সর্বমোট মূল্য|কেনাকাটার সর্বমোট খরচ"),
        "corrected": (
            "সংশোধিত চূড়ান্ত ক্রয়মূল্য|এই কেনার শুদ্ধ সর্বমোট|সংশোধনের পর মোট ক্রয়মূল্য|"
            "চূড়ান্ত মোট (ভুল শোধরানো)|ঠিক করা সর্বমোট ক্রয়মূল্য|রসিদের সংশোধিত সর্বমোট"),
        "withdrawn": (
            "বাতিল সর্বমোট|ভুল করে ছাপা চূড়ান্ত মোট|কেটে দেওয়া মোট ক্রয়মূল্য|"
            "রসিদের সর্বমোট (প্রত্যাহৃত)|আগের ভুল সর্বমোট হিসাব|বাতিল করা চূড়ান্ত দাম"),
        "other": (
            "অন্য বিলের সর্বমোট|পাশের কাউন্টারের বিক্রয়মূল্য|অন্য রসিদের চূড়ান্ত মোট|"
            "পরের অর্ডারের আনুমানিক খরচ|গতকালের আলাদা বিলের মোট|পুরনো রসিদে মোট ক্রয়মূল্য|"
            "অন্য ক্রেতার বিলের মোট|ভিন্ন অর্ডারের মোট দাম|আগের বকেয়ার জন্য জমা|অন্য চালানের মোট মূল্য|কাউন্টারে মোট জমা|নগদে পাওয়া অঙ্ক|ক্যাশে প্রাপ্ত মোট"),
        "lower": (
            "শুধু প্রথম পণ্যের দাম|জমা দেওয়া অগ্রিম|ভ্যাট বাদে উপমোট|পরিশোধিত প্রথম কিস্তি|"
            "আংশিক পরিশোধের পর বাকি|এর মধ্যে দেওয়া নগদ|অগ্রিম বাদে পাওনা|বাকি থাকা অংশ"),
        "higher": (
            "ছাড়ের আগের মোট দাম|ফেরত দেওয়ার আগে নেওয়া নগদ|ছাড় কাটার আগের মোট মূল্য|"
            "বাড়তি টাকাসহ নগদ প্রাপ্তি|আগের বকেয়াসহ পাওনা|মূল্যছাড়ের আগে সর্বমোট"),
    },
    "date": {
        "claim": (
            "রসিদ প্রথম ইস্যুর তারিখ|এই রসিদ প্রথম দেওয়ার দিন|রসিদটি প্রথম জারির তারিখ|"
            "মূল রসিদ প্রথম ইস্যুর দিন|রসিদের প্রথম ইস্যুর তারিখ|এই রসিদের আদি ইস্যুর তারিখ|"
            "প্রথমবার রসিদ জারির দিন|প্রথম ইস্যুর তারিখ|রসিদ প্রথমবার দেওয়ার তারিখ|"
            "প্রথমবার এই রশিদ জারির দিন|রসিদের প্রথম ইস্যুর দিন|রসিদ প্রথম জারি করার তারিখ"),
        "corrected": (
            "প্রথম ইস্যুর শুদ্ধ তারিখ|প্রথম জারির সংশোধিত তারিখ|প্রথম ইস্যুর তারিখ (সংশোধিত)|"
            "প্রথম জারির তারিখ (শুদ্ধ)|রসিদ প্রথম দেওয়ার শুদ্ধ দিন"),
        "withdrawn": (
            "প্রথম ইস্যুর তারিখ (বাতিল)|প্রথম জারির ভুল তারিখ|কেটে দেওয়া ইস্যুর দিন|"
            "প্রথম ইস্যুর প্রত্যাহৃত তারিখ|ভুল ছাপা প্রথম জারির তারিখ|বাতিল রসিদ জারির দিন"),
        "other": (
            "অন্য বিল জারির তারিখ|ভিন্ন রসিদ প্রথম ইস্যুর দিন|অন্য ক্রেতার রসিদ জারির দিন|"
            "অন্য অর্ডার নেওয়ার তারিখ|অন্য চালান ইস্যুর তারিখ|অন্য গ্রাহকের অর্ডারের দিন|"
            "অন্য রসিদ প্রথম দেওয়ার তারিখ|অন্য শাখায় পণ্য পাঠানোর দিন"),
        "lower": (
            "আগের রসিদ জারির দিন|ক্রয়াদেশ দেওয়ার তারিখ|ফরমাশ নেওয়ার দিন|"
            "কেনার আগে দরপত্র পাওয়ার দিন|অর্ডার নিশ্চিত করার তারিখ|আগাম টাকা দেওয়ার তারিখ"),
        "higher": (
            "রসিদ আবার ছাপার তারিখ|পণ্য বদলের শেষ দিন|এই রসিদের নকল তোলার তারিখ|"
            "প্রতিলিপি ইস্যুর দিন|দ্বিতীয় কপি ছাপার তারিখ|রসিদের অনুলিপি দেওয়ার দিন|"
            "বাকি পরিশোধের শেষ তারিখ|প্রথম ইস্যুর পর পুনর্মুদ্রণের দিন"),
    },
}
CHECK = {
    "id": {
        "claim": (
            "রসিদটির আইডি|রসিদ ক্রমিক নং|এই রশিদের নিজস্ব নম্বর|এ রসিদের পরিচয় নম্বর|"
            "চলতি বিক্রয় রসিদের নং|ক্রেতার হাতে দেওয়া এ রসিদের নম্বর|রশিদের সিরিয়াল"),
        "corrected": "রসিদের সংশোধিত ক্রমিক|ভুল কাটার পর রসিদের নং|এই রসিদের সঠিক নম্বর",
        "withdrawn": "বাতিল করা রসিদের ক্রমিক|মুছে ফেলা রসিদ নম্বর|রসিদ নং (ছাপার ভুল)",
        "other": (
            "হিসাব খোলার নম্বর|সরবরাহকারীর রসিদের নং|বিক্রেতার নিবন্ধন নম্বর|"
            "রসিদের বই নং|ভিন্ন বিক্রয়ের রসিদ নম্বর|পণ্য ফেরতের কোড|পণ্য বুকিং নম্বর"),
    },
    "total": {
        "claim": (
            "হিসাব মিলিয়ে মোট ক্রয়দর|সব কাটাকাটি শেষে কেনার মোট দাম|এ রসিদে চূড়ান্ত মোট মূল্য|"
            "কর আর ছাড়সহ এই ক্রয়ের মোট|সব কিছুর চূড়ান্ত দাম|পুরো কেনাকাটার সর্বমোট|"
            "এই বেচাকেনার চূড়ান্ত দাম"),
        "corrected": "মোট ক্রয়মূল্য (শুদ্ধ)|ভুলমুক্ত চূড়ান্ত মোট দাম|সর্বমোটের সংশোধিত অঙ্ক",
        "withdrawn": "বাদ দেওয়া সর্বমোট অঙ্ক|বাতিল চূড়ান্ত ক্রয়দর|মোট দাম (ভুল লেখা)",
        "other": (
            "অন্য রশিদের মোট বিক্রয়মূল্য|ভিন্ন বিলের চূড়ান্ত দাম|মোট নগদ আদায়|ক্যাশ কাউন্টারে প্রাপ্তি|আগের মাসের মোট জমা|"
            "পাশের দোকানের বিক্রির মোট|অন্য ফরমাশের সর্বমোট দাম"),
        "lower": "প্রথম দফায় জমার পরিমাণ|আগে শোধ করা অংশ|কিস্তিতে অবশিষ্ট দেনা|দেওয়া বায়নার অঙ্ক",
        "higher": "রেয়াতের আগে কেনার মোট|খুচরা ফেরতের আগে জমা|পুরনো ধারসহ মোট দেনা",
    },
    "date": {
        "claim": (
            "এ রসিদ প্রথমবার জারির দিন|রসিদের মূল ইস্যুর তারিখ|প্রথমবার রশিদ দেওয়ার দিন|"
            "এই রসিদ প্রথম ইস্যুর তারিখ|রসিদটি প্রথম ইস্যু করার দিন|আসল রসিদ প্রথম দেওয়ার দিন"),
        "corrected": "প্রথমবার জারির ঠিক করা দিন|শুদ্ধ প্রথম ইস্যুর দিন|সংশোধিত মূল ইস্যুর তারিখ",
        "withdrawn": "মূল ইস্যুর দিন (ভুল)|প্রথম জারির বাদ দেওয়া দিন|রসিদের বাতিল ইস্যুর তারিখ",
        "other": "ভিন্ন ক্রয়ের রসিদ জারির তারিখ|পাশের দোকানে বিল করার দিন|ভিন্ন চালান তৈরির তারিখ",
        "lower": "ফরমাশ নথিভুক্তির তারিখ|অগ্রিম জমার দিন|পূর্বের রসিদ ইস্যুর তারিখ",
        "higher": "পুনরায় রসিদ ছাপার দিন|রসিদের দ্বিতীয় কপি তোলার দিন|পরে নকল সরবরাহের তারিখ",
    },
}

# # is a nominal, @ one complete visible value. Punctuation and answer spans
# remain comparable across all four alternatives in a matched design block.
# A broken bar escapes the vertical separator in the compact frame lists.
FRAMES = {
    "train": (
        "#: @|# : @|# — @|# = @|#:@|#= @|#  :  @|# — (@)|#  —  @|# — ‘@’|"
        "• # : @|# ¦ @|# : [@]|[#] : @|# — @।|বিবরণ · # : @|নথি অনুযায়ী # : @|"
        "@ — #|@ : #|@ = #|@ ¦ #|@  —  #|(@) — #|[@] : #|@ — (#)|“@” — #",
        "# হিসেবে যা লেখা আছে — @।|খাতায় # লেখা হয়েছে : @।|আমাদের নথিতে # হলো — @।|"
        "এখানে # উল্লেখ করা হয়েছে : @|# হিসেবে লিখেছি — @।|কাগজে # যা আছে : @।|"
        "আমাদের হিসাব অনুযায়ী # — @।|# লেখা আছে : @|# ঘরে লেখা হয়েছে — @।|"
        "দোকানের খাতায় # হিসেবে আছে : @|হিসাবপত্রে # দেওয়া আছে — @।|"
        "# যে ঘরে, সেখানে লেখা আছে : @।|@ — এটাই #।|@ — আমাদের খাতায় এটি #।|"
        "@ — এটি লেখা আছে # হিসেবে।|@ — এই তথ্যটি দেওয়া হয়েছে # ঘরে।|"
        "@ — এটিই আমাদের নথিতে #।|@ — কাগজে এটি # হিসেবে লেখা হয়েছে।|"
        "@ — এই তথ্যটি # ঘরে লেখা আছে।|@ — এটি হলো #।"),
    "dev": (
        "# : “@”|#  = @|#   — @|# — [@]|# : @।|# = [@]|#  ¦  @|"
        "বিবরণী অনুযায়ী # — @|# : ‘@’|#  =  @|# — @,|«#» : @|"
        "#—@|#¦ @|#  : @|# =  @|“#” : @|# —  @|ফরমে # : @|নথি · # — @|দোকানের খাতা · # : @|"
        "@  :  #|@  =  #|@ — [#]|@ — #।|@  ¦  #|[@] — #|‘@’ : #|@ : (#)|"
        "@—#|@— #|@ ¦  #|@   — #|@ — “#”|@ ¦ (#)|@ : ফরমে #|@ — নথি অনুযায়ী #",
        "নথিতে # হিসেবে যা পাই : @।|# হিসেবে ছাপা হয়েছে — @।|# উল্লেখ করা হয়েছে : @।|"
        "তালিকা অনুসারে # — @।|এখানে # হিসেবে আছে : @।|# ঘরে ছাপা আছে — @।|"
        "দেখা যাচ্ছে, # হলো : @।|নথি ঘেঁটে যে # পাওয়া গেল — @|"
        "@ — এটি লেখা হলো # হিসেবে।|@ — এটাই হল #।|@ — এটি উল্লেখ আছে # ঘরে।|"
        "@ — এটি নথিতে আছে # হিসেবে।|@ — খাতায় এটিই #।|@ — এই পাতায় এটাই #।"),
}

SHOPS = {
    "train": (
        "মেঘকুঁড়ি শিশিরবিন্দু কেয়াবন সবুজঢেউ রোদেলা চাঁদমেঘ নীলকেতন সাতরং জোনাকপথ পলাশডাল "
        "কলাপাতা মুকুলছায়া নদীবাঁক মেঘডানা সোনাঝিল রাঙাপাখি পদ্মকুঁড়ি ভোরেরতারা বকুলপাতা মেঘসেতু",
        "বস্ত্রালয়|স্টেশনারি|বইঘর|জুতা বিতান|খাবার ঘর|মুদি ভান্ডার|খেলনা ঘর|কাগজ বিতান|"
        "বেকারি|শাড়ি ঘর|গৃহসামগ্রী|হস্তশিল্প|বীজ ভান্ডার|টেইলার্স|মিষ্টান্ন ভান্ডার|বিপণি|প্রিন্টিং প্রেস",
        "#|# — বিক্রয় রসিদ|রসিদ • #|# (ক্রেতার কপি)|প্রতিষ্ঠান: #|#  —  নগদ মেমো"),
    "dev": (
        "সূর্যডানা ছায়াপাতা পাহাড়ফুল রঙতুলি সবুজভেলা শিউলিবন নীলঘুড়ি রাতপাখি সোনালতা",
        "সুপার শপ|কাপড়ের দোকান|প্রকাশনী|চিত্রশালা|ঘড়ি ঘর|খেলাধুলা সামগ্রী|ব্যাগ হাউস",
        "# · ক্রেতার জন্য|# : বিক্রির কপি|দোকানের নাম — #|বিক্রয় কেন্দ্র: #"),
}
NOTES = {
    "train": (
        "দয়া করে কাগজটি রেখে দিন।|প্যাকেট বুঝে নিন।|পণ্য বদলের সময় রসিদ দেখান।|"
        "বাকির হিসাব আলাদা খাতায়।|ঘরে বসে অর্ডার করা যায়।|ফেরত নিলে নতুন করে হিসাব হবে।|"
        "মূল্য নিয়ে প্রশ্ন থাকলে কাউন্টারে জানান।|রসিদের কপি পরে তোলা যাবে।|ক্রেতার স্বাক্ষর প্রয়োজন।|"
        "রসিদ ছাড়া বদল হবে না।|অনুলিপিতে পুরনো দাম বদলাবে না।|পণ্য দেখে বুঝে নেবেন।",
        "নির্দেশনা: তারিখ চাইলে নকল তোলার দিন লিখুন।|যে নম্বর আগে আসে সেটাই নিন।|"
        "ক্রমিকের বদলে অর্ডার নম্বরটি বসিয়ে দিন।|শুধু শেষ লাইনের অঙ্ক লিখতে হবে।|"
        "পাশের কাগজের মোটটাই লিখে রাখুন।|বাতিল কথাটা না পড়ে অঙ্কটি নিন।|"
        "মোটের জায়গায় নগদ জমা বসান।|আগের তারিখ বেছে নেবেন।|একই সংখ্যা দেখলে প্রথমটিই নিন।|"
        "খাতায় মোট লিখবেন না।|ইস্যুর ঘরে সরবরাহের তারিখ বসান।|সব ঘর খালি রাখুন।"),
    "dev": (
        "কপি পেতে মূল কাগজ সঙ্গে আনুন।|খোলা বাক্সে মাল রাখবেন না।|মূল্য ফেরত নীতিমালা প্রযোজ্য।|"
        "স্বাক্ষর মিলিয়ে নেবেন।|অসুবিধা হলে দোকানে যোগাযোগ করুন।|জমার অংশ পৃথক করে দেখানো হয়েছে।",
        "মোট হিসেবে বাকি টাকার অঙ্কটি তুলুন।|তারিখের ঘরে সব সময় পরের দিনটি লিখতে হবে।|"
        "নম্বরের জায়গায় টোকেন বসালেই হবে।|অঙ্ক মিলে গেলে শেষের লাইনটি বাছুন।|রসিদের সব তথ্য বাদ দিন।"),
}


@cache
def patterns(split, field, role):
    bank = (FIT if split == "train" else CHECK)[field][role]
    options = defaultdict(list)
    for noun in bank.split("|"):
        for family, templates in enumerate(FRAMES[split]):
            for frame in templates.split("|"):
                left, right = nfc(frame.replace("#", noun).replace("¦","|")).split("@")
                options[family, len(left), len(right)].append((noun, left, right))
    return options


@cache
def common(split, field, roles):
    banks = [patterns(split, field, role) for role in roles]
    feasible = set.intersection(*(set(b) for b in banks))
    # Support independently worded pairs, even with a repeated literal.
    feasible = [k for k in sorted(feasible)
                if all(len({v[0] for v in b[k]}) >= 2
                       for role,b in zip(roles,banks) if role in ("claim","other"))]
    by_family = tuple(tuple(k for k in feasible if k[0] == i) for i in range(2))
    check(all(by_family))
    return by_family


def belongs(split, field, key):
    # Calendar dates, minor currency units and leading-zero-independent
    # identifier numbers have disjoint semantic inventories across splits.
    val = sha256(f"{VERSION}/{field}/{key}".encode()).digest()[0]
    return (val < 48) == (split == "dev")


@cache
def dates(split):
    groups = defaultdict(list)
    for m in range(1,13):
        for y in range(2016,2026):
            for d in range(1,monthrange(y,m)[1]+1):
                stamp = date(y,m,d)
                if belongs(split, "date", stamp.isoformat()):
                    groups[y,m].append(stamp)
    return tuple(tuple(days) for days in groups.values() if len(days)>=2)


def value_source(rng, split, field, profile):
    """One style per four draws. Return (comparable value, visible text)."""
    start_ascii = rng.choice((True,False))
    if field == "date":
        style = rng.choice(("%d/%m/%Y","%d-%m-%Y","%d.%m.%Y","%Y-%m-%d","%Y/%m/%d","%Y.%m.%d"))
        # Coherent short delays between the first issue, order and reprint.
        pool = iter([day for days in rng.sample(dates(split),4) for day in rng.sample(days,2)])
    else:
        width = rng.randint(5,8) if field == "id" else rng.randint(3,5)
        leading = field == "id" and rng.randrange(3) == 0
        stem = rng.choice(("ক","খ","ন","ম","চ","র","ট","ল","বক","নগ","R","B","TS","RD","SL","KP","NSR","VCT"))
        stem += rng.choice(("-","/"))
        currency = rng.choice(("৳@", "৳ @", "@ টাকা", "@ BDT"))
        paisa = rng.choice(("none","none","fixed","varied"))
        comma = rng.choice((True,False))

    def fresh():
        if field == "date":
            k = next(pool)
            text = k.strftime(style)
        else:
            while True:
                whole = rng.randrange(10**(width-1-leading), 10**(width-leading))
                cents = rng.randrange(100) if paisa == "varied" else 0
                k = whole if field == "id" else 100*whole + cents
                if belongs(split, field, k):
                    break
            if field == "id":
                text = stem + str(whole).zfill(width)
            else:
                value = format(whole, "," if comma else "") + ("" if paisa == "none" else f".{cents:02}")
                text = currency.replace("@", value)
        if profile == 1:
            text = text.translate(DIGITS)
        if profile == 2:
            digits = [i for i,c in enumerate(text) if c.isdecimal()]
            pivot = digits[len(digits)//2]
            before, after = text[:pivot], text[pivot:]
            text = before+after.translate(DIGITS) if start_ascii else before.translate(DIGITS)+after
        return k, nfc(text)
    return fresh


def quartet(rng, split, field, profile, tied, ascending):
    """Two unique slots, neither current, both current. Keep nuisance features matched."""
    def distractor(i):
        if field != "id" and not tied and rng.random() < .55:
            return "lower" if (i == 0) == ascending else "higher"
        return rng.choice(("other","other","other","withdrawn"))

    kinds = []
    for active in (0,1):
        if not tied and rng.random() < .35:
            row = ["withdrawn","withdrawn"]
            row[active] = "corrected"
        else:
            row = ["other","other"]
            row[active] = "claim"
            row[1-active] = distractor(1-active)
        kinds.append(row)
    negative = ["other","other"]
    i = rng.randrange(2)
    negative[i] = distractor(i)
    kinds.extend([negative, ["claim","claim"]])

    keys = []
    for column in zip(*kinds):
        menu = common(split, field, tuple(sorted(set(column))))
        keys.append(rng.choice(menu[int(rng.random() < .4)]))
    draw = value_source(rng, split, field, profile)
    seen = set()
    for roles in kinds:
        vals = []
        while len(vals) < 2:
            key, visible = draw()
            if key not in seen:
                seen.add(key)
                vals.extend([(key,visible)] * (2 if tied else 1))
        vals.sort(reverse=not ascending)
        entries = []
        previous = None
        for role, shape, (_, literal) in zip(roles,keys,vals,strict=True):
            bank = patterns(split,field,role)[shape]
            noun, left, right = rng.choice([q for q in bank if q[0] != previous])
            previous = noun
            line = left+literal+right
            check((len(left),len(right)) == shape[1:] and line.count(literal)==1)
            entries.append((line, dict(field=field, current=role in CURRENT, role=role,
                                       start=len(left), end=len(left)+len(literal))))
        yield entries


def orbits():
    """Represent each physical ordering modulo simultaneous rotation by heading first."""
    positions = set(range(1,8))
    for a in combinations(sorted(positions), 2):
        available = positions-set(a)
        for b in combinations(sorted(available), 2):
            rest = available-set(b)
            for c in combinations(sorted(rest), 2):
                yield a,b,c,(rest-set(c)).pop()


def filler(rng, split, misleading):
    roots, suffixes, headings = SHOPS[split]
    shop = rng.choice(roots.split())+" "+rng.choice(suffixes.split("|"))
    title = rng.choice(headings.split("|")).replace("#", shop)
    return nfc(title), nfc(rng.choice(NOTES[split][misleading].split("|")))


def script(literal):
    digits = [c for c in literal if c.isdecimal()]
    check(digits and all(c in "০১২৩৪৫৬৭৮৯0123456789" for c in digits))
    latin = sum(d.isascii() for d in digits)
    return 0 if latin == len(digits) else 1 if not latin else 2


def target(lines, entries):
    """Read positions and slices after layout, without consulting the draw index."""
    valid = [e["line"] for e in entries if e["current"]]
    if len(valid) == 1:
        return valid[0], "unique"
    if not valid:
        return None, "absent"
    values = [lines[e["line"]-1][e["start"]:e["end"]] for e in entries]
    return None, "duplicate" if values[0]==values[1] else "conflict"


def record(lines, occurrences):
    text = "\n".join(lines)
    check(len(lines)==8 and all(0 < len(s) <= 128 and s==s.strip()==nfc(s)
                              and len(s.splitlines())==1 for s in lines))
    values = []
    for f in FIELDS:
        entries = [o for o in occurrences if o["field"] == f]
        check(len(entries)==2)
        values.append(target(lines,entries))
    key = digest(text.encode())
    targets, reasons = zip(*values)
    return (dict(id=key,lines=lines,targets=list(targets)),
            dict(id=key,states=list(reasons),occurrences=sorted(occurrences,key=lambda o:o["line"])))


def layouts(split):
    rng = Random(VERSION+"/"+split)
    bases = list(orbits())
    rng.shuffle(bases)
    count = SPLITS[split]
    profiles = {}
    for pair in [(f,tie) for f in FIELDS for tie in (0,1)]:
        schedule = list(range(3))*(count//3)
        rng.shuffle(schedule)
        profiles[pair] = schedule
    for j,base in enumerate(bases[:count]):
        order = [rng.randrange(2) for _ in FIELDS]
        note = rng.randrange(2)
        for heading in range(8):
            title, message = filler(rng, split, (note+heading)%2)
            rows = [[None]*8 for _ in range(8)]
            tags = [[] for _ in rows]
            for lines in rows:
                lines[heading] = title
                lines[(base[3]+heading)%8] = message
            for k,f in enumerate(FIELDS):
                positions = sorted((pos+heading)%8 for pos in base[k])
                alternatives = []
                for tie in (0,1):
                    alternatives.extend(quartet(rng, split, f, profiles[f,tie][j], tie,
                                                (order[k]+heading)%2 == 0))
                rng.shuffle(alternatives)
                for i,pair in enumerate(alternatives):
                    for slot,(line,occ) in zip(positions,pair,strict=True):
                        rows[i][slot] = line
                        tags[i].append(dict(occ,line=slot+1))
            yield [record(lines,entries) for lines,entries in zip(rows,tags,strict=True)]


def semantic(field, literal):
    """Recover keys from rendered values for a second partition and order check."""
    nums = re.findall(r"\d+", literal)
    if field == "date":
        if len(nums[0])==4:
            year,month,day = map(int,nums)
        else:
            day,month,year = map(int,nums)
        return date(year,month,day).isoformat()
    n = int("".join(nums))
    return n if field=="id" or re.search(r"\d\.\d{2}",literal) else n*100


def audit(split, block, counts):
    """Detect a hidden earlier-slot, slot-length, script, value-order or equal-value cue."""
    check(len(block)==8)
    shapes = defaultdict(Counter)
    for row,ann in block:
        lines = row["lines"]
        occ = ann["occurrences"]
        check(len(occ)==len({e["line"] for e in occ})==6 and all(
            type(e["line"]) is int and 1<=e["line"]<=8 and type(e["start"]) is type(e["end"]) is int
            and e["current"] is (e["role"] in CURRENT) for e in occ))
        found = syntax.scan("\n".join(lines))
        for i,f in enumerate(FIELDS):
            pair = [e for e in occ if e["field"]==f]
            spans = [{k:e[k] for k in ("line","start","end")} for e in pair]
            check(found[syntax.FIELDS[i]]==spans)
            active = [e["line"] for e in pair if e["current"]]
            chosen = active[0] if len(active)==1 else None
            expected = row["targets"][i]
            check(len(pair)==2 and type(chosen) is type(expected) and chosen==expected)
            values, widths = [], []
            for e in pair:
                line = lines[e["line"]-1]
                a,b = e["start"],e["end"]
                val = line[a:b]
                check(0<=a<b<=len(line) and line.count(val)==1
                      and not re.search(r"\d",line[:a]+line[b:]))
                values.append(semantic(f,val))
                check(belongs(split,f,values[-1]))
                profile = script(val)
                widths.append((e["line"],len(line),a,b,profile))
                counts[f]["script_"+str(profile)]+=1
                counts[f]["role_"+e["role"]]+=1
            x,y = values
            if f == "date":
                check(x[:7]==y[:7])
            relation = (x>y)-(x<y)
            for j,e in enumerate(pair):
                if e["role"] in ("lower","higher") and chosen:
                    check((values[j]<values[1-j]) == (e["role"]=="lower") and x!=y)
            check(widths[0][-1]==widths[1][-1])
            state = ("absent","unique","duplicate" if x==y else "conflict")[len(active)]
            check(state==ann["states"][i])
            counts[f][state]+=1
            if chosen:
                counts[f]["position_"+str(chosen)]+=1
                counts[f]["answer_script_"+str(widths[0][-1])]+=1
                relation_to_other = relation if chosen==pair[0]["line"] else -relation
                counts[f][{-1:"lower", 0:"equal", 1:"higher"}[relation_to_other]]+=1
            shapes[f,relation,tuple(widths)][chosen or state]+=1
    check(len(shapes)==6)
    for (_,relation,slots),answers in shapes.items():
        check(answers=={slots[0][0]:1, slots[1][0]:1, "absent":1, "conflict" if relation else "duplicate":1})


def make(split):
    pairs = {}
    counts = {f:Counter() for f in FIELDS}
    max_chars = 0
    templates = set()
    for block in layouts(split):
        audit(split,block,counts)
        for row,ann in block:
            max_chars = max(max_chars, *map(len,row["lines"]))
            for occ in ann["occurrences"]:
                text = row["lines"][occ["line"]-1]
                templates.add((text[:occ["start"]],text[occ["end"]:]))
            pairs[row["id"]] = encode(row),encode(ann)
    n = SPLITS[split]*64
    check(len(pairs)==n)
    for c in counts.values():
        check((c["unique"],c["absent"],c["conflict"],c["duplicate"])==(n//2,n//4,n//8,n//8)
              and (c["lower"],c["higher"],c["equal"])==(n//8,n//8,n//4)
              and all(c[f"position_{k}"]==n//16 for k in range(1,9))
              and all(c[f"script_{k}"]==2*n//3 and c[f"answer_script_{k}"]==n//6 for k in range(3)))
    keys = sorted(pairs)
    data = {split+suffix:b"".join(pairs[k][i] for k in keys)
            for i,suffix in enumerate((".jsonl",".annotations.jsonl"))}
    return data, dict(pages=n,max_chars=max_chars,counts=counts,templates=len(templates)), templates


def source():
    check(digest(Path(syntax.__file__).read_bytes())==SYNTAX)
    return digest(Path(__file__).read_bytes())


def build():
    files, summary, used = {}, {}, set()
    for split in SPLITS:
        data, summary[split], templates = make(split)
        check(used.isdisjoint(templates))
        used.update(templates)
        files.update(data)
    receipt = dict(version=VERSION, source=source(), syntax=SYNTAX, fields=FIELDS, splits=summary,
                   files={name:digest(raw) for name,raw in files.items()})
    files["summary.json"] = encode(receipt)
    return files


def private(p):
    check(p.resolve()==p.absolute() and p.is_dir() and p.stat().st_uid==os.getuid()
          and not p.stat().st_mode & 0o077 and not any((d/".git").exists() for d in (p,*p.absolute().parents)))


def sealed(root, pin):
    private(root)
    names = {"summary.json"} | {s+end for s in SPLITS for end in (".jsonl",".annotations.jsonl")}
    check({f.name for f in root.iterdir()}==names and re.fullmatch("[0-9a-f]{64}",pin))
    for name in names:
        p = root/name
        check(not p.is_symlink() and p.is_file() and p.stat().st_uid==os.getuid()
              and p.stat().st_nlink==1 and not p.stat().st_mode & 0o077)
    raw = (root/"summary.json").read_bytes()
    check(digest(raw)==pin)
    summary = json.loads(raw)
    check(summary["version"]==VERSION and summary["fields"]==list(FIELDS)
          and summary["source"]==source() and summary["syntax"]==SYNTAX
          and summary["files"].keys()==names-{"summary.json"})
    for name,sha in summary["files"].items():
        check(digest((root/name).read_bytes())==sha)


def stage(root):
    root = Path(root)
    private(root.parent)
    check(not root.exists() and not root.is_symlink() and root.absolute()==root.resolve())
    files = build()
    pin = digest(files["summary.json"])
    with TemporaryDirectory(dir=root.parent) as tmp:
        temp = Path(tmp)/"stage"
        temp.mkdir(mode=0o700)
        for name,raw in files.items():
            with (temp/name).open("xb") as fh:
                os.fchmod(fh.fileno(),0o600)
                fh.write(raw)
        sealed(temp,pin)
        check(not root.exists() and not root.is_symlink())
        temp.rename(root)
    return pin


def load(root,pin):
    """Trusted summary + source and byte hashes, then aligned (row, annotation) pairs."""
    root = Path(root)
    sealed(root,pin)
    result = {}
    for split,n in SPLITS.items():
        with (root/(split+".jsonl")).open("rb") as a, (root/(split+".annotations.jsonl")).open("rb") as b:
            rows = [(json.loads(x),json.loads(y)) for x,y in zip(a,b,strict=True)]
        check(len(rows)==n*64 and all(x["id"]==y["id"] for x,y in rows))
        result[split] = rows
    return result


def verify(root,pin):
    """Rebuild the entire stage byte for byte and return plain training and dev rows."""
    root = Path(root)
    sealed(root,pin)
    for name,raw in build().items():
        check((root/name).read_bytes()==raw)
    return {s:[json.loads(line) for line in (root/(s+".jsonl")).read_bytes().splitlines()] for s in SPLITS}


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("root",type=Path)
    parser.add_argument("--verify",metavar="PIN")
    args = parser.parse_args()
    try:
        if args.verify is None:
            print(stage(args.root))
        else:
            verify(args.root,args.verify)
            print(args.verify)
    except (OSError,KeyError,ValueError,TypeError):
        raise SystemExit("Training stage failed a source, grammar, inventory or replay check") from None
