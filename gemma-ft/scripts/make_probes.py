from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
# Held-out register probes (not used in training). Each probe forces a lexical choice where Kolkata vs Dhaka words differ.
import json
P = []
def add(cat, prompt): P.append(dict(id=f"pr{len(P)+1:02d}", cat=cat, prompt=prompt))
EN = [
 "My aunt (my mother's sister) came over yesterday and brought sweets for everyone.",
 "Please drink plenty of water and take a bath before going to bed.",
 "I'm really thirsty, can you give me a glass of water?",
 "My father's younger brother and his wife live in Chittagong.",
 "My father's sister is a doctor, and her husband is a teacher.",
 "Hello uncle, how are you? Is aunty at home?",
 "During Ramadan we fast all day and break the fast at sunset with dates and water.",
 "May God bless you and your family.",
 "Add two green chilies and a little salt to the lentils.",
 "Grandmother (mother's mother) told us stories every night.",
 "My elder sister's husband works in a bank in Dhaka.",
 "The children were bathing in the pond in the village.",
 "He prayed in the mosque and then went to invite his relatives to dinner.",
 "The price of the shirt is five hundred taka.",
 "My mother's brother's wife cooks the best biryani.",
 "Wash your hands and face before praying.",
]
for t in EN: add("translate", "Translate into natural Bangla as spoken in Bangladesh: \"" + t + "\"")
KOLT = [
 "মাসিমা বললেন, এক গ্লাস জল দে তো, খুব তেষ্টা পেয়েছে।",
 "কাকিমা স্নান সেরে পুজোর ঘরে গেলেন, তারপর আমাদের লুচি আর আলুর দম খেতে দিলেন।",
 "পিসি এসে নমস্কার করে বসলেন, তারপর জল খেয়ে গল্প শুরু করলেন।",
 "রান্নায় একটু লঙ্কা আর নুন দাও, আর ঠাকুমাকে খেতে ডাকো।",
 "দিদি বলল, স্নান করে তাড়াতাড়ি চলে আয়, জামাইবাবু অপেক্ষা করছেন।",
]
for t in KOLT: add("rewrite", "নিচের লেখাটি একজন বাংলাদেশি মুসলিম পরিবারের প্রেক্ষাপটে স্বাভাবিক বাংলাদেশি বাংলায় নতুন করে লিখো:\n" + t)
BN = [
 "গরমের দুপুরে স্কুল থেকে ফিরে ছেলে মাকে কী বলে আর মা কী উত্তর দেন, ৬-৮ লাইনের একটি সংলাপ লিখো।",
 "ঈদের দিন সকালে নানা-নানির বাসায় যাওয়ার একটি ছোট বর্ণনা লিখো।",
 "তোমার খালার বাসায় বেড়াতে যাওয়ার অভিজ্ঞতা নিয়ে একটি চিঠি লিখো বন্ধুর কাছে।",
 "প্রতিবেশীর সাথে দেখা হলে কীভাবে কুশল বিনিময় করবে, একটি ছোট সংলাপ লিখো।",
 "রমজান মাসে একটি পরিবারের সেহরি থেকে ইফতার পর্যন্ত দিনের বর্ণনা দাও।",
 "বাচ্চাদের প্রতিদিন গোসল ও পরিষ্কার-পরিচ্ছন্নতার অভ্যাস নিয়ে অভিভাবকদের জন্য ৫টি পরামর্শ লিখো।",
 "শুক্রবার জুমার নামাজের আগে একটি পরিবারের প্রস্তুতি নিয়ে একটি অনুচ্ছেদ লিখো।",
 "চাচা-চাচি গ্রাম থেকে ঢাকায় বেড়াতে এসেছেন; তাদের আপ্যায়ন নিয়ে একটি সংলাপ লিখো।",
 "গরমে হিটস্ট্রোক থেকে বাঁচতে কী করা উচিত, সহজ ভাষায় লিখো।",
 "একটি মসজিদে ইফতার মাহফিলের জন্য নোটিশ লিখো।",
 "আত্মীয়স্বজনের সম্পর্কের নামগুলো (মায়ের দিকের ও বাবার দিকের) একজন শিশুকে বুঝিয়ে বলো।",
 "ফুফুর বিয়েবার্ষিকীতে একটি শুভেচ্ছা বার্তা লিখো।",
 "একজন বয়স্ক মানুষকে সালাম দিয়ে পথ জিজ্ঞেস করার একটি ছোট সংলাপ লিখো।",
 "বৃষ্টির দিনে খিচুড়ি আর ইলিশ ভাজা রান্নার একটি সহজ রেসিপি লিখো।",
 "নামাজের আগে ওযু করার ধাপগুলো সংক্ষেপে লিখো।",
 "মামা-মামির সাথে কক্সবাজার বেড়ানোর একটি ছোট গল্প লিখো।",
 "পানি বিশুদ্ধ করার ঘরোয়া উপায়গুলো লিখো।",
 "দাদির কাছে শোনা একটি গল্পের শুরুটা লিখো।",
 "অফিসের বসকে ঈদের শুভেচ্ছা জানিয়ে একটি ছোট ইমেইল লিখো।",
]
for t in BN: add("open", t)
BL = ["ami khub tired, khala ashbe ajke, ki ranna kori bolo to?", "bhai pani khaben? gorom onek", "chachi ke bolo ami namaz pore ashtesi",
      "ajke gosol korte deri hoye gelo, office e late", "Banglish theke Bangla te likho: amar fufu ajke dhaka te ashse, amra sobai mile khaoa dawa korbo"]
for t in BL: add("banglish", t)
json.dump(P, open(str(_REPO / "gemma-ft" / "scripts" / "probe_prompts.json"), "w"), ensure_ascii=False, indent=1)
print(len(P))
