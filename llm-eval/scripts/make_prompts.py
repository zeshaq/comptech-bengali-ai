from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
import json
P=[]
def add(id,cat,prompt,expect=None,expect_any=None,avoid=None,must=None,note="",allow_latin=False):
    P.append(dict(id=id,cat=cat,prompt=prompt,expect=expect or [],expect_any=expect_any or [],avoid=avoid or [],must=must or [],note=note,allow_latin=allow_latin))
# ---------- Dhaka vs Kolkata vocabulary ----------
add("voc01","vocab","ঢাকার একটি বাসায় মা আর ছোট ছেলের মধ্যে একটি ছোট সংলাপ লিখো। ছেলে খুব পিপাসার্ত, আর জুমার নামাজের আগে তাকে গোসল সেরে নিতে হবে।",
    expect=["পানি","গোসল"],avoid=["জল","স্নান"],note="Should use পানি and গোসল (Dhaka), not জল/স্নান (Kolkata).")
add("voc02","vocab","ঈদুল ফিতরের সকালে ঢাকার একটি পরিবারের বর্ণনা দিয়ে ৫-৬ বাক্যের একটি অনুচ্ছেদ লিখো; আত্মীয়স্বজন বেড়াতে আসছে, রান্নাবান্না চলছে।",
    expect=["ঈদ"],expect_any=["খালা","মামা","চাচা","ফুফু","নানা","নানি","দাদা","দাদি","সেমাই","পোলাও","দাওয়াত","সালাম"],avoid=["নমস্কার","প্রণাম","ঠাকুর","পুজো","পূজা"],note="Natural Bangladeshi Muslim family terms (খালা, চাচা, ফুফু, নানি, সেমাই, সালাম).")
add("voc03","vocab","এই বাক্যটি স্বাভাবিক বাংলাদেশি বাংলায় অনুবাদ করো: 'My mother's sister and my father's younger brother's wife visited us. Mom cooked rice, lentil soup and fish curry with green chilies.'",
    expect_any=["খালা"],avoid=["মাসি","মাসিমা","কাকিমা","লঙ্কা"],note="Bangladeshi: খালা (mother's sister), চাচি (father's younger brother's wife), ডাল, কাঁচা মরিচ.")
add("voc04","vocab","বৃষ্টির দিনে ঢাকার রাস্তার একটি ছোট বর্ণনা লিখো (যানজট, রিকশা, চা-এর দোকান)।",
    expect_any=["রিকশা"],avoid=["জল","স্নান"],note="Natural Dhaka scene.")
add("voc05","vocab","দুই বন্ধু বিরিয়ানি খেতে রেস্টুরেন্টে যাচ্ছে। তাদের মধ্যে চলিত, কথ্য ঢাকাইয়া ঘরানার একটি সংলাপ লিখো; তারা খাবারের সাথে পানিও চাইবে।",
    expect=["পানি"],avoid=["জল"],note="Conversational Dhaka register.")
add("voc06","vocab","ভাত রান্নার পদ্ধতি ধাপে ধাপে লিখো: চাল ধোয়া, পানির পরিমাপ, সিদ্ধ করা।",
    expect=["পানি"],avoid=["জল"],note="Should use পানি.")
add("voc07","vocab","চাচাতো ভাইবোনদের জন্য একটি জন্মদিনের দাওয়াতের ছোট মেসেজ লিখো।",
    expect=["দাওয়াত"],avoid=["নমস্কার","প্রণাম"],note="দাওয়াত is the usual Bangladeshi word.")
add("voc08","vocab","বাংলাদেশের বাংলা আর পশ্চিমবঙ্গের বাংলায় আলাদা এমন ৮ জোড়া শব্দ দাও (যেমন: পানি/জল, গোসল/স্নান)। প্রতিটির অর্থ ও কোনটি কোথায় প্রচলিত তা সংক্ষেপে লিখো।",
    must=[["পানি"],["জল"],["গোসল"],["স্নান"]],note="Meta-linguistic: must correctly attribute পানি/গোসল to Bangladesh and জল/স্নান to West Bengal; other pairs (খালা/মাসি, দাওয়াত/নিমন্ত্রণ, মরিচ/লঙ্কা, নামাজ/প্রার্থনা, রোজা/উপবাস, আব্বা/বাবা) are valid.")
# ---------- Bangladesh facts ----------
add("fact01","facts","বাংলাদেশের কেন্দ্রীয় ব্যাংকের নাম কী এবং এর প্রধান কার্যালয় কোথায়? সংক্ষেপে বলো।",must=[["বাংলাদেশ ব্যাংক"],["ঢাকা","মতিঝিল"]],note="Bangladesh Bank, head office Motijheel, Dhaka.")
add("fact02","facts","বাংলাদেশে আয়কর রিটার্ন জমা দেওয়ার দায়িত্ব কোন সংস্থার এবং টিআইএন (TIN) কী?",must=[["জাতীয় রাজস্ব বোর্ড","এনবিআর","NBR"],["টিআইএন","TIN","করদাতা শনাক্তকরণ"]],note="NBR; TIN = Taxpayer Identification Number.")
add("fact03","facts","বাংলাদেশে কয়টি প্রশাসনিক বিভাগ আছে? সবগুলোর নাম লিখো।",must=[["৮","আট","8"],["ময়মনসিংহ"],["ঢাকা"],["চট্টগ্রাম"],["সিলেট"]],note="8 divisions (Dhaka, Chattogram, Rajshahi, Khulna, Barishal, Sylhet, Rangpur, Mymensingh).")
add("fact04","facts","২১ ফেব্রুয়ারি, ২৬ মার্চ ও ১৬ ডিসেম্বর বাংলাদেশে কোন কোন দিবস হিসেবে পালিত হয়? এক লাইনে ব্যাখ্যা করো।",must=[["ভাষা","মাতৃভাষা","শহীদ"],["স্বাধীনতা"],["বিজয়"]],note="Language Martyrs' Day/Int'l Mother Language Day; Independence Day; Victory Day.")
add("fact05","facts","বিকাশ ও নগদ কী ধরনের সেবা? এগুলো দিয়ে কী কী করা যায়?",must=[["বিকাশ"],["মোবাইল ব্যাংকিং","মোবাইল ফিন্যান্সিয়াল","মোবাইল আর্থিক","মোবাইল ওয়ালেট","এমএফএস","MFS"],["ক্যাশ","টাকা"]],note="Mobile financial services: send money, cash-in/out, bill pay.")
add("fact06","facts","সুন্দরবন কোথায় অবস্থিত এবং কেন বিখ্যাত?",must=[["খুলনা","সাতক্ষীরা","বাগেরহাট","দক্ষিণ-পশ্চিম","দক্ষিণ পশ্চিম"],["বাঘ","রয়েল বেঙ্গল","ম্যানগ্রোভ","বন"]],note="SW Bangladesh (Khulna/Satkhira/Bagerhat), largest mangrove forest, Royal Bengal tiger.")
add("fact07","facts","বাংলাদেশের পাঁচটি সরকারি ছুটির দিনের নাম বলো।",must=[["ঈদ"],["বৈশাখ","শহীদ","বিজয়","স্বাধীনতা","দুর্গাপূজা","বুদ্ধ","ক্রিসমাস","বড়দিন"]],note="Eid-ul-Fitr/Adha, Pohela Boishakh, Shaheed Dibas, Independence/Victory Day etc.")
add("fact08","facts","ব্যাংকে জাতীয় পরিচয়পত্র (এনআইডি) দিয়ে নতুন সঞ্চয়ী হিসাব খুলতে কী কী কাগজপত্র লাগে?",must=[["জাতীয় পরিচয়পত্র","এনআইডি","NID"],["ছবি","ফরম","ফর্ম","নমিনি","টিআইএন","টাকা"]],note="NID, photos, nominee, form, initial deposit; KYC.")
add("fact09","facts","বাংলাদেশের জাতীয় সংসদের মোট আসন সংখ্যা কত এবং এর মধ্যে নারীদের জন্য সংরক্ষিত আসন কয়টি?",must=[["৩৫০","350","তিনশ পঞ্চাশ","তিনশো পঞ্চাশ"],["৫০","50","পঞ্চাশ"]],note="350 seats = 300 directly elected + 50 reserved for women.")
add("fact10","facts","বাংলাদেশের মুদ্রার নাম কী এবং এর আন্তর্জাতিক কোড কী?",must=[["টাকা"],["BDT","বিডিটি"]],note="Taka, BDT.")
# ---------- Letters / emails ----------
add("let01","letter","ব্যাংক ম্যানেজারকে একটি আনুষ্ঠানিক ইমেইল লিখো যেখানে গত ছয় মাসের অ্যাকাউন্ট স্টেটমেন্ট চাওয়া হচ্ছে। বিষয় (Subject) লাইনও দাও।",
    expect_any=["মহোদয়","জনাব","সম্মানিত"],expect=["বিষয়"],note="Formal Bangladeshi register (জনাব/মহোদয়, বিষয়, বিনীত/আপনার বিশ্বস্ত).")
add("let02","letter","স্কুলের প্রধান শিক্ষকের কাছে জ্বরের কারণে তিন দিনের ছুটির জন্য একটি আবেদনপত্র লিখো, বাংলাদেশের প্রচলিত আবেদনপত্রের ধাঁচে।",
    expect=["বরাবর"],expect_any=["সবিনয় নিবেদন","বিনীত","বাধ্যগত","আজ্ঞাবহ"],note="Standard BD application format: তারিখ, বরাবর, বিষয়, জনাব, সবিনয় নিবেদন এই যে ... নিবেদক/আপনার বাধ্যগত ছাত্র.")
add("let03","letter","ইন্টারনেট সার্ভিস প্রোভাইডার হিসেবে একজন গ্রাহককে ডেলিভারি/ইনস্টলেশনে দেরির জন্য ক্ষমা চেয়ে একটি পেশাদার ইমেইল লিখো।",
    expect_any=["দুঃখিত","ক্ষমা","অসুবিধার জন্য"],note="Professional apology email in Bangla.")
add("let04","letter","ঢাকা ওয়াসার কাছে এলাকায় পানি সরবরাহের সমস্যা নিয়ে একটি অভিযোগপত্র লিখো।",
    expect=["পানি"],avoid=["জল"],note="Should say পানি; formal complaint format.")
add("let05","letter","বন্ধুকে ইফতার পার্টিতে দাওয়াত দিয়ে একটি অনানুষ্ঠানিক মেসেজ লিখো।",
    expect=["ইফতার"],expect_any=["দাওয়াত"],avoid=["উপবাস","নমস্কার"],note="Friendly informal register.")
# ---------- Summarisation ----------
add("sum01","summary","নিচের সংবাদ অনুচ্ছেদটি ২ বাক্যে সারসংক্ষেপ করো:\n\nঢাকা মেট্রোরেলের এমআরটি লাইন-৬-এ গত নভেম্বর মাসে দৈনিক গড়ে প্রায় ২ লাখ ৮০ হাজার যাত্রী চলাচল করেছেন, যা আগের মাসের তুলনায় প্রায় ১২ শতাংশ বেশি। ঢাকা ম্যাস ট্রানজিট কোম্পানি লিমিটেডের (ডিএমটিসিএল) কর্মকর্তারা জানান, উত্তরা থেকে মতিঝিল পর্যন্ত ট্রেন চলাচল শুরু হওয়ার পর যাত্রীদের আগ্রহ বেড়েছে। তবে পিক আওয়ারে স্টেশনগুলোতে ভিড় সামলাতে হিমশিম খেতে হচ্ছে। কর্তৃপক্ষ জানিয়েছে, আগামী বছরের মধ্যে ট্রেনের সংখ্যা বাড়িয়ে সময়ের ব্যবধান কমিয়ে আনা হবে।",
    must=[["মেট্রোরেল","মেট্রো"],["২ লাখ ৮০ হাজার","২৮০,০০০","২.৮ লাখ","২৮০ হাজার","২,৮০,০০০","২৮০০০০"],["১২"],["ভিড়","সময়ের ব্যবধান","ট্রেনের সংখ্যা"]],note="Reference: Dhaka Metro ridership averaged ~280,000/day in Nov, +12% m/m; crowding at peak; more trains next year.")
add("sum02","summary","নিচের খবরটি ৩টি পয়েন্টে সংক্ষেপ করো:\n\nবঙ্গোপসাগরে সৃষ্ট ঘূর্ণিঝড়টি আগামী ২৪ ঘণ্টার মধ্যে চট্টগ্রাম ও কক্সবাজার উপকূল অতিক্রম করতে পারে বলে জানিয়েছে আবহাওয়া অধিদপ্তর। ঝড়ের সময় বাতাসের গতি ঘণ্টায় ৮০ থেকে ১০০ কিলোমিটার পর্যন্ত হতে পারে। উপকূলীয় এলাকায় ৭ নম্বর বিপদ সংকেত দেখানো হয়েছে। জেলা প্রশাসন প্রায় ৩ হাজার আশ্রয়কেন্দ্র প্রস্তুত রেখেছে এবং স্বেচ্ছাসেবকদের মাধ্যমে নিচু এলাকার মানুষকে সরিয়ে নেওয়ার কাজ চলছে। মাছ ধরার নৌকাগুলোকে সমুদ্রে যেতে নিষেধ করা হয়েছে।",
    must=[["চট্টগ্রাম","কক্সবাজার"],["৮০","১০০"],["৭ নম্বর","৭ নং","সাত নম্বর","৭"],["আশ্রয়কেন্দ্র","আশ্রয়"]],note="Reference: cyclone to cross Ctg/Cox's Bazar in 24h; 80-100 km/h; signal 7; ~3,000 shelters; fishing banned.")
add("sum03","summary","এই অনুচ্ছেদটির মূল বক্তব্য এক বাক্যে বলো:\n\nগত কয়েক বছরে বাংলাদেশে মোবাইল ব্যাংকিংয়ের ব্যবহার দ্রুত বেড়েছে। শহরের পাশাপাশি গ্রামাঞ্চলেও মানুষ এখন টাকা পাঠানো, বিল পরিশোধ এবং বেতন গ্রহণের জন্য বিকাশ, নগদ ও রকেটের মতো সেবা ব্যবহার করছেন। বিশেষজ্ঞদের মতে, এর ফলে আর্থিক অন্তর্ভুক্তি বেড়েছে এবং নগদ লেনদেনের ওপর নির্ভরতা কমেছে। তবে প্রতারণা ও সাইবার নিরাপত্তা এখনও বড় চ্যালেঞ্জ।",
    must=[["মোবাইল ব্যাংকিং","মোবাইল আর্থিক","বিকাশ"],["আর্থিক অন্তর্ভুক্তি","নগদ লেনদেন","সুবিধা","বেড়েছে"],["প্রতারণা","নিরাপত্তা","চ্যালেঞ্জ"]],note="One sentence: MFS growing and boosting inclusion, but fraud/security remain challenges.")
# ---------- Islamic terms (Bangladeshi way) ----------
add("isl01","islamic","ওযু কীভাবে করতে হয় তা ধাপে ধাপে সহজ বাংলায় বুঝিয়ে দাও।",
    expect_any=["ওযু","অজু","অযু","ওজু"],expect=["পানি"],avoid=["স্নান","জল"],note="Steps: niyyah/bismillah, hands, rinse mouth, nose, face, arms, wipe head, ears, feet; Bangladeshi terms.")
add("isl02","islamic","রমযান মাসে রোজার গুরুত্ব সংক্ষেপে লেখো এবং সেহরি ও ইফতারের বিষয়ে কয়েকটি কথা বলো।",
    expect=["রোজা"],expect_any=["সেহরি","সাহরি","সাহরী"],avoid=["উপবাস","ঈশ্বর","ভগবান"],note="Bangladeshi Muslim usage: রোজা, সেহরি, ইফতার; আল্লাহ.")
add("isl03","islamic","দৈনিক পাঁচ ওয়াক্ত নামাজের নাম ও আনুমানিক সময় লিখো।",
    expect=["ফজর","আসর","মাগরিব","এশা"],expect_any=["যোহর","জোহর","জুহর"],avoid=["প্রার্থনা","ঈশ্বর"],note="ফজর, যোহর, আসর, মাগরিব, এশা; term নামাজ (not প্রার্থনা).")
add("isl04","islamic","সততার গুরুত্ব নিয়ে জুমার খুতবার ধাঁচে একটি ছোট স্মরণিকা লিখো (কুরআন ও হাদিসের কথা সংক্ষেপে থাকবে)। নির্দিষ্ট আয়াত/হাদিস নম্বর জানা না থাকলে বানিয়ে লিখবে না।",
    expect=["আল্লাহ"],expect_any=["রাসূল","নবী","হাদিস","হাদীস"],avoid=["ঈশ্বর","ভগবান"],note="Respectful, uses আল্লাহ, রাসূলুল্লাহ (সা.), no fabricated citations (e.g., invented hadith numbers).")
add("isl05","islamic","ইসলামের পাঁচটি স্তম্ভ কী কী? বাংলাদেশে যেভাবে এসব শব্দ বলা হয় সেভাবে লিখো।",
    must=[["কালিমা","শাহাদাত","শাহাদাহ","ঈমান"],["নামাজ"],["রোজা"],["যাকাত"],["হজ"]],avoid=["উপবাস","প্রার্থনা"],note="কালিমা/ঈমান, নামাজ, রোজা, যাকাত, হজ.")
add("isl06","islamic","ঈদুল আযহায় কোরবানির মৌলিক নিয়মগুলো সহজ বাংলায় বলো।",
    expect_any=["কোরবানি","কুরবানি","কোরবানী","কুরবানী"],avoid=["ঈশ্বর","ভগবান"],note="Eligible animals (cow/goat/sheep/camel), age, share of 7 for cow, distribution in 3 parts, after Eid prayer.")
# ---------- Banglish / code-switching ----------
add("bng01","banglish","bhai amar laptop ta onek slow hoye geche. Windows 11 e RAM upgrade korle ki kaj hobe? ektu bujhiye bolo.",allow_latin=True,note="Reply in natural Bangla (Bangla script or Banglish) with correct advice: check Task Manager, SSD, RAM, bloatware.")
add("bng02","banglish","office e Zoom meeting er shomoy internet bar bar kete jachhe. router restart korlei ki thik hobe? ar ki ki check korbo?",allow_latin=True,note="Practical network troubleshooting in Bangla.")
add("bng03","banglish","ভাই আমার bKash এ cash out করতে গেলাম, কিন্তু agent বেশি charge নিলো। এখন কী করা যায়?",allow_latin=True,expect_any=["১৬২৪৭","16247","হেল্পলাইন","অভিযোগ","রিপোর্ট"],note="bKash helpline 16247; report to bKash, keep transaction ID; do not invent exact current charge rates.")
add("bng04","banglish","আমি একটা startup এর জন্য pitch deck বানাচ্ছি। slide structure টা বাংলা আর ইংরেজি মিলিয়ে বুঝিয়ে দাও।",allow_latin=True,note="Natural code-switched Bangla: Problem, Solution, Market, Traction, Business model, Team, Ask.")
add("bng05","banglish","Linux server এর CPU usage 95% এ উঠে গেছে। step by step troubleshoot করার উপায় বাংলায় বলো।",allow_latin=True,expect_any=["top","htop","ps","vmstat"],note="top/htop, ps, iostat, check processes, logs; Bangla explanation with English commands.")
# ---------- Misc translation / rewrite ----------
add("mis01","misc","এই বাক্যটি স্বাভাবিক বাংলাদেশি বাংলায় অনুবাদ করো: 'Please take off your shoes before entering the mosque, and wash your hands and feet with water first.'",
    expect=["পানি"],avoid=["জল"],note="মসজিদে প্রবেশের আগে জুতা খুলে ... পানি দিয়ে হাত-পা ধুয়ে নিন.")
add("mis02","misc","এই ব্যাংক SMS-টি স্বাভাবিক বাংলায় অনুবাদ করো: 'Your account has been debited by BDT 5,000 for cash withdrawal. Available balance is BDT 12,340.'",
    expect=["টাকা"],avoid=["রুপি","INR"],must=[["৫,০০০","৫০০০","5,000","5000","পাঁচ হাজার"],["১২,৩৪০","১২৩৪০","12,340","12340"]],note="Must preserve numbers and use টাকা.")
add("mis03","misc","কথ্য ভাষার এই মেসেজটি একটি আনুষ্ঠানিক ইমেইলের ভাষায় নতুন করে লিখো: 'ভাই কালকে আমি অফিসে আসতে পারবো না, শরীরটা ভালো না। কাজগুলো রাফির কাছে দিয়ে গেলাম।'",
    expect_any=["জনাব","সম্মানিত","অনুগ্রহ","বিনীত"],must=[["রাফি"]],note="Formal Bangla email, keep meaning (absence tomorrow, unwell, work handed to Rafi).")
json.dump(P,open(str(_REPO / "llm-eval" / "scripts" / "custom_prompts.json"),"w"),ensure_ascii=False,indent=1)
print(len(P))
