"""New word lists and form fragments for printed-words-1. No corpus inputs."""
from calendar import monthrange
from hashlib import sha256
from string import ascii_letters, digits
from unicodedata import normalize


def nfc(text):
    return normalize("NFC", text)


BN_DIGITS = "০১২৩৪৫৬৭৮৯"
BN_LETTERS = nfc("অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ৎংঃঁািীুূৃেৈোৌ্")
PUNCT = ".,:!?()-/%#'৳।"
ALPHABET = "".join(sorted(set(BN_LETTERS + ascii_letters + digits + BN_DIGITS + PUNCT + " ")))

# Nouns, modifiers, given names, family names, headings and standalone words.
BN = {
    "N": """
    অঙ্কন উপকরণ আসবাব আলমারি আংটি ইঞ্জিন ইট উনুন উল
    ঋতুপঞ্জি একতারা এপ্রোন ঐতিহ্য ওজনযন্ত্র ওড়না ঔষধি কম্বল কাচ কাঁচি কারুকাজ
    কিরিচ কুঠার কৌটা কুলা কেতলি কাগজ কার্ড কাঠি কলসি কপিকল কঞ্চি কুড়াল
    কৃষিযন্ত্র খড় খাম খড়িমাটি খোদাই খুন্তি খাঁচা খুঁটি খেজুর খেলনা খড়ি খঞ্জনি
    গাড়ি গামছা গুড় গালিচা গম্বুজ গয়না গৃহ গ্লাস গিটার গম গুঁড়া গর্ত
    ঘুড়ি ঘণ্টা ঘড়ি সামগ্রী ঘোল ঘাস ঘোড়া ঘর্ষক চাদর চশমা চাবুক চাকা
    চিরুনি চিংড়ি চামড়া চিনি চিঠি চিমটা চারাগাছ চালুনি চেয়ার চৌকি চুড়ি চিত্র
    ছাতা ছিটকিনি ছাপাখানা ছুরি ছাঁচ ছড়ি ছোলা ছাপ জ্যাকেট জমি জলরং জ্বালানি
    জানালা জুতা জাল জাহাজ জ্যাম ঝুড়ি ঝাড়ু ঝালর ঝিনুক ঝাড়বাতি টালি
    টিন টেবিল টব টিকিট টর্চ টুপি টানেল টিফিনবাটি ঠোঙা ডাল ডালা ড্রাম ডিম ডিঙি
    ডাব ডায়েরি ঢাক ঢাল ঢেউটিন ঢাকনা ঢোল তন্তু তরকারি তক্তা তাঁবু তামা তুলা
    তেজপাতা তৈলচিত্র ত্রিপল থালা থলে দড়ি দস্তানা দলিল দই দুধ দোলনা দরজা
    দোয়াত দেশলাই দৃশ্যপট ধাতু ধূপ ধুতি ধনিয়া নকশা নথি নালিশ নল নাড়ু নীড়
    নীলকাগজ নৌকা নৌযান পাখা পাট পাটাতন পাথর পেরেক পেন্সিল পালক পাজামা
    পিঠা পিতল পুতুল পুঁথি পুঁতি প্যাকেট পাঞ্জাবি পোশাক পেয়ারা পেয়ালা পাত্র
    প্রতিবেদন প্রলেপ প্রকল্প প্রদীপ ফলক ফিতা ফাইল ফ্রেম ফটক ফানুস ফসল ফেনা
    ফ্লাস্ক ফাঁদ বাঁশ বেত বালিশ বেঞ্চ বিদ্যুৎকোষ বিনুনি বীজ বস্ত্র বহি বাতি
    বস্তা বালতি পুস্তিকা ব্রোশার ভেলা ভাস্কর্য ভুট্টা ভেষজ ভাঁড় যান
    মানচিত্র মাটি মুদ্রা মিষ্টি মশলা মুখোশ মহড়া মোমবাতি মাইক মেশিন মাদুর
    মুড়ি মোজা মধু মৌচাক যন্ত্র যন্ত্রাংশ যানবাহন যন্ত্রপাতি রশি রংতুলি রুটি
    রুমাল রূপা রেলগাড়ি রেশম রোলার লাঠি লেবু লবণ লোহা লণ্ঠন শাঁখ শাড়ি শস্য
    শাল শিকল শিঙা শিলালিপি শিল্পকর্ম ষাঁড় সেতু সেলাইযন্ত্র
    সরঞ্জাম সিন্দুক সুতলি সুই সুতা সিঁড়ি সাঁকো সুরকি স্ক্রু স্কেচ স্প্রে
    স্থাপনা স্তম্ভ স্মারক স্বর্ণমুদ্রা হরফ হাতুড়ি হাল হাড়ি হাঁড়ি হীরক
    """,
    "A": """
    উজ্জ্বল গাঢ় মিহি সূক্ষ্ম পুরু হালকা প্রশস্ত বিশাল ক্ষুদ্র খাঁটি চকচকে
    মসৃণ দীর্ঘ সংক্ষিপ্ত তামাটে হলুদ নীল সবুজ বাদামি ধূসর বেগুনি সোনালি
    রুপালি বর্ণিল মজবুত গোলাকার চ্যাপ্টা আয়তাকার ত্রিভুজাকার উন্নত সাধারণ
    বিশেষ পুরোনো আধুনিক প্রাচীন স্থানীয় দেশি আমদানিকৃত নির্মিত পরিমার্জিত
    বিকল্প নমনীয় মিশ্র রঙিন বার্ষিক সাপ্তাহিক প্রাথমিক চূড়ান্ত সংরক্ষিত
    সংযুক্ত আঞ্চলিক অতিরিক্ত খোলা শৌখিন সুদৃশ্য পরিপাটি অভিন্ন যৌথ অসম্পূর্ণ
    মুদ্রিত পরিষ্কার দূরবর্তী প্রস্তাবিত স্থায়ী অস্থায়ী ব্যবহারযোগ্য
    """,
    "P": """
    অমিত অনন্যা অদিতি অনুপ আরশি আরিফ আলভী আসিফ আফিয়া আদিবা ইমতিয়াজ ইরা
    ইশরাত ইশিতা ঈশান ঈপ্সা ঈশানী ঈশ্বরী উদয় উর্মিলা ঊর্মি ঊষা
    ঋতিকা ঋজু ঋদ্ধি ঋতুপর্ণা ঋষভ ঐশী ঐন্দ্রিলা ঐশ্বর্য ওমর ওয়ালি
    কবীর কাব্য কেয়া কৌশিক কৃষ্ণা খালেদ খুশি গৌরী চন্দন চৈতি চন্দ্রিমা
    জয়ী জাহিদ জুঁই জ্যোতি ঝুমা ঝিলিক তন্ময় তিথি তৌফিক তৃষা তপন তানিয়া
    দীপ্তি দিশা দেবাংশু ধ্রুব নন্দিনী নওশীন নাবিল নীলিমা নূর নুসরাত পল্লব
    পূজা প্রণব প্রজ্ঞা প্রশান্ত ফারহান ফাইজা ফয়সাল বৃষ্টি বিপাশা ভাস্কর
    মিতুল মাহিন মৃণাল মৈত্রী যুথী রিমঝিম রওশন রুবেল রূপক রুদ্র লাবণ্য
    লিপি শর্মিলা শ্রেয়া শৈলী সুজয় স্বর্ণা স্নিগ্ধা সৌম্য হুমায়ুন হিয়া
    """,
    "L": """
    আচার্য আহমদ আকন্দ আলী ইসলাম করিম কুণ্ডু খান ঘোষ চক্রবর্তী চৌধুরী
    জাহান তালুকদার দাস দত্ত দেব নাথ পাল পালিত প্রধান বসু বর্মণ বিশ্বাস
    মজুমদার মল্লিক মণ্ডল মিয়া মিত্র রহমান রায় সরকার সরদার সাহা সিংহ হক
    """,
    "H": """
    খতিয়ান মজুত উৎস পরিচয় বিষয় খসড়া বরাদ্দ উপশ্রেণি সমন্বয় দল
    প্রার্থী প্রাপক তদারকি আবেদনকারী প্রতিনিধি অধিনায়ক সমন্বয়কারী
    পরিবেশক গ্রাহক সরবরাহকারী পরিচালক সহকারী কর্মী লেখক শিক্ষার্থী
    শিল্পী সদস্য তত্ত্বাবধায়ক ব্যবসায়ী যাত্রী কর্মসূচি শিরোনাম
    """,
    "W": """
    অক্ষর অন্বেষণ অর্ঘ্য অন্তর্ভুক্ত অঙ্কুর অজ্ঞাত অগ্নি অধ্যায় অদ্ভুত
    অভ্যর্থনা অব্যাহতি অভিযোগ অধ্যক্ষ অষ্টম অসুস্থ অস্থি অন্তঃস্থ অভ্যন্তর
    আত্মীয় আয়োজক আয়তন আকাঙ্ক্ষা আন্তর্জাতিক আত্মবিশ্বাস আনন্দ ইচ্ছা
    ইঙ্গিত ইতিহাস ইন্দ্রধনু ইন্ধন ঈর্ষা ঈদ ঈগল ঈষৎ ঈশ্বর ঈশ্বরীয় ঈদগাহ
    উচ্চতা উন্নয়ন উৎপত্তি উদ্ভিদ উৎসব উৎসাহ উৎপাদন উৎকণ্ঠা উত্তরাধিকার
    উত্থান উজ্জ্বলতা উন্মুক্ত ঊর্ধ্বগতি ঊর্ধ্বতন ঊর্ধ্বমুখী ঊষাকাল
    ঊনচল্লিশ ঊনপঞ্চাশ ঊনষাট ঊনসত্তর ঋণ ঋণী ঋণপত্র ঋতু ঋতুচক্র ঋষি
    ঐক্য ঐচ্ছিক ঐশ্বরিক ঐতিহাসিক ঐকমত্য ঐতিহ্যবাহী ঐকতান ঐকান্তিক
    একতা একক একমাত্র একাগ্রতা একাংশ একত্র একচেটিয়া একুশ একাডেমি এলাকা
    এলাচ এগিয়ে এঁকেছে এজেন্ট এঁটেল এবার এরূপ এদিকে এসে একাধিক
    ওজন অস্ত্রোপচার ওল ওয়াদা ওষুধ ওস্তাদ ওয়েবসাইট ওড়াউড়ি ওয়ার্ড ওলন্দাজ
    ঢেউ ঢালাই ঢালু ঢাকনা ঢেঁকি ঢেঁড়স ঢোলক আষাঢ় গাঢ়তা দৃঢ় দৃঢ়তা
    ঐশ্বর্যশালী ঐতিহ্যমণ্ডিত ঐন্দ্রজালিক ঐক্যবদ্ধ ঐক্যবোধ ঐতিহাসিকতা
    ছাদ ছাঁটাই ছায়া ছাড়া ছাত্র ছাত্রী ছবি পরিচ্ছন্ন আচ্ছাদন বাছাই কচ্ছপ
    ঔষধ ঔষধালয় ঔদার্য ঔজ্জ্বল্য ঔপন্যাসিক ঔৎসুক্য ঔপনিবেশিক ঔচিত্য
    ঔদাসীন্য ঔষধবিজ্ঞান কক্ষপথ কর্মস্থল কার্যক্রম কার্যকর কল্পনা কল্যাণ
    কষ্ট কৃষ্ণচূড়া কৃষি কৌতূহল কৃতজ্ঞতা কেন্দ্র কর্তৃপক্ষ কর্মব্যস্ত
    ক্ষণ ক্ষমতা ক্ষতি ক্ষুদ্রঋণ ক্ষেত্র খ্রিস্টাব্দ খণ্ডাংশ খ্যাতি গল্প
    গ্রন্থাগার গ্রাম গ্রহ গ্রহণ গণিত গুণফল গ্রীষ্ম গোল্ডেন গৌরব গন্তব্য
    গম্ভীর ঘূর্ণি চক্র চিহ্ন চুক্তি চঞ্চল চিকিৎসা চৈত্র ছন্দ ছুটি ছত্র
    জনসংখ্যা জ্ঞান জ্যোৎস্না অঞ্চল অঞ্চলভিত্তিক অঞ্জলি অঞ্জন ব্যঞ্জন
    ঝড় ঝুঁকি ট্যাক্স ট্রেন ঠান্ডা ডেস্ক ডাক্তারের ঠিকানা দুর্গ দুর্গম
    ত্রয়ী ত্রুটি তথ্য ত্যাগ তৃণ তীক্ষ্ণ দুঃখ দুঃসাহস দুঃস্বপ্ন দায়িত্ব
    দৃষ্টান্ত দৃষ্টিভঙ্গি দুর্যোগ দ্বিতীয় দ্বীপ দ্বন্দ্ব দূষণ দূরত্ব
    ধ্বনি ধৈর্য ধন্যবাদ নৈপুণ্য নির্ণয় নির্ভর নির্দেশ নিয়ন্ত্রণ নির্মাণ
    নিঃশব্দ নিঃসঙ্গ নিঃশ্বাস নিঃস্ব নম্রতা নিষ্ঠা নক্ষত্র পক্ষ পঞ্চম
    পরীক্ষা পর্যাপ্ত প্রতিযোগিতা প্রকৃতি প্রত্যয় প্রয়োজন প্রার্থনা
    প্রকাশ প্রমাণ প্রশিক্ষণ পৃষ্ঠা প্রশ্ন পুনঃপ্রকাশ পুনঃস্থাপন পুনর্গঠন
    ফলাফল ফাল্গুন ফেরত ফাঁকা বর্ষা বর্ণ বিপ্লব বিজ্ঞান বিজ্ঞপ্তি বিস্ময়
    বুদ্ধি বক্তৃতা ব্যবস্থা ব্যতিক্রম বহিঃস্থ ব্যয় ব্যক্তিগত ব্যক্তিত্ব
    বন্ধুত্ব বৈশাখ ব্যবসা ব্রত ভ্রমণ ভিন্ন ভূমিকা মঙ্গল মঞ্চ মূল্যায়ন
    মানুষ মাসিক মৈত্রী মন্তব্য মহৎ মধ্যাহ্ন মৃত্যু মেঘলা যোগ্যতা যুদ্ধ
    যুক্ত যুক্তি যাত্রা রাষ্ট্র রৌদ্র লক্ষ্য লক্ষ্মী লিপিবদ্ধ লেনদেন
    শব্দ সংগ্রহ সংঘ সংজ্ঞা সঞ্চয় সন্ধ্যা সম্পর্ক সম্পাদক সংবাদ সংস্কৃতি
    সঠিক সত্য সম্পত্তি সিদ্ধান্ত সদস্যপদ সৃষ্টিশীল সৌন্দর্য স্বাধীন
    স্বাস্থ্য স্বচ্ছতা স্বপ্ন স্থিতি স্মৃতি স্পষ্ট শ্রদ্ধা শ্রমিক শিক্ষা
    শৃঙ্খলা শক্তি শূন্য সংখ্যা সৎ সত্তা হ্রাস হৃদয় হস্তান্তর হাঁস
    """,
}

EN = {
    "N": """
    acorn adapter axle apron arch arrow atlas bag basket battery bead bell bench berry
    bicycle blanket block board book bottle bowl box bracelet brick brush bucket bulb
    cable camera candle card carpet cart carton case chair chalk chart cheese chest
    clamp cloth clock coat coil coin compass cone cushion cup curtain desk diary disk
    door drawer drill drum egg engine envelope eraser fan file filter flag flute folder
    frame fruit funnel garment gate glass glove grain hammer hat hinge hook hose ink
    jacket jar jewel kettle key kite knob label ladder lamp lantern lens lever lock
    machine magazine map mask mat medal mirror module motor mug needle notebook nut
    oven paddle paint paper parcel pearl pen pencil photo pipe plank plant
    plate plug pocket post pot poster pump quilt radio rail receipt reel ribbon rice
    ring rod rope ruler sack sail sample scarf screw seal seat seed sensor shelf shirt
    shoe shovel sign sketch soap socket spoon spring stamp stand station stone strap
    table tape tent thread ticket tile timber tool torch towel tray tree tube valve
    vase vessel wagon wallet watch wheel window wire wrapper wrench yarn zipper
    """,
    "A": """
    bright quiet dark light soft hard narrow wide deep thin heavy clear smooth
    silver golden bronze red yellow green blue grey violet brown orange black purple
    tall short small large tiny giant hollow solid round square flat curved flexible
    compact plain simple standard spare new old modern local imported mobile printed
    handmade sealed open clean painted fixed central temporary special extra regional
    eastern western private weekly annual final revised public early approved
    """,
    "P": """
    Asha Ava Anika Adrian Bruno Basil Clara Cora Devon Diego Ella Evan Farah Felix
    Gia Gabriel Hazel Hugo Iris Ivan Jade Jonah Kiran Kevin Lia Leon Mira Malik
    Nadia Noah Olive Omar Priya Paul Quinn Quentin Rina Rafael Sana Simon Tara Theo
    Uma Umar Vera Victor Wren Wesley Xena Xavier Yara Yusuf Zoya Zoe
    """,
    "L": """
    Ahmed Alam Avery Baker Bell Carter Cook Dale Das Evans Ellis Fox Green Hall
    Islam Jones Khan Lee Mason Moore Noor Ortiz Patel Park Quinn Reed Roy Shah
    Silva Stone Taylor Vale West Williams Young Zhang
    """,
    "H": """
    Name Author Inspector Owner Artist Lead Buyer Rider Maker Sender Agent Team
    Branch Code Batch Item Person Contact Clerk Customer Editor Group Member
    Driver Guide Captain Reviewer Manager Officer Pilot Teacher Keeper Student
    """,
    "W": """
    abstract account addition alphabetical angle answer area arrival article assembly
    autumn balance band basic border boundary budget builder cabinet campus category
    certificate chapter choice circle class client collection colony colour community
    comparison control copy corner cost country course credit cycle daily darkness
    date delivery design detail development discount district document download draft
    duty early earth East edit education effect effort entrance equipment event exact
    example exchange exit expansion expense experiment expert export extension
    factory family fee festival field finance fire flight floor flower forest format
    Friday fund garden general grade grid ground growth guest harbour health height
    history holiday house identity image index inspection interview invoice January
    journey July June justice junction job junior kitchen knowledge language library
    limit list location machine manager market meeting minute month morning museum
    nation nature network note notice number office opening order origin output
    package page payment people period permission phone plan policy position price
    project proof public quality quantity quarter question queue quick quiet quota
    quotation equation request cheque equal equipment square quiz quilt liquid aquarium
    quota quality quiz question quartz acquire quality quiet quarter quarry request
    range rate reading record region report review river road route
    safety school science season section service session shop signature size society
    source space speed staff start status stock street summer supply survey system
    tax team text time total town travel Tuesday unit update use value village visit
    volume water Wednesday weight width winter work workshop xenon xylem xylophone
    yacht yard year yesterday yield yoga youth zebra zero zinc zone zoom puzzle
    Jazz Quartz Quality Quantity Quiet Quick Queue Quest Quote Queen Quay Quill
    Xenia Xenon Xander Ximena Xavier Xylophone Yvonne Yasmin Yuki Yew Yuri
    Zenith Zero Zinnia Zain Zara Zane Zinc Zuri Zip Zola
    """,
}


def held(text):
    """Assign a surface form before adding case or punctuation."""
    return sha256(nfc(text).casefold().encode()).digest()[0] < 46


def pools(dev):
    return {(lang, key): sorted({nfc(w) for w in words.split() if held(w) == dev})
            for lang, lexicon in (("bn", BN), ("en", EN)) for key, words in lexicon.items()}


def number(rng, lang, role, dev):
    for _ in range(512):
        if role == "D":
            year, month = rng.randint(2012, 2042), rng.randint(1, 12)
            day = rng.randint(1, monthrange(year, month)[1])
            text = rng.choice((f"{day:02}/{month:02}/{year}", f"{year}-{month:02}-{day:02}"))
        elif role == "M":
            text = f"{rng.randrange(1, 100000):,}.{rng.randrange(100):02}"
            if lang == "bn" and rng.randrange(2):
                text = "৳" + text
        elif role == "R":
            text = rng.choice(("", "#")) + "0" + str(rng.randrange(100000)).zfill(5)
        elif role == "Q":
            text = str(rng.randrange(1, 101)) + "%"
        else:
            length = rng.randint(1, 6)
            text = str(rng.randrange(10**length)).zfill(length)
        if lang == "bn":
            text = text.translate(str.maketrans(digits, BN_DIGITS))
        if held(text) == dev:
            return text
    raise ValueError("could not allocate numeric token")


TEMPLATES = {
    2: ("AN", "PL", "HV", "HP", "NR", "NM", "NQ", "HW"),
    3: ("RPL", "HAN", "NVM", "PDM", "PLR", "AND", "HPL"),
    4: ("RPLD", "ANVM", "PLDM", "RANV", "HPLD", "RNDM"),
    5: ("RPLDM", "DANVM", "PLNVM", "HPLDR", "RANQM"),
    6: ("RPLNVM", "HPLDMR", "PLANVM", "DANQMR", "RPLAND"),
    7: ("RPLANVM", "DRPLNVM", "PLANDQM", "HPLANDM", "HPLRNVM"),
}


SAME_SHAPE = frozenset("CIOPSVWXYZ")


def same_shape(word):
    """Whether a word contains a letter whose capital and small forms match.

    A-priori set from the typeface grid (Noto Sans/Serif), fixed before any result;
    see results/C116-PROTOCOL.md.
    """
    low = word.lower()
    return any(letter.lower() in low for letter in SAME_SHAPE)


class Labels:
    """Sample each lexical deck without replacement, refilling only when empty."""
    def __init__(self, rng, dev, augment=None):
        self.rng, self.dev = rng, dev
        self.source = pools(dev)
        self.decks = {}
        self.augment = augment

    def word(self, lang, role):
        rng = self.rng
        if role in "DMRQV":
            return number(rng, lang, role, self.dev)
        key = lang, role
        if not self.decks.get(key):
            words = list(self.source[key])
            if self.augment and lang == "en":
                words += [w for w in words if same_shape(w)] * (self.augment["oversample"] - 1)
            self.decks[key] = words
            rng.shuffle(self.decks[key])
        text = self.decks[key].pop()
        if lang == "en" and role in "AWN":
            mix = self.augment["mix"] if self.augment else (7, 2, 1)
            text = rng.choices((text, text.title(), text.upper()), mix)[0]
        if role == "H":
            return text + ":"
        if rng.randrange(8):
            return text
        variant = rng.choice(("paren", "comma", "end", "query", "exclaim", "possessive"))
        if variant == "paren":
            return "(" + text + ")"
        if variant == "possessive" and lang == "en":
            return text + "'s"
        return text + {"comma": ",", "query": "?", "exclaim": "!"}.get(variant, "।" if lang == "bn" else ".")

    def line(self, count):
        rng = self.rng
        if count == 1:
            return [self.word(rng.choice(("bn", "bn", "en")), rng.choice("NNNAAWWWWWWPPLHDMRQVV"))]
        roles = rng.choice(TEMPLATES[count])
        langs = [rng.choice(("bn", "bn", "en"))] * count
        if rng.randrange(2):
            boundary = rng.randrange(1, count)
            other = "bn" if langs[0] == "en" else "en"
            langs[boundary:] = [other] * (count - boundary)
        return [self.word(lang, role) for lang, role in zip(langs, roles, strict=True)]
