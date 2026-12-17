"""Invented field fragments for the two private score-development pools."""
from dataclasses import dataclass
from hashlib import sha256
import json
import random
import string

import syllables as sy
import vocabulary as vocab

VERSION = "printed-confidence-1"
SPLITS = ("fit", "validation")
STRESS = ("tight", "faded", "blur", "skew")
FACES = tuple(sy.FONTS)
PER_LENGTH = 256
SUPPLEMENT = "8529214af7c2d6b7cbdb9cab72e5b3ea7b4cad9a8c4f757eab8f8a624df6cea0"
BLIND_LABELS = "9c782b308f350a78e8a81b069ae8f7ef4513cfb34b6faf12528f00b52b86801f"
BLIND_IMAGES = "2462d61ddbcabc33e232e72e430a496212bc922e1cfc016e9eb74ee7f7a3d8dd"
check, digest = sy.require, sy.checksum
TO_BN = str.maketrans(string.digits, vocab.BN_DIGITS)
TO_ASCII = str.maketrans(vocab.BN_DIGITS, string.digits)

# Invent place names, labels and register fragments. Components recur within
# a pool. A component is always assigned to the same pool, even in both roles.
FIRST = {
    "bn": """
    অরুণ অনল অমল অমৃত অলক অশোক আকাশ আলো আভা আশা আম আমল আঁখি আঁচল ইট ইন্দ্র ইলা ঈশ উষা উদয়
    উত্তর উড়াল উজ্জ্বল উপকূল ঊষা ঋতু এক একতা এলা ঐক্য ওড়া ওল ঔষধ কাক কাগজ কাঠ কালো কাশ কিরণ
    কুঞ্জ কূল কৃষ্ণ কেতকী কোকিল কৌম খরা খাল খেজুর গঙ্গা গড় গাছ গীত গুঞ্জন গোধূলি গোলাপ ঘুড়ি
    ঘাস চাঁদ চন্দ্র চর চা চিত্র চৈত্র চৌকি ছায়া ছন্দ জগত জন জল জবা জয় জ্যোতি জারুল জাম জুন
    ঝড় ঝাউ ঝিল টিলা টিয়া ঠাকুর ডাল ডুমুর ঢেউ ঢাল তপন তরু তাল তীর তুলা তুষার তৃণ তেজ ত্রয়ী
    থলি দিগন্ত দীপ দুধ দূর দেব দেশ দৃষ্টি ধান ধারা ধীর ধূপ নদী নব নয় নীল নীড় নৌকা নোনা নন্দন
    পদ্ম পাতা পাথর পাট পাখি পুকুর পুষ্প পূর্ব প্রশান্ত প্রভাত প্রান্ত ফসল ফুল বক বন বর্ষা
    বসন্ত বাজার বাতাস বাদল বাঁশ বালি বিদ্যা বিদ্যুৎ বীজ বৃষ্টি বৃক্ষ বেল বৈশাখ বোস ভোর ভূমি
    ভ্রমর মণি মধু মন ময়ূর মাটি মাঠ মালা মিলন মুক্তা মেঘ মোটর যশ রঙ রবি রাজ রূপ রেখা রেল লতা
    লাল লক্ষ্মী শঙ্খ শরৎ শাপলা শাল শীত শৈল শ্রাবণ ষড় সন্দেশ সন্ধ্যা সাগর সাল সিংহ সোনা সুবর্ণ
    সূর্য সৌর হাট হাওয়া হাসি হিম হীরা হ্রদ অর্ঘ্য ক্ষুদ্র জ্ঞান স্বর্ণ শান্তি শক্তি স্বপ্ন
    কাঁচা পাঁচ সাঁকো অংশ উৎস উৎকর্ষ ঈগল ঈশান ঊন ঋষি ঋণ একর ঐকিক ঐতিহ্য ওজন ওম
    ঔদার্য ঔষধি দুঃখ নিঃশব্দ নিঃশ্বাস
    """,
    "en": """
    ace acorn alder amber apple aqua arch aspen atlas autumn ash axe bay beech bell birch
    black blue book briar brook brown brush butter canal cedar chalk cherry chest chip clay
    clear cloud clover coal coast coral cotton copper crane creek crown dale dawn deep deer
    delta dove dream drift dune dusk east echo elm ember fair fern field fig fir fire flint
    flood flower fog fox frost fruit garden glass gold gray green grove gull hazel hill hive
    holly honey hope horse ice indigo ivy jade jet june key king kite lake lamp leaf light
    lime lily lion little long lotus maple marsh meadow milk mill mist moon moss mud nest new
    night north oak oat olive open ore owl palm peach pearl pine pink plum pond poppy port
    quartz quick quiet rain reed ridge river road rock rose round ruby sand sea seed shade
    shell shore silver sky snow soft south spring star steel stone storm sun swift tall teal
    thorn tide tree twin vale violet warm water wave west wheat white wild wind wood wool
    yellow zenith zip zebra zero wax mixed axis young eagle finch peak ship flag mint lark
    royal red flat fine bloom bird barn berry bluebell cart dance bright early elder duck dust
    queen rust salt polar
    """,
}
LAST = {
    "bn": """
    আঙিনা আড়ত আলয় উঠান উদ্যান উৎসব উপত্যকা কেন্দ্র কূপ কুঠি কুটির কোণ খাত খাল খানা খোলা গড়
    গলি গঞ্জ গৃহ গেট গোলা গ্রাম ঘাট ঘর চত্বর চূড়া চক চর চালা চিহ্ন ছাপ ছড়া জমি জাল ঝিল টান
    টিলা ডাঙা ঢাল তলা তীর তোরণ দালান দল দ্বার দ্বীপ ধাপ নগর নিকেতন নিবাস নীড় নালা পাড়া পথ
    পাহাড় পল্লি পট্টি পার্ক পাট পুষ্প পুর পুরী পুকুর প্রকল্প প্রান্ত প্রহর ফটক ফেরা ফল বন্দর
    বন বাজার বাগান বাতি বাঁধ বাড়ি বাস বিল বিথি বুক বৃক্ষ বেদি বেলা বোর্ড ভবন ভূমি ভিটা
    ভাণ্ডার মঞ্চ মাঠ মহল মাটি মালা মেলা মোড় যাত্রা ইউনিট রং রথ রেখা রূপ লতা লেন শাখা শালা
    শিল্প শহর শিখা শিরা শীর্ষ স্তম্ভ স্থান সড়ক সভা সরণি সাগর সীমা সেবা সেতু হাট হ্রদ হল হিসাব
    অঞ্চল কক্ষ চক্র পত্র বিভাগ
    """,
    "en": """
    arch bank bar basin bay beach bend bench berry bird block bloom book branch bridge brook
    bush camp cape card care castle center circle city cliff club coast corner court cove
    creek crest cross dale deck dock down drive dust edge end estate fall farm field fin ford
    forest fork gate glen green grove hall harbor haven head height hill house hut island
    junction key lake land lane leaf light line link lot march mark market meadow mill mist
    nest oak park path peak place point pond port post rail ridge rise river road rock run
    sand seat shop side sky sound spring square station stone store street town trail tree
    vale view village walk ward water way well west wind wing wood yard zone map sun arc ray
    rayton note hawk step plan sign
    """,
}


def component_split(part):
    return SPLITS[int(digest(VERSION + "/part/" + vocab.nfc(part).casefold())[:2], 16) % 2]


def deck(role, lang, split):
    return sorted({vocab.nfc(w).casefold() for w in role[lang].split() if component_split(w) == split})


def core(word):
    return word.strip(vocab.PUNCT)


def family(word):
    """Ignore exterior punctuation, case and the script and grouping of numeric fields."""
    bare = core(word).casefold()
    if any(c.isdecimal() for c in bare):
        return "#" + ("".join(c for c in bare.translate(TO_ASCII) if c.isdecimal()).lstrip("0") or "0")
    return bare


def variants(text):
    b = core(text)
    return {text, b, b.lower(), b.title(), b.upper(), b.translate(TO_ASCII), b.translate(TO_BN)}


@dataclass
class Guard:
    words: set
    images: set
    lines: set


def guards(exclusions, supplement, opaque):
    """Read the pinned training supplement and only opaque SHA lists elsewhere."""
    words, _ = sy.exclusions([exclusions / "words.sha256"], sy.DENY_WORDS)
    images, _ = sy.exclusions([exclusions / "images.sha256"], sy.DENY_IMAGES)
    lines, _ = sy.exclusions([opaque / "labels.sha256"], BLIND_LABELS)
    other, _ = sy.exclusions([opaque / "images.sha256"], BLIND_IMAGES)
    check(not supplement.is_symlink() and supplement.is_file(), "Expected regular supplement manifest")
    raw = supplement.read_bytes()
    check(sha256(raw).hexdigest() == SUPPLEMENT, "Changed supplemental training manifest")
    for row in map(json.loads, raw.splitlines()):
        words.update(map(digest, (row["label"], core(row["label"]))))
        images.add(row["image_sha256"])
    return Guard(words, images | other, lines)


def numeric(rng, lang):
    form = rng.randrange(6)
    if form < 2:
        s = rng.choice(("", "", "#")) + "0" + str(rng.randrange(10**6)).zfill(6)
    elif form == 2:
        s = f"{rng.randint(1, 28):02}/{rng.randint(1, 12):02}/{rng.randint(2010, 2049)}"
        s = s.replace("/", rng.choice(("/", "-")))
    elif form == 3:
        s = ("৳" if lang == "bn" and rng.randrange(2) else "") + f"{rng.randint(1, 99999):,}.{rng.randrange(100):02}"
    elif form == 4:
        s = f"{rng.randint(1, 99)}.{rng.randrange(100):02}%"
    else:
        s = str(rng.randint(1000, 999999))
    return s.translate(TO_BN) if lang == "bn" else s


def lexical(rng, lang, first, last):
    a, b = rng.choice(first), rng.choice(last)
    bare = rng.choice((a, b)) if rng.randrange(6) == 0 else a + b
    if lang == "en":
        bare = rng.choice((bare, bare.title(), bare.title(), bare.upper()))
    if rng.randrange(5):
        return bare
    left, right = rng.choice((("(", ")"), ("'", "'"), ("", ","), ("", "!"), ("", "?"),
                              ("", ":"), ("", "।" if lang == "bn" else ".")))
    return left + bare + right


@dataclass(frozen=True)
class Group:
    split: str
    group: str
    tokens: tuple
    face: str
    stress_kind: str


def plans(guard, per_length=PER_LENGTH):
    """Group before rendering. Never recycle a spelling family outside its own pair."""
    allocated = set()
    plans = {}
    for split in SPLITS:
        rng = random.Random(f"{VERSION}/words/{split}")
        decks = {lang: (deck(FIRST, lang, split), deck(LAST, lang, split)) for lang in FIRST}
        examples = []
        for n in range(8):
            for i in range(per_length):
                group = digest(f"{VERSION}/{split}/{n}/{i}")
                mode = i // 16 % 4
                start = "bn" if mode % 2 == 0 else "en"
                other = "en" if start == "bn" else "bn"
                pivot = rng.randrange(1, n) if n > 1 and mode >= 2 else n
                tokens = []
                for j in range(n):
                    lang = start if j < pivot else other
                    number = rng.randrange(10) < 3
                    for _ in range(2048):
                        token = numeric(rng, lang) if number else lexical(rng, lang, *decks[lang])
                        key = family(token)
                        if (key not in allocated and not any(digest(v) in guard.words for v in variants(token))
                                and (n != 1 or digest(token) not in guard.lines)):
                            allocated.add(key)
                            tokens.append(token)
                            break
                    else:
                        raise ValueError("Not enough disjoint word families")
                label = " ".join(tokens)
                check((not label or digest(label) not in guard.lines) and label == vocab.nfc(label)
                      and not set(label) - set(vocab.ALPHABET), "Incompatible line")
                examples.append(Group(split, group, tuple(tokens), FACES[i % 4], STRESS[i // 4 % 4]))
        plans[split] = examples
    return plans
