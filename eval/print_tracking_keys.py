"""Assign source groups before rendering. Only pinned inventories of opaque hashes are read."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import sys

WORDS = Path(__file__).resolve().parents[1] / "finetune/printed_words"
sys.path.insert(0, str(WORDS))
import boundary_render as boundary
import confidence_words as cw
import render
import spacing_render as spacing
import syllables as sy
import vocabulary as vocab

VERSION = "print-tracking-1"
COUNT = dict(dev=256, fit=256, blind=512)
BANDS = dict(train=range(96), fit=range(96, 128), dev=range(128, 160), blind=range(160, 192))
SIZES = (24, 28, 32, 36)
STYLES = ("strong", "faint", "noise", "rule")
SCRIPTS = ("bengali", "ascii", "alternating", "block")
check, key = sy.require, cw.digest

# Reusable form headings. Split by punctuation-free, case-folded family.
HEADINGS = dict(
    bn="""বিবরণ তালিকা পরিচিতি সূচি এলাকা ক্রম তালিকাভুক্ত পরিষেবা শাখা কেন্দ্র
    সড়ক গলি চত্বর অবস্থান গন্তব্য ঠিকানা উৎস পথ বিভাগ সিরিজ নাম অঞ্চল
    প্রতিষ্ঠান গুদাম স্থান প্রেরণ সংগ্রহ প্রাপ্তি নম্বর নিবন্ধন তালুক ক্রমিক খাতা
    পণ্য স্মারক সরবরাহ বিতরণ দপ্তর খণ্ড দোকান যাত্রা সংরক্ষণ অংশ হিসাব স্থানীয়
    সংযোগ অফিস সংস্থা বিক্রয় ডাকঘর প্রবেশপথ পরিসর চিহ্ন কেন্দ্রবিন্দু নিয়ন্ত্রণ
    মজুত শিরোনাম চালান প্রেরক গ্রাহক তত্ত্বাবধান গৃহ রসিদ পর্ব সেবা
    আয়োজক ঠিকাদার অধিক্ষেত্র তালিকাক্রম মহল্লা নির্ধারিত বহি প্রাপক""",
    en="""Station Group Branch Counter Dispatch Source Office Town Sector Department
    Register Desk Serial Shift Depot Route Delivery Market Ledger Reference Origin
    Division Location Outlet Stop Return Avenue Road Store House Account Entry Block
    Center Street Address Detail Collection Zone Property Queue Member Summary Unit
    Order Service District Site Request Ticket Transit Account Supply Work Local
    Facility Vendor Issue Point Circuit Customer Module Track Trade Invoice Number
    Listing Company Agent Label Goods Booking Record Index Notice Report""",
)

# Historical inventories. Never rebuild previous labels, plans or pixels.
PINS = {
    "prior42-values.sha256": "228b7afe3c90f9a0ed53da419ca8422277949a8113c23dc499fa35bd87a53b2d",
    "numeral42/values.sha256": "ff691d956e9c83655c2ca4d3f22509b46146734f12487623a366e2578190a758",
    "retention48/values.sha256": "3657999ca801c07354ae03e99773249985bfca620dc98e033211ecd2749f88d8",
    "retention48/words.sha256": "815bd92d5dc599a260ce3f579e66bb2b955538f5651749276c655d648294ed47",
    "printed-scratch01/exclusions25/words.sha256": sy.DENY_WORDS,
    "printed-scratch01/exclusions25/images.sha256": sy.DENY_IMAGES,
    "printed-evidence01/labels.sha256": cw.BLIND_LABELS,
    "printed-evidence01/images.sha256": cw.BLIND_IMAGES,
    "spacing39/fit/families.sha256": "b6e7ec350a18fbd77f54533eecf696b0ac233ae95d576745bd2da0c750f4d36f",
    "spacing39/fit/labels.sha256": "39248bab2933cff2ffad60d3b9b3d69f3dc22cf45409e496eba25d2b6bd1f268",
    "spacing39/fit/images.sha256": "0eabddaf64492ce1f27935c8e7fe53d8d08151d9a88c195a6f7fecf60e5d33b8",
    "spacing39/test/families.sha256": "bf39fd19e1da7a3842f18518e5ef3ca30f710ddef9318a3b7faf356a9e185707",
    "spacing39/test/labels.sha256": "27bebcde4b6e6d1d2a23c8933185b94e5e84b05f2f0fbfdebb2175f174d2ad51",
    "spacing39/test/images.sha256": "7945d04e06dca65c55785c07a67c3c24815e476fcf871d589de99be043fe3ab8",
}
for part, pins in spacing.BOUNDARY.items():
    PINS.update({f"boundary34/{part}/{kind}.sha256": pin for kind, pin in pins.items()})
for kind, pin in spacing.SUPPLEMENT.items():
    PINS[f"printed-scratch01/syllables27/train/{kind}.sha256"] = pin
for kind, pins in (("labels", boundary.LABELS), ("images", boundary.IMAGES)):
    for part, pin in pins.items():
        folder = "receipt30" if part == "receipt" else "printed-scratch01/" + part.replace("confidence/", "confidence29/")
        PINS[f"{folder}/{kind}.sha256"] = pin


def guards(lab):
    pools = defaultdict(set)
    for name, pin in PINS.items():
        values, _ = sy.exclusions([lab / name], pin)
        pools[Path(name).stem.split("-")[-1]].update(values)
    return pools


def values(a, b):
    """Literal and zero-stripped ASCII keys for both components and their union."""
    raw = [s.translate(cw.TO_ASCII) for s in (a, b, a+b)]
    check(all(s.isascii() and s.isdigit() for s in raw), "Expected decimal code")
    return {key(t) for s in raw for t in (s, s.lstrip("0") or "0")}


def allowed(word, pool, band):
    family = spacing.family(word)
    return (int(family[:2], 16) in band and family not in pool["families"]
            and all(key(x) not in pool["words"] and key(x) not in pool["labels"] for x in cw.variants(word)))


def vocabulary(lang, pool, split, rng):
    heads = sorted({vocab.nfc(w) + ":" for w in HEADINGS[lang].split()})
    heads = [w for w in heads if allowed(w, pool, BANDS[split])]
    check(len(heads) >= 2, "Not enough eligible headings")
    names = sorted({vocab.nfc(a+b) for a in cw.FIRST[lang].split() for b in cw.LAST[lang].split()})
    names = [w for w in names if len(w) <= 12 and allowed(w, pool, BANDS[split])
             and w.casefold() not in {h[:-1].casefold() for h in heads}]
    rng.shuffle(names)
    check(len(names) >= COUNT[split] * 4 + COUNT[split] // 8, "Not enough unique names")
    return heads, names


def spell(raw, script):
    def bengali(i):
        return (True, False, i % 2 == 0, 1 <= i <= len(raw)-2)[SCRIPTS.index(script)]
    return "".join(c.translate(cw.TO_BN) if bengali(i) else c for i, c in enumerate(raw))


def codes(rng, split, pool, used, lengths, leading, mirrored, repeated, script):
    band = BANDS[split]
    def eligible(s):
        bare = s.lstrip("0") or "0"
        ks = {key(s), key(bare)}
        return (all(int(k[:2], 16) in band for k in ks) and not ks & used
                and key("#"+bare) not in pool["families"]
                and all(key(x) not in pool["words"] for x in cw.variants(spell(s, script))))
    def part(n, zero, repeat):
        for _ in range(10000):
            s = ("0" if zero else "") + str(rng.randrange(10**(n-zero-1), 10**(n-zero)))
            if repeat:
                s = s[:-1]+s[-2]
            if eligible(s):
                return s
        raise ValueError("Insufficient eligible components")
    for _ in range(20000):
        a = part(lengths[0], leading, False)
        b = a if mirrored else part(lengths[1], False, repeated)
        if (not mirrored and int(a) == int(b)) or not eligible(a+b):
            continue
        pair = [spell(s, script) for s in (a, b)]
        if any(key(w) in pool["words"] for w in cw.variants("".join(pair))):
            continue
        used.update(values(*pair))
        return pair
    raise ValueError("Insufficient eligible combinations")


def plan(split, pool):
    """No image generation, old labels or evaluation feedback."""
    rng = Random(VERSION + "/" + split)
    decks = {lang: vocabulary(lang, pool, split, rng) for lang in ("bn", "en")}
    def name(lang):
        word = decks[lang][1].pop()
        return (word.upper() if rng.randrange(8) == 0 else word.title()) if lang == "en" else word
    def head(lang):
        return rng.choice(decks[lang][0])
    used = pool["values"].copy()
    n = COUNT[split]
    grid = list(product(range(4), repeat=4)) * (n//256)
    rng.shuffle(grid)
    # A single uniform blank per group must still have distinct dimensions.
    dims = [(w, h) for w in range(1664, 1952) for h in range(96, 120)
            if int(key(f"{w}x{h}")[:2], 16) in BANDS[split]]
    rng.shuffle(dims)
    check(len(dims) >= n+n//8, "Insufficient canvases")
    result = []
    for i in range(n+n//8):
        amb = i >= n
        f, s, d, p = grid[i] if not amb else [rng.randrange(4) for _ in range(4)]
        t = f ^ s ^ d ^ p
        lengths = [(5, 6), (6, 5), (6, 6), (6, 6)][t]
        lead = t == 1 or t >= 2 and bool((f ^ (s >> 1) ^ d) & 1)
        mirror = t == 3 and not lead
        pair = codes(rng, split, pool, used, lengths, lead, mirror, bool((s ^ (d >> 1)) & 1), SCRIPTS[d])
        left, right = ("bn", "en") if (s ^ d ^ (p >> 1)) & 1 else ("en", "bn")
        anchors = {} if amb else dict(
            bn=[head("bn"), name("bn"), name("bn")],
            en=[head("en"), name("en"), name("en")],
            mixed=[head(left), name(left), head(right), name(right)])
        result.append(dict(group=key(f"{VERSION}/{split}/{i}"), ambiguous=amb, pair=pair,
                           face=cw.FACES[f], size=SIZES[s], script=SCRIPTS[d], paper=STYLES[p],
                           dimensions=dims.pop(), flank=[name(left), head(left), name(right)],
                           anchors=anchors, ruled=bool((f ^ d ^ (s >> 1)) & 1)))
    return result


def validate(rows, split, pool):
    seen, labels, families = set(), set(), set()
    totals = Counter()
    for r in rows:
        a, b = r["pair"]
        ks = values(a, b)
        check(all(int(k[:2], 16) in BANDS[split] for k in ks)
              and not (ks & (seen | pool["values"])), "Numeric overlap")
        seen.update(ks)
        parts = [a, b, a+b]
        lo, tag, hi = r["flank"]
        lines = [*r["anchors"].values(), [lo, tag, a+b, hi], [lo, tag, a, b, hi]]
        for line in lines:
            text = " ".join(line)
            check(vocab.nfc(text) == text and set(text) <= set(vocab.ALPHABET)
                  and key(text) not in labels and key(text) not in pool["labels"], "Repeated or invalid label")
            labels.add(key(text))
            for word in line:
                check(spacing.family(word) not in pool["families"]
                      and all(key(x) not in pool["words"] for x in cw.variants(word))
                      and (word in parts or allowed(word, pool, BANDS[split])), "Blocked word")
                families.add(spacing.family(word))
        if not r["ambiguous"]:
            totals.update(sources=1, leading=int(a[0]) == 0, mirrored=a == b,
                          repeated=any(int(i) == int(j) for i, j in zip(a+b, (a+b)[1:])), ruled=r["ruled"])
    n = COUNT[split]
    check(len(rows) == len({r["group"] for r in rows}) == n+n//8 and
          [totals[k] for k in ("sources", "leading", "mirrored", "ruled")] == [n, n//2, n//8, n//2],
          "Source grid changed")
    return dict(totals), dict(values=seen, labels=labels, families=families)


def encoded(rows):
    return "".join(render.encode(row)+"\n" for row in rows).encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("split", choices=COUNT)
    args = cli.parse_args()
    pool = guards(args.lab)
    rows = plan(args.split, pool)
    totals, lists = validate(rows, args.split, pool)
    print(render.encode(dict(plan_sha256=sha256(encoded(rows)).hexdigest(), counts=totals,
                             exclusions_sha256=key(render.encode(PINS)), keys={k: len(s) for k,s in lists.items()})))
