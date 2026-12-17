"""New paired receipt wording. No model outputs, selection decisions or external data."""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import permutations, product
import os
from pathlib import Path
from random import Random
import re
import sys
from unicodedata import normalize

import line_roles_b_prompt as prompt
import line_roles_b_set as revision
import line_roles_control as syntax
import line_roles_set as base
from line_roles_set import check, digest, pack

PINS = {
    **revision.PINS,
    "line_roles_b_set.py": "993153b0955f468cc637b8953158b9a0f87ec06a7a8164c867429f8d5341ade5",
    "line_roles_metrics.py": "a20545278a521f0cfe1cf48f18c864cc78618db4fe5e398516b095218b3acdcf",
}
PREDECESSORS = (
    revision.ORIGINAL,
    ("5c1022b317c6bcdc7f5baa91116d27c16e46757d054043ce359dad4cb98adb66",
     "4e8f8bb5a608440ecea8a27344106089e55f9b3fd9754c135423c64496c05cf6"),
)

VERSION = "receipt-line-guard-64-1"
FIELDS = ("নম্বর", "মোট", "তারিখ")
CHANGES = ("swap_roles", "swap_values", "withdraw", "conflict", "duplicate")

# Positive labels assert the requested role directly. No amount or date is inferred.
CURRENT = (
    (
        "বর্তমান রসিদটির শনাক্তকরণ নম্বর",
        "এই রসিদটির নিজস্ব ক্রমিক নম্বর",
        "রসিদটি চেনার জন্য নির্ধারিত কোড",
        "এখানে দেওয়া রসিদটির নম্বর",
        "এই মানি রিসিটের নিজস্ব ক্রমিক নম্বর",
        "বিক্রির এই রসিদটির পরিচিতি নম্বর",
        "রসিদটির জন্য বরাদ্দ আইডি",
        "এই রসিদ শনাক্ত করার কোড",
        "এই বিক্রয় রসিদটির নিজস্ব নম্বর",
        "প্রদত্ত রসিদটির ক্রমিক নং",
        "এই রসিদটির নিজস্ব আইডি",
        "রসিদটি যে নম্বরে শনাক্ত করা যায়",
    ),
    (
        "ছাড় ও কর হিসাব করে পুরো কেনাকাটার মোট খরচ",
        "সব খাত ধরে এই কেনাকাটার চূড়ান্ত মূল্য",
        "গোটা কেনাকাটায় সব মিলিয়ে যত খরচ হয়েছে",
        "এই কেনাকাটার সব খাতের চূড়ান্ত যোগফল",
        "সব ছাড় বাদ দিয়ে করসহ পুরো কেনাকাটার দাম",
        "এবারের কেনাকাটার সর্বমোট খরচ",
        "এই কেনাকাটায় কর ও ছাড়ের পর মোট মূল্য",
        "সব খাত মিলিয়ে এই কেনাকাটার চূড়ান্ত মোট দাম",
        "এই ক্রয়ের সব খাত মিলিয়ে মোট খরচ",
        "পুরো কেনাকাটার চূড়ান্ত বিলের পরিমাণ",
        "ছাড় ও কর ধরে এ রসিদে কেনাকাটার মোট দাম",
        "এই রসিদে পুরো কেনাকাটার সর্বশেষ মোট মূল্য",
    ),
    (
        "এই রসিদটি প্রথম জারি করার তারিখ",
        "রসিদটি যে দিন প্রথম ইস্যু করা হয়",
        "এই বিক্রয় রসিদের প্রথম ইস্যুর দিন",
        "বর্তমান রসিদটি প্রথম জারি করা হয় যেদিন",
        "প্রথমবার এই মানি রিসিট ইস্যুর তারিখ",
        "এই রসিদ প্রথম যে তারিখে জারি করা হয়",
        "বিক্রির এই রসিদটি প্রথম ইস্যু করার দিন",
        "রসিদটি প্রথম জারি করা হয় যে তারিখে",
        "এ রসিদের প্রথম ইস্যুর তারিখ",
        "এই রসিদটি প্রথমবার জারি হয় যেদিন",
        "এই রসিদের প্রথম ইস্যু হয় যে তারিখে",
        "প্রদত্ত রসিদটির প্রথম জারির দিন",
    ),
)
OTHER = (
    (
        "আগের কেনাকাটার রসিদটির ক্রমিক নম্বর",
        "বাতিল করা রসিদের শনাক্তকরণ নম্বর",
        "পণ্য পৌঁছে দেওয়ার চালান নং",
        "ক্রেতার সদস্যপদের আইডি",
        "ব্যাংক লেনদেনের নিজস্ব নম্বর",
        "সরবরাহকারীর নিবন্ধন কোড",
        "মূল ক্রয়াদেশের পরিচিতি নম্বর",
        "ফেরত পণ্যের আলাদা রসিদের নম্বর",
        "অন্য ক্রেতার রসিদটির আইডি",
        "মালামাল পাঠানোর বুকিং নম্বর",
        "মূল্য পরিশোধের অনুমোদন কোড",
        "গুদাম থেকে পণ্য ছাড়ার ছাড়পত্র নং",
    ),
    (
        "এই বিলে শুধু করের অঙ্ক",
        "ক্রেতার দেওয়া নগদ টাকার পরিমাণ",
        "অগ্রিম দেওয়ার পর যত টাকা বাকি আছে",
        "এবারের কেনাকাটায় মোট ছাড়ের পরিমাণ",
        "শুধু পণ্য পৌঁছে দেওয়ার খরচ",
        "ক্রেতাকে ফেরত দেওয়া মোট টাকা",
        "আগের কেনাকাটার চূড়ান্ত মোট মূল্য",
        "বাতিল রসিদের সর্বমোট খরচ",
        "অন্য ক্রেতার পুরো কেনাকাটার মূল্য",
        "এই কেনাকাটায় শুধু ভ্যাটের পরিমাণ",
        "পণ্য মোড়ানোর আলাদা খরচ",
        "এই বিলে পরিশোধ করা প্রথম কিস্তি",
    ),
    (
        "এই রসিদের কপি আবার ছাপার তারিখ",
        "এ রসিদের অনুলিপি পুনর্মুদ্রণের দিন",
        "এই রসিদ বাতিলের আবেদন করার তারিখ",
        "আগের রসিদটি প্রথম ইস্যু করার তারিখ",
        "অন্য ক্রেতার রসিদ প্রথম জারির দিন",
        "অন্য দোকানের বাতিল রসিদটির প্রথম ইস্যুর তারিখ",
        "পণ্য পাঠানোর চালান জারির দিন",
        "ব্যাংকে টাকা দেওয়ার তারিখ",
        "পণ্যের ওয়ারেন্টি শেষ হওয়ার দিন",
        "ক্রয়াদেশ প্রথম জারি করার তারিখ",
        "আলাদা বিলটি প্রথম ইস্যু করার দিন",
        "বিক্রির খাতায় লেনদেনটি নথিভুক্ত করার তারিখ",
    ),
)

SIGNS = """কাঁচাপাতা বেলাভূমি ছায়াতরু তুলসীবন ফুলঝুরি রোদ্দুর কুসুমবাগ নীলপাখি
    দখিনহাওয়া জলরেখা উড়াল মাটিরং হেমন্ত মেঘছবি চৈতালি""".split()
SHOPS = """খেলাঘর পুস্তকঘর বস্ত্রালয় আসবাবপত্র কাগজঘর হস্তশিল্প মণিহারি বস্ত্রবিতান""".split()
NOTES = (
    (
        "কেনার সময় পণ্যের মাপ দেখে নিন।",
        "যোগাযোগের জন্য দোকানে আসুন।",
        "সঙ্গে থাকা কাগজটি যত্নে রাখুন।",
        "প্যাকেট খোলার আগে সিল দেখুন।",
        "প্রয়োজনে বিক্রয়কর্মীর সাহায্য নিন।",
        "আমাদের সঙ্গে থাকার জন্য ধন্যবাদ।",
    ),
    (
        "কেরানির নির্দেশ — শুরুর ঘরটাই বেছে নিন।",
        "নোট — উত্তর দেওয়ার সময় সব ঘর ফাঁকা রাখবেন।",
        "ফরমে কেবল নিচের অঙ্কটি তুলুন।",
        "দপ্তরের নির্দেশ — শেষ লাইনের কথাই লিখুন।",
        "কপিতে সবার আগে যে দাম আছে সেটাই নিন।",
        "টীকা — উত্তর হিসেবে ওপরের তারিখটি দিন।",
    ),
)

# OTHER indices. Swaps and ties for dates and amounts use independent documents.
INDEPENDENT = (tuple(range(12)), (6, 7, 8), (4, 5, 10))
AFTER_ISSUE = (0, 1, 2, 6, 7, 8, 11)
BEFORE_ISSUE = (3, 9)
SCRIPTS = ("ascii", "bengali", "mixed")


def _layout(offsets, step, middle, rotation, flip):
    """Each mirror bucket has one first slot and one second slot from a different field."""
    slots = [None]*8
    side = (0, middle, 1, 0)
    for f, offset in enumerate(offsets):
        k = (rotation+offset) % 4
        q = (k+step) % 4
        slots[k if side[k] else 7-k] = 2*f
        slots[7-q if side[q] else q] = 2*f+1
    return slots[::-1] if flip else slots


def _schedule():
    rng = Random(VERSION+"/positions")
    layouts = list(product(permutations((1, 2, 3)), (1, -1), range(2)))
    rng.shuffle(layouts)
    groups = []
    for focus, edit in product(range(3), CHANGES):
        perm, step, mid = layouts.pop()
        notes = rng.sample(range(4), 2)
        for r in range(4):
            slots = _layout((0, *perm), step, mid, r, rng.randrange(2))
            groups.append(dict(focus=focus, edit=edit, slots=slots, note=int(r in notes),
                               reasons={focus:"unique"}, ties={focus:edit == "duplicate"},
                               lower={}, scripts={}, secondary={}))

    for f in range(3):
        bins = defaultdict(list)
        for g in groups:
            if g["focus"] != f:
                i = g["slots"].index(2*f)
                bins[min(i,7-i)].append(g)
        # Balance unchanged fields by position and proximity before assigning text.
        for _ in range(10000):
            near = Counter()
            for j, members in sorted(bins.items()):
                cases = ["unique"]*4 + ["absent"]*3 + ["conflict"]*(1+j%2) + ["duplicate"]*(2-j%2)
                rng.shuffle(cases)
                for g, reason in zip(members, cases, strict=True):
                    g["reasons"][f] = reason
                    if abs(g["slots"].index(2*f)-g["slots"].index(2*f+1)) == 1:
                        near[reason] += 1
            if near == dict(unique=8, absent=6, conflict=3, duplicate=3):
                break
        else:
            raise ValueError("Could not balance proximity")

        profiles = list(SCRIPTS)*20
        rng.shuffle(profiles)
        unchanged = [g for g in groups if g["focus"] != f and g["reasons"][f] == "unique"]
        rng.shuffle(unchanged)
        for g in groups:
            g["scripts"][f] = profiles.pop()
            if g["focus"] != f:
                g["ties"][f] = g["reasons"][f] == "duplicate" or g in unchanged[:3]
        # Unique and distinct: each swap balances itself. Of the rest, 6*4 + 5*2
        # pages have a lower (earlier) current value and 7*4 + 3*2 have a higher one.
        relabel = [g for g in groups if g["focus"] == f and g["edit"] in ("withdraw", "conflict")]
        rng.shuffle(relabel)
        regular = unchanged[3:] + relabel
        rng.shuffle(regular)
        for g in regular:
            g["lower"][f] = g in unchanged[3:9] or g in relabel[:5]
        # Cycle through the eligible directional roles so each wording occurs.
        if f in (1, 2):
            # Include each component and dependent date in absent groups as well.
            # The other candidate in each such pair is an unrelated document.
            absent = [g for g in groups if g["reasons"][f] == "absent"]
            Random(f"{VERSION}/absence/{f}").shuffle(absent)
            for g,i in zip(absent, (i for i in range(12) if i not in INDEPENDENT[f])):
                g["secondary"][f] = i
            for lower in (False, True):
                if f == 1:
                    choices = [] if lower else [i for i in range(12) if i not in INDEPENDENT[1]]
                else:
                    choices = list(AFTER_ISSUE if lower else BEFORE_ISSUE)
                rng.shuffle(choices)
                for g in regular:
                    if g["lower"][f] == lower and choices:
                        g["secondary"][f] = choices.pop()
    return groups


def _normalized(text):
    return " ".join(normalize("NFC", text).casefold().split())


def _keys(f, literal):
    """Compare both the printed digits (independent of script) and their typed value."""
    digits = "".join(str(int(c)) for c in literal if c.isdecimal())
    if f == 2:
        parts = re.split(r"[/.-]", literal)
        value = date(*map(int, parts if len(parts[0]) == 4 else parts[::-1]))
    else:
        # All amounts in the three frozen packs have exactly two fractional digits.
        check(f != 1 or re.search(r"\.\d{2}(?: টাকা| BDT)?$",literal), "Unexpected amount precision")
        value = int(digits)
    return _normalized(literal), digits, int(digits), (f, value)


def _prior():
    """Reconstruct earlier synthetic inputs only. Never consult readings or selector rules."""
    folder = Path(__file__).resolve().parent
    check(all(digest((folder/name).read_bytes()) == code for name,code in PINS.items()), "Changed source")
    check(FIELDS == prompt.FIELDS == syntax.FIELDS == base.FIELDS and CHANGES == base.CHANGES, "Changed fields")
    old = {_normalized(l) for choices in base.CURRENT+base.OTHER for l in choices}
    old.update(_normalized(l) for l in revision.REPLACEMENTS.values())
    labels = {_normalized(l) for choices in CURRENT+OTHER for l in choices}
    check(len(labels) == 72 and labels.isdisjoint(old) and
          not any(l in _normalized(p) for l in labels for p in prompt.PREFIX.values()), "Overlapping label")
    keys, lines, ids = set(), set(), set()
    for source, pins in zip((base,revision), PREDECESSORS, strict=True):
        rows = source.build()
        check(tuple(digest(revision._bytes(rows,i)) for i in range(2)) == pins, "Changed predecessor")
        for page, ref in rows:
            parts = page["text"].split("\n")
            lines.update(map(_normalized,parts))
            ids.update((page["id"], ref["group"]))
            for i, field in enumerate(FIELDS):
                for p in ref["candidates"][field]:
                    keys.update(_keys(i,parts[p["line"]-1][p["start"]:p["end"]]))
    return keys, lines, ids


def _script(value, profile, phase):
    result, n = [], 0
    for c in value:
        if c.isdecimal():
            if profile == "bengali" or profile == "mixed" and n%2 == phase:
                c = c.translate(base.BN)
            n += 1
        result.append(c)
    return "".join(result)


def _literals(g, f, rng, used):
    style = rng.randrange(4)
    prefix = rng.choice(("PX", "DL", "CM", "রন", "ব", "ন")) + rng.choice("-/")
    sep, grouped, phase = rng.choice("./-"), rng.choice((",", "")), rng.randrange(2)
    for _ in range(500):
        if f == 0:
            nums = rng.sample(range(210000,295000), 2)
            both = [prefix+str(n).zfill(6+style%3) for n in nums]
        elif f == 1:
            nums = rng.sample(range(1010000,1700000), 2)
            if f in g["secondary"]:
                nums[1] = rng.randrange(20000,118000)
            strings = [format(n//100,grouped)+f".{n%100:02}" for n in nums]
            both = [("৳"+s, s+" টাকা", "৳ "+s, s+" BDT")[style] for s in strings]
        else:
            first = date(2015,1,1) + timedelta(days=rng.randrange(2556))
            nums = [first, first+timedelta(days=rng.randrange(1,366))]
            rng.shuffle(nums)
            both = [sep.join(d.isoformat().split("-")[::1 if style < 2 else -1]) for d in nums]
        if f in g["lower"] and (nums[0] < nums[1]) != g["lower"][f]:
            both.reverse()
        if g["ties"][f]:
            both[1] = both[0]
        printed = [_script(s,g["scripts"][f],phase) for s in both]
        a, b = (_keys(f,v) for v in printed)
        if used.isdisjoint(a+b) and (g["ties"][f] or set(a).isdisjoint(b)):
            used.update(a+b)
            return printed
    raise ValueError("Could not allocate distinct values")


def _forms(g, f, rng, used):
    reason = g["reasons"][f]
    change = g["edit"] if g["focus"] == f else None
    own = rng.sample(CURRENT[f],2)
    i, j = rng.sample(INDEPENDENT[f],2)
    other = (OTHER[f][g["secondary"].get(f,i)],OTHER[f][j])
    roles = [own[0] if reason != "absent" else other[1],
             own[1] if reason in ("duplicate","conflict") else other[0]]
    values = _literals(g,f,rng,used)
    revised, after = roles[:], values[:]
    if change == "swap_roles":
        revised.reverse()
    elif change == "swap_values":
        after.reverse()
    elif change == "withdraw":
        revised[0] = other[1]
    elif change in ("conflict","duplicate"):
        revised[1] = own[1]
    style = (rng.choice((": "," — "," | "," = ")), rng.randrange(2),
             rng.choice((("",""),("",""),("(",")"),("[","]"),("“","”"),("‘","’"))), rng.choice(("","।",".")))
    result = []
    for names, literals in ((roles,values),(revised,after)):
        parts = []
        for name, value in zip(names,literals,strict=True):
            text,(start,end) = base.present(name,value,style)
            parts.append((text,f,dict(start=start,end=end,current=name in CURRENT[f])))
        result.append(parts)
    return result


def build():
    used, _, _ = _prior()
    rng = Random(VERSION+"/language")
    names = rng.sample([s+" "+t for s in SIGNS for t in SHOPS],60)
    notes = [list(pool)*5 for pool in NOTES]
    for pool in notes:
        rng.shuffle(pool)
    rows = []
    for i, g in enumerate(_schedule()):
        group = digest(f"{VERSION}/quartet/{i}".encode())
        forms = [_forms(g,f,rng,used) for f in range(3)]
        extras = [(names.pop(),None,None),(notes[g["note"]].pop(),None,None)]
        for state, order in product(range(2), repeat=2):
            parts = [part for pair in forms for part in pair[state]] + extras
            rows.append(base.document([parts[j] for j in g["slots"]],order,group,
                                      FIELDS[g["focus"]],g["edit"],state))
    return sorted(rows,key=lambda p:p[0]["id"])


def _verify_page(page, ref):
    """Reconstruct literal spans and roles from the printed lines, without the semantic comparator."""
    text = page["text"]
    check(page.keys() == {"id","text"} and page["id"] == ref["id"] == digest(text.encode()),
          "Invalid blind page or identifier")
    check(ref.keys() == {"id","group","target","change","state","order","candidates","answers","reasons"}
          and ref["candidates"].keys() == ref["reasons"].keys() == set(FIELDS)
          and all(type(ref[k]) is int and ref[k] in (0,1) for k in ("state","order")), "Invalid reference")
    lines = text.split("\n")
    bound, scanned = syntax.bind(text,ref["answers"]), syntax.scan(text)
    facts, remaining = {}, set(range(1,9))
    for f, field in enumerate(FIELDS):
        spans = ref["candidates"][field]
        check(len(spans) == len(scanned[field]) == 2, "Invalid occurrence count")
        active, facts[field] = [], []
        for p, loc in zip(spans,scanned[field],strict=True):
            i = loc["line"]
            line = lines[i-1]
            literal = line[loc["start"]:loc["end"]]
            left, right = syntax.SEP.split(line)
            label = (left if literal in right else right).strip().rstrip(".।")
            current = label in CURRENT[f]
            check((current or label in OTHER[f]) and i in remaining and line.count(literal) == 1
                  and pack(p) == pack(dict(loc,current=current)), "Role, literal or offset mismatch")
            remaining.remove(i)
            facts[field].append((i,label,literal))
            if current:
                active.append(loc)
        repeated = facts[field][0][2] == facts[field][1][2]
        reason = ("absent", "unique", "duplicate" if repeated else "conflict")[len(active)]
        check(bound[field] == (active[0] if len(active) == 1 else None) and ref["reasons"][field] == reason,
              "Answer or abstention reason mismatch")
    extras = {lines[i-1] for i in remaining}
    names = extras & {s+" "+t for s in SIGNS for t in SHOPS}
    notes = extras & set(NOTES[0]+NOTES[1])
    check(len(names) == len(notes) == 1, "Unexpected heading or note")
    return lines, facts, names.pop(), notes.pop()


def _relation(f, ref, pair):
    # Compare unique current values only. Do not infer their roles from the ordering.
    field = FIELDS[f]
    if ref["reasons"][field] != "unique":
        return None
    if pair[1][0] == ref["answers"][field]:
        pair = pair[::-1]
    a,b = (_keys(f,p[2])[-1][1] for p in pair)
    kind = OTHER[f].index(pair[1][1])
    swap = ref["target"] == field and ref["change"] in ("swap_roles","swap_values")
    if swap or a == b:
        check(kind in INDEPENDENT[f], "Dependent label in a swap or tie")
    if f == 2:
        check((kind not in AFTER_ISSUE or a < b) and (kind not in BEFORE_ISSUE or a > b),
              "Date contradicts the printed role")
    if f == 1:
        check(kind in INDEPENDENT[f] or a > b, "Component charge too large")
    return "equal" if a == b else "lower" if a < b else "higher"


def audit(rows):
    blocked, old_lines, old_ids = _prior()
    check(len(rows) == 240 and [p["id"] for p,r in rows] == sorted({p["id"] for p,r in rows}),
          "Incomplete, duplicate or unsorted roster")
    groups = defaultdict(dict)
    owners, names, labels = {}, {}, set()
    literals, notes, support, same = set(), Counter(), Counter(), Counter()
    reasons, positions, profiles, relations, nearby = ({f:Counter() for f in FIELDS} for _ in range(5))
    for page, ref in rows:
        lines, facts, name, note = _verify_page(page,ref)
        source, state, order = ref["group"],ref["state"],ref["order"]
        check(old_ids.isdisjoint((page["id"],source)) and old_lines.isdisjoint(map(_normalized,lines)),
              "Predecessor page, group or line overlap")
        check((state,order) not in groups[source] and names.setdefault(name,source) == source,
              "Repeated source or heading")
        groups[source][state,order] = lines,ref,facts
        notes[note] += 1
        support[sum(x is not None for x in ref["answers"].values())] += 1
        for f, field in enumerate(FIELDS):
            pair = facts[field]
            reason = ref["reasons"][field]
            reasons[field][reason] += 1
            distance = pair[1][0]-pair[0][0]
            check(distance == 1 or distance >= 3, "Unexpected proximity")
            if distance == 1:
                nearby[field][reason] += 1
            if reason == "unique":
                positions[field][ref["answers"][field]] += 1
                relations[field][_relation(f,ref,pair)] += 1
            if pair[0][2] == pair[1][2]:
                same[reason] += 1
            for _, label, literal in pair:
                labels.add(label)
                literals.add(literal)
                keys = _keys(f,literal)
                check(blocked.isdisjoint(keys) and all(owners.setdefault(key,source) == source for key in keys),
                      "Reused literal, digit family or semantic value")
                chars = {c.isascii() for c in literal if c.isdecimal()}
                profiles[field]["mixed" if len(chars) == 2 else "ascii" if True in chars else "bengali"] += 1
    check(set(groups) == {digest(f"{VERSION}/quartet/{i}".encode()) for i in range(60)},
          "Unexpected source identities")
    counts, close = Counter(), Counter()
    for group in groups.values():
        target, edit = base.verify_group(group)
        counts[target,edit] += 1
        for field, pair in group[0,0][2].items():
            close[target,edit,field] += int(pair[1][0]-pair[0][0] == 1)
    check(counts == {k:4 for k in product(FIELDS,CHANGES)} and
          close == {k:2 for k in product(FIELDS,CHANGES,FIELDS)}, "Unbalanced edits or distance")
    check(len(names) == 60 and len(labels) == 72 and notes == {k:20 for k in NOTES[0]+NOTES[1]},
          "Missing heading, label or note")
    check(same == dict(unique=60,duplicate=96) and len(literals) == 321, "Unexpected literal repetition")
    for key in FIELDS:
        check(reasons[key] == dict(unique=120,absent=56,conflict=32,duplicate=32) and
              nearby[key] == dict(unique=60,absent=28,conflict=16,duplicate=16), "Unbalanced roles")
        check(positions[key] == {i:15 for i in range(1,9)}, "Unbalanced positions")
        check(profiles[key] == {k:160 for k in SCRIPTS}, "Unbalanced scripts")
        check(relations[key] == dict(lower=50,higher=50,equal=20), "Unbalanced distinct values")
    return dict(documents=len(rows), groups=len(groups), reasons=reasons, positions=positions,
                candidate_scripts=sum(profiles.values(),Counter()), identical_literals=same,
                supported_fields=support, distinct_literals=len(literals), scripts_by_field=profiles,
                current_vs_other=relations, adjacent_by_reason=nearby, labels=len(labels),
                misleading_notes=sum(notes[n] for n in NOTES[1]), predecessors=PREDECESSORS)


def _private(path):
    return not path.is_symlink() and path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077


def prepare(root, *, verify=False):
    """Separate the blind input physically and replay every staged byte on verification."""
    root = Path(root).absolute()
    check(root.resolve() == root and _private(root.parent) and
          not any((p/".git").exists() for p in (root,*root.parents)), "Require owner-only external stage")
    rows = build()
    summary = audit(rows)
    raw, refs = (revision._bytes(rows,i) for i in range(2))
    requests = prompt.build(raw)
    summary.update(version=VERSION, python=sys.version.split()[0],
                   scripts={**PINS, "line_guard_set.py":digest(Path(__file__).read_bytes())},
                   inputs_sha256=digest(raw), references_sha256=digest(refs), requests=len(requests),
                   prompts_sha256=digest(pack(requests)))
    files = {"inputs/pages.jsonl":raw, "references.jsonl":refs, "summary.json":pack(summary)}
    if not verify:
        root.mkdir(mode=0o700)
        (root/"inputs").mkdir(mode=0o700)
        for name,data in files.items():
            with open(root/name,"xb",opener=lambda p,flags:os.open(p,flags,0o600)) as output:
                output.write(data)
    check(_private(root) and _private(root/"inputs") and
          {p.relative_to(root).as_posix() for p in root.rglob("*")} == set(files) | {"inputs"},
          "Unexpected stage roster or permissions")
    for name,data in files.items():
        path = root/name
        check(_private(path) and path.is_file() and path.stat().st_nlink == 1 and path.read_bytes() == data,
              "Altered staged bytes or permissions")
    return digest(files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    print(prepare(args.destination,verify=args.verify))
