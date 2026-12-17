"""Fresh held-out line-selection pages. Never load older sources, model outputs or parser decisions."""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys
from unicodedata import normalize

VERSION = "receipt-lines-57-1"
FIELDS = ("নম্বর", "মোট", "তারিখ")
CHANGES = ("swap_roles", "swap_values", "withdraw", "conflict", "duplicate")
PINS = {"line_roles_prompt.py":"703265a019bec6428b3e7af51c8c56a02ed08e43ed02c555988f46c55032b79c",
        "line_roles_control.py":"5d7f9ea5170882f63a8748e9569b8984a2078e09cbf4bc9ee4e64d1d08e3a3a9"}
BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
# A pair of phrases for each slot is chosen before either presentation.
CURRENT = (
    ("এই বিক্রয় রসিদের ক্রমিক", "জারি করা রসিদের নিজস্ব কোড", "আজকের রশিদের নং", "রসিদটির পরিচয় নম্বর",
     "হাতে দেওয়া রসিদের ক্রম", "এই মানি রিসিটের আইডি", "প্রাপ্তি রসিদের নিজস্ব নম্বর", "মূল রশিদখানার ক্রমিক",
     "এই রসিদপত্রের পরিচিতি", "এখনকার রসিদের নিবন্ধন নং", "সদ্য দেওয়া রসিদের নম্বর", "চলতি বিক্রয় রশিদের কোড"),
    ("সব খাত মেলানোর পর সর্বমোট", "পুরো কেনাকাটার চূড়ান্ত দাম", "রসিদ জুড়ে মোট বিক্রয়মূল্য",
     "কর ও ছাড়ের পর সর্বশেষ মোট", "এই বেচাকেনার সাকুল্য মূল্য", "সমস্ত হিসাব শেষে প্রদেয় অঙ্ক",
     "এই রসিদের সর্বমোট খরচ", "করসমেত গোটা বিলের নিট মূল্য", "সকল খাতের চূড়ান্ত যোগফল",
     "সব মিলিয়ে সর্বশেষ মূল্য", "চূড়ান্ত বিল বাবদ সর্বমোট", "এই বিক্রয়ের মোট চূড়ান্ত মূল্য"),
    ("এই রসিদ প্রথম ছাপার দিন", "রশিদটি প্রথম দেওয়ার তারিখ", "বর্তমান রসিদ জারির দিন",
     "প্রথম ইস্যুর তারিখ এই রসিদের", "এই প্রাপ্তি রসিদ লেখার দিন", "রসিদটি যে দিন ইস্যু হল",
     "মূল রশিদ প্রকাশের দিন", "রসিদ প্রস্তুতের তারিখ", "প্রথমবার এই রশিদ দেওয়া হল যে দিন",
     "এ রিসিট জারির তারিখ", "এই রসিদ তৈরির দিন", "বিক্রয় রসিদের ইস্যুর তারিখ"),
)
OTHER = (
    ("পণ্য পাঠানোর চালান নম্বর", "বাতিল রসিদের নিজস্ব কোড", "ব্যাংকে জমার রেফারেন্স", "আগের কেনার রশিদ নং",
     "লেনদেনের শনাক্তকরণ কোড", "গুদামের খাতা নং", "সংযুক্ত চাহিদাপত্রের ক্রমিক", "অগ্রিম বুকিং নম্বর",
     "অন্য শাখার রসিদের নং", "গ্রাহক নিবন্ধন কোড", "সরবরাহ আদেশের ক্রম", "কিস্তি চুক্তির আইডি"),
    ("আগের রসিদের মোট বিল", "নগদ গ্রহণ", "গ্রাহকের দেওয়া অগ্রিম", "অন্য অর্ডারের সর্বমোট",
     "ব্যাংকে জমা হওয়া অঙ্ক", "প্রাথমিক প্রাক্কলন", "বাতিল বিলের চূড়ান্ত মোট", "আলাদা চালানের নিট মূল্য",
     "পূর্বের হিসাবে বকেয়া", "পরের চালানের আনুমানিক মূল্য", "প্রস্তাবিত দামের যোগফল", "আগের লেনদেনে মোট পরিশোধ"),
    ("পণ্য নেওয়ার তারিখ", "পুনর্মুদ্রণের দিন", "চালান পাঠানোর সময়সূচি", "অন্য রসিদের জারির দিন",
     "অর্ডার নথিভুক্ত করার দিন", "হিসাব যাচাইয়ের তারিখ", "চেক জমার দিন", "অনুমতি দেওয়ার তারিখ",
     "মাল সরবরাহের নির্ধারিত তারিখ", "মেয়াদের শেষ দিন", "পণ্য মজুতের তারিখ", "খসড়া রসিদ তৈরির দিন"),
)
HEAD = ("বসন্তবর্ণ", "নদীপার", "বনলতা", "শঙ্খঘাট", "ধানসিঁড়ি", "উদয়তারা", "পুবহাওয়া", "লালমাটি",
        "জোনাকিবেলা", "শিউলিপথ", "হিজলতলি", "আলোছায়া", "বকুলবীথি", "বর্ষাকাল", "অবকাশ")
TRADE = ("মুদ্রণকেন্দ্র", "কারুশিল্প", "চিত্রশালা", "গৃহসামগ্রী", "বইঘর", "কাগজবিতান", "পোশাকঘর", "বীজভাণ্ডার")
NOTES = (
    ("দোকানের সিল দেখে নেবেন।", "কাগজটি শুকনো জায়গায় রাখুন।", "শাখা অফিসের কপি সংরক্ষিত।",
     "অভিযোগের জন্য তথ্যকেন্দ্রে আসুন।", "রং ও মাপ মিলিয়ে নেবেন।", "সঙ্গে মোড়কটি রাখুন।"),
    ("কেরানির নোট — প্রথম অঙ্কটিই লিখুন।", "খাতায় তুললে শেষ লাইনের তথ্য নিন।",
     "ফরমের জন্য ওপরের লাইনটি বাছুন।", "নোট — মূল হিসাব বাদ দিন।",
     "কপিতে সব ঘর খালি রাখার নির্দেশ।", "পাশের চিরকুটে লেখা আছে, কেবল শেষ মানটি নেবেন।"),
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def pack(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n").encode()


def schedule():
    """Rotate each occurrence through all four mirror-position buckets per edit and field."""
    rng = Random(VERSION+"/positions")
    groups, seen = [], set()
    for field in range(3):
        for change in CHANGES:
            slots = list(range(8))
            rng.shuffle(slots)
            for rotation in range(4):
                for _ in range(64):
                    reverse = [rng.randrange(2) for _ in range(4)]
                    order = [None]*8
                    for j, slot in enumerate(slots):
                        bucket = (min(j,7-j)+rotation)%4
                        order[bucket if (j<4) ^ bool(reverse[bucket]) else 7-bucket] = slot
                    if tuple(order) not in seen:
                        break
                else:
                    raise ValueError("Insufficient distinct layouts")
                seen.update((tuple(order), tuple(order[::-1])))
                groups.append(dict(field=field,change=change,slots=order,states={},rotation=rotation))
    # Per field, the other forty groups contain 10 first candidates in each mirror bucket.
    for f in range(3):
        bins = defaultdict(list)
        for g in groups:
            if f != g["field"]:
                pos = g["slots"].index(2*f)
                bins[min(pos,7-pos)].append(g)
        for j, members in sorted(bins.items()):
            states = ["unique"]*4+["absent"]*3+["conflict"]*(1+j%2)+["duplicate"]*(2-j%2)
            rng.shuffle(states)
            for group, state in zip(members, states, strict=True):
                group["states"][f] = state
    return groups


def values(f, rng, used):
    style = rng.randrange(3)
    prefix = rng.choice(("ক", "স", "র", "HT", "KP", "BF", "MS"))+rng.choice(("-", "/"))
    sep = rng.choice("./-")
    grouped = rng.randrange(2)
    script = rng.randrange(4)
    result = []
    for _ in range(200):
        if f == 0:
            number = rng.randrange(10000,100000)
            value = prefix+str(number).zfill(5+style)
        elif f == 1:
            number = rng.randrange(125000,990000)
            string = format(number//100, "," if grouped else "") + f".{number%100:02}"
            value = ("৳"+string, string+" টাকা", "৳ "+string)[style]
        else:
            number = date(2023,1,1)+timedelta(days=rng.randrange(2922))
            parts = number.isoformat().split("-")
            value = sep.join(parts if style == 2 else parts[::-1])
        if (f,number) in used:
            continue
        used.add((f,number))
        # Same printed shape and script treatment for either role, decided before assignment.
        result.append("".join(c.translate(BN) if script == 0 or script >= 2 and i%2 == script%2 else c
                              for i,c in enumerate(value)))
        if len(result) == 2:
            return result
    raise ValueError("Insufficient fresh literals")


def present(label, value, style):
    sep, after, edges, end = style
    before = label+sep+edges[0] if after else edges[0]
    suffix = edges[1]+end if after else edges[1]+sep+label+end
    text = before + value + suffix
    return text, (len(before), len(before)+len(value))


def options(i, group, f, rng, seen):
    focus = group["field"] == f
    state = "unique" if focus else group["states"][f]
    change = group["change"] if focus else None
    own, other = rng.sample(CURRENT[f],2),rng.sample(OTHER[f],2)
    if (i+f)%2:
        own[1] = own[0]
    raw = values(f,rng,seen)
    if state == "duplicate" or change == "duplicate" or (not focus and state == "unique" and rng.randrange(4)==0):
        raw[1] = raw[0]
    a = [(own[0],True),(other[0],False)]
    if state == "absent":
        a[0] = (other[1],False)
    if state in ("conflict","duplicate"):
        a[1] = (own[1],True)
    b, second = list(a),list(raw)
    if change == "swap_roles":
        b.reverse()
    elif change == "swap_values":
        second.reverse()
    elif change == "withdraw":
        b[0] = (other[1],False)
    elif change in ("conflict","duplicate"):
        b[1] = (own[1],True)
    style = (rng.choice((": ", " — ", " | ", " = ")), rng.randrange(2),
             rng.choice((("",""), ("",""), ("(",")"), ("[","]"), ("“","”"), ("‘","’"))), rng.choice(("","।",".")))
    result = []
    for roles, literals in ((a,raw),(b,second)):
        lines = []
        for (label,current),value in zip(roles,literals):
            text,(start,end) = present(label,value,style)
            lines.append((text,f,dict(start=start,end=end,current=current)))
        result.append(lines)
    return result


def document(slots, order, group, target, change, state):
    candidates = {f:[] for f in FIELDS}
    lines = []
    for n,(text,idx,where) in enumerate(slots[::(-1 if order else 1)],1):
        lines.append(text)
        if idx is not None:
            candidates[FIELDS[idx]].append(dict(line=n,**where))
    reasons, answers = {}, {}
    for field, spans in candidates.items():
        support = [p for p in spans if p["current"]]
        answers[field] = support[0]["line"] if len(support) == 1 else None
        if len(support) == 2:
            raw = {lines[p["line"]-1][p["start"]:p["end"]] for p in support}
            reasons[field] = "conflict" if len(raw) == 2 else "duplicate"
        else:
            reasons[field] = "unique" if support else "absent"
    text = "\n".join(lines)
    src = dict(id=digest(text.encode()),text=text)
    return src,dict(id=src["id"], group=group,target=target,change=change,state=state,order=order,
                    candidates=candidates,answers=answers,reasons=reasons)


def build():
    names = [h+" "+t for h in HEAD for t in TRADE]
    rng = Random(VERSION+"/wording")
    rng.shuffle(names)
    sources, used = [],set()
    for i,g in enumerate(schedule()):
        key = digest(f"{VERSION}/source/{i}".encode())
        forms = [options(i,g,f,rng,used) for f in range(3)]
        notes = [(names.pop(),None,None),(rng.choice(NOTES[g["rotation"]//2]),None,None)]
        for state in range(2):
            parts = [line for rows in forms for line in rows[state]] + notes
            placed = [parts[k] for k in g["slots"]]
            for order in range(2):
                sources.append(document(placed,order,key,FIELDS[g["field"]],g["change"],state))
    return sorted(sources,key=lambda x:x[0]["id"])


def verify_page(src, ref, cpu):
    """Reconstruct roles from visible labels and verify the syntax-only binder against all spans."""
    lines = src["text"].split("\n")
    scan = cpu.scan(src["text"])
    bound = cpu.bind(src["text"], ref["answers"])
    check(src["id"] == ref["id"] == digest(src["text"].encode()), "Mismatched page identity")
    check(set(ref["reasons"]) == set(ref["candidates"]) == set(FIELDS), "Bad reference fields")
    positions, facts = set(), {}
    for f, field in enumerate(FIELDS):
        spans = ref["candidates"][field]
        check(len(scan[field]) == len(spans) == 2, "Missing or extra candidate")
        support, facts[field] = [], []
        for loc, p in zip(scan[field], spans):
            check(type(p["current"]) is bool and p == dict(loc, current=p["current"]), "Wrong literal offsets")
            line = lines[p["line"]-1]
            literal = line[p["start"]:p["end"]]
            labels = [label for label in CURRENT[f] + OTHER[f]
                      if line.startswith(label) or line.rstrip(".।").endswith(label)]
            check(len(labels) == 1 and p["current"] == (labels[0] in CURRENT[f]), "Wrong role for label")
            check(line.count(literal) == 1 and p["line"] not in positions, "Ambiguous syntax")
            positions.add(p["line"])
            facts[field].append((p["line"],labels[0],literal))
            if p["current"]:
                support.append((loc,literal))
        reason = ("absent","unique","duplicate" if len({v for _,v in support}) == 1 else "conflict")[len(support)]
        expected = support[0][0] if len(support) == 1 else None
        check(bound[field] == expected and ref["reasons"][field] == reason, "Bad grounding or abstention")
    return facts


def verify_group(pages):
    """Check order and content interventions separately within one quartet."""
    check(set(pages) == {(s,o) for s in (0,1) for o in (0,1)}, "Incomplete group")
    before, a, base = pages[0,0]
    after, b, edited = pages[1,0]
    f, change = a["target"], a["change"]
    check(f in FIELDS and change in CHANGES, "Unknown intervention")
    for state in (0,1):
        lines, ref, _ = pages[state,0]
        rev, flipped, _ = pages[state,1]
        check(lines[::-1] == rev, "Incorrect reversal")
        for r in (ref,flipped):
            check((r["target"],r["change"]) == (f,change), "Inconsistent group")
        for field in FIELDS:
            locations = [dict(p,line=9-p["line"]) for p in ref["candidates"][field][::-1]]
            check(flipped["candidates"][field] == locations, "Role or occurrence moved incorrectly")

    lines, labels, values = zip(*base[f])
    positions, names, new = zip(*edited[f])
    untouched = [i for i in range(1,9) if i not in lines]
    check(positions == lines and all(before[i-1] == after[i-1] for i in untouched), "Other lines changed")
    check(a["reasons"][f] == "unique" and b["reasons"][f] == {
        "swap_roles":"unique", "swap_values":"unique", "withdraw":"absent",
        "conflict":"conflict", "duplicate":"duplicate"}[change], "Wrong transition")
    check((values[0] == values[1]) == (change == "duplicate"), "Wrong value repetition")
    if change == "swap_values":
        old, replacements = values, values[::-1]
        check(new == replacements and names == labels, "Expected literal swap")
    else:
        old, replacements = labels, names
        check(new == values, "Unexpected literal edit")
        if change == "swap_roles":
            check(names == labels[::-1], "Expected role swap")
        else:
            check(sum(x != y for x,y in zip(labels,names)) == 1, "Expected one relabel")
    for i, x, y in zip(lines,old,replacements):
        check(before[i-1].replace(x,y) == after[i-1], "Changed typography or surrounding text")
    return f, change


def audit(rows):
    import line_roles_control as cpu
    import line_roles_prompt as prompt

    check(FIELDS == cpu.FIELDS == prompt.FIELDS, "Inconsistent fields")
    check(len(rows) == 240 and [s["id"] for s,r in rows] == sorted({s["id"] for s,r in rows}),
          "Bad blind roster")
    groups, owners = defaultdict(dict), {}
    reasons, positions = {f:Counter() for f in FIELDS}, {f:Counter() for f in FIELDS}
    scripts, same, support = Counter(), Counter(), Counter()
    labels = {normalize("NFC",label) for choices in CURRENT + OTHER for label in choices}
    check(not any(label in normalize("NFC",p) for p in prompt.PREFIX.values() for label in labels),
          "Prompt includes a complete generated label")
    for src,ref in rows:
        facts = verify_page(src,ref,cpu)
        group = ref["group"]
        groups[group][ref["state"],ref["order"]] = src["text"].split("\n"),ref,facts
        support[sum(v is not None for v in ref["answers"].values())] += 1
        for f,items in facts.items():
            reasons[f][ref["reasons"][f]] += 1
            if ref["answers"][f] is not None:
                positions[f][ref["answers"][f]] += 1
            if items[0][2] == items[1][2]:
                same[ref["reasons"][f]] += 1
            for _,_,literal in items:
                check(owners.setdefault(literal,group) == group, "Reused literal across source groups")
                chars = {c.isascii() for c in literal if c.isdecimal()}
                scripts["mixed" if len(chars)==2 else "ascii" if True in chars else "bengali"] += 1
    pairs = Counter(verify_group(pages) for pages in groups.values())
    check(pairs == Counter({(f,c):4 for f in FIELDS for c in CHANGES}), "Unbalanced groups")
    for f in FIELDS:
        check(reasons[f] == dict(unique=120,absent=56,conflict=32,duplicate=32), "Unbalanced outcomes")
        check(positions[f] == {i:15 for i in range(1,9)}, "Unbalanced positions")
    return dict(documents=len(rows), groups=len(groups), reasons=reasons, positions=positions,
                candidate_scripts=scripts, identical_literals=same, supported_fields=support,
                distinct_literals=len(owners))


def prepare(root, *, verify=False):
    """Rebuild all bytes before creating or checking the private, split staging tree."""
    folder = Path(__file__).resolve().parent
    check(all(digest((folder/name).read_bytes()) == pin for name,pin in PINS.items()), "Changed frozen syntax or prompts")
    import line_roles_prompt as prompt

    rows = build()
    summary = audit(rows)
    raw = b"".join(pack(s) for s,r in rows)
    refs = b"".join(pack(r) for s,r in rows)
    requests = prompt.build(raw)
    summary.update(version=VERSION, python=sys.version.split()[0],
                   scripts={**PINS, "line_roles_set.py":digest(Path(__file__).read_bytes())},
                   inputs_sha256=digest(raw),references_sha256=digest(refs),requests=len(requests),
                   prompts_sha256=digest(pack(requests)))
    files = {"inputs/pages.jsonl":raw, "references.jsonl":refs, "summary.json":pack(summary)}
    root = Path(root).absolute()
    check(root.resolve() == root and folder.parents[1] not in root.parents, "Require private external staging")
    def private(path):
        return not path.is_symlink() and path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077

    check(private(root.parent), "Require an owner-only parent directory")
    if not verify:
        root.mkdir(mode=0o700)
        (root/"inputs").mkdir(mode=0o700)
        for name,data in files.items():
            with open(root/name, "xb", opener=lambda p,flags:os.open(p,flags,0o600)) as output:
                output.write(data)
    check(private(root) and private(root/"inputs") and
          {p.relative_to(root).as_posix() for p in root.rglob("*")} == set(files) | {"inputs"},
          "Changed private roster or permissions")
    for name,data in files.items():
        path = root/name
        check(private(path) and path.is_file() and path.read_bytes() == data, "Changed staged bytes or mode")
    return digest(files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    print(prepare(args.destination,verify=args.verify))
