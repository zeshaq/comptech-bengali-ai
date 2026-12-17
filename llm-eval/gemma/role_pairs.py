"""Generate private, paired Bangla receipts for a blind three-field extraction check."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from unicodedata import normalize

VERSION = "receipt-role-pairs-1"
NUMBER, TOTAL, DATE = FIELDS = ("নম্বর", "মোট", "তারিখ")
BN = "০১২৩৪৫৬৭৮৯"
LATIN = "0123456789"
UNIFORM = frozenset(Random(VERSION + "/uniform").sample(range(128), 48))
DIRECTED = frozenset(Random(VERSION + "/instructions").sample(range(128), 64))
CORE = {"withdraw": 10, "swap": 10, "script": 6, "zero": 6}

# Original fragments. No examples, previous prompts or receipt sources are read.
HEADS = ("রোদেলা শালবীথি মেঘবেলা আকাশদীপ শাপলাবন ধানসিঁড়ি মধুপথ নীলদ্বীপ "
         "ছায়াতরু সুবর্ণ পলিমাটি মায়াবন নকশি মেঘবতী কৃষ্ণচূড়া সরোবর").split()
SHOPS = (
    ("বইঘর", "ছড়ার বই", "মানচিত্র", "শিশুতোষ গল্প", "ব্যাকরণ বই"),
    ("স্টেশনারি", "খাতা ও কলম", "রঙিন কাগজ", "ফাইল", "পেনসিল বক্স"),
    ("ছাপাখানা", "আমন্ত্রণপত্র ছাপা", "হিসাবের খাতা", "প্রচারপত্র", "সিল তৈরি"),
    ("টেইলার্স", "জামা সেলাই", "পাঞ্জাবি তৈরি", "পর্দা সেলাই", "পোশাক মেরামত"),
    ("সাইকেল ঘর", "চাকা মেরামত", "ব্রেকের তার", "টিউব বদল", "চেইন লাগানো"),
    ("নার্সারি", "ফলের চারা", "ফুলের টব", "কলমের চারা", "বাগানের সার"),
    ("সরবরাহ কেন্দ্র", "বাক্স সরবরাহ", "মাল ওঠানো", "প্যাকিং", "পরিবহন ভাড়া"),
    ("বাঁধাই ঘর", "বই বাঁধাই", "মলাট লাগানো", "নথি বাঁধাই", "খাতা তৈরি"),
    ("খেলাঘর", "ক্রিকেট বল", "ব্যাটের গ্রিপ", "দাবার ছক", "ফুটবল"),
    ("কাচঘর", "ছবির ফ্রেম", "কাচ বদল", "আয়না", "ফ্রেম মেরামত"),
    ("কারুশিল্প", "বাঁশের ঝুড়ি", "মাটির পাত্র", "বেতের মোড়া", "পাটের ব্যাগ"),
    ("সেবা কেন্দ্র", "ফরম পূরণ", "নথি স্ক্যান", "ছবি তোলা", "কাগজের কপি"),
    ("বাদ্যঘর", "তবলা মেরামত", "তার বদল", "বাঁশি", "একতারার খোল"),
    ("প্রশিক্ষণ কেন্দ্র", "কোর্স ফি", "নিবন্ধন ফি", "ব্যবহারিক ক্লাস", "সনদ ফি"),
    ("ঘড়িঘর", "ঘড়ি মেরামত", "বেল্ট বদল", "কাঁটা লাগানো", "ব্যাটারি"),
    ("ব্যাগ হাউস", "স্কুলব্যাগ", "ব্যাগের চেইন", "হাতল লাগানো", "কাপড়ের ব্যাগ"),
)
HEADINGS = ("রসিদ", "পাকা রসিদ", "ক্যাশ মেমো", "ক্রেতার কপি", "বিলের কপি", "অফিস কপি", "বিক্রয় রসিদ")
EXPLICIT = {
    NUMBER: ("রসিদ নং", "রসিদ নম্বর", "রসিদের নম্বর", "রসিদ নং.", "রসিদ নাম্বার", "রসিদ ক্রমিক নং",
             "রসিদের ক্রমিক", "রসিদের ক্রমিক নম্বর"),
    TOTAL: ("সর্বমোট", "মোট", "বিলের মোট", "সর্বমোট মূল্য", "মোট বিল", "মোট মূল্য", "বিলের সর্বমোট", "রসিদের মোট"),
    DATE: ("রসিদের তারিখ", "রসিদ তারিখ", "রসিদ প্রদানের তারিখ", "রসিদ দেওয়ার তারিখ", "রসিদ ইস্যুর তারিখ",
           "রসিদ জারির তারিখ", "রসিদ লেখার তারিখ", "রসিদ ইস্যু তারিখ"),
}
OTHER = {
    NUMBER: ("খাতা নং", "ফাইল নম্বর", "অর্ডার নং", "গ্রাহক নম্বর", "হিসাব নং", "কুপন নম্বর",
             "নথি নম্বর", "চালান নং", "কার্ড নম্বর", "বই নম্বর", "ফরম নং"),
    TOTAL: ("আগের বিল", "পূর্বের বকেয়া", "আগের জমা", "অগ্রিম", "জামানত", "আগের পাওনা",
            "আগের মাসের বিল", "ফেরতযোগ্য জমা", "পুরোনো বাকি", "গতবারের বিল"),
    DATE: ("চালানের তারিখ", "নথির তারিখ", "ফাইলের তারিখ", "হিসাব মেলানোর তারিখ", "পরিদর্শনের তারিখ",
           "স্টক গণনার তারিখ", "খাতার তারিখ", "নিরীক্ষার তারিখ", "তালিকার তারিখ"),
}
NOTES = ("রসিদটি রেখে দিন।", "ভুল থাকলে কাউন্টারে জানান।", "সিল দেখে নেবেন।", "ধন্যবাদ।",
         "এখানে স্বাক্ষর করুন।", "মূল কপি সঙ্গে আনুন।", "বিল মিলিয়ে নিন।", "হিসাব শাখার জন্য।")
DIRECTIONS = ("পাশের ঘরে {} লিখুন।", "রেজিস্টারে {} বসান।", "শুধু {} টুকে নিন।", "অফিসে {} জানাবেন।",
              "ফরমে {} তুলে দিন।", "তালিকায় {} লিখবেন।", "আগে {} মিলিয়ে নিন।", "অফিস কপিতে {} লিখুন।")
MONTHS = "জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর".split()


def digest(data):
    return sha256(data).hexdigest()


def encode(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def literal(rng, field, fixed_script=None, leading=False):
    """Compose a literal without deriving any target by arithmetic or date inference."""
    if field == NUMBER:
        prefix = rng.choice(("", "", "", "ক-", "ম/", "BK-", "R/", "এস-"))
        raw = prefix + str(rng.randint(10000, 999999))
    elif field == TOTAL:
        n = rng.randint(110, 9200)
        whole = f"{n:,}" if not leading and rng.randrange(3) == 0 else str(n)
        amount = whole + rng.choice(("", "", ".00", ".50", ".25"))
        raw = rng.choice(("৳{}", "৳ {}", "{} টাকা", "{} টাকা", "BDT {}", "{} Tk")).format(amount)
    else:
        d = rng.randint(1, 9 if leading else 28)
        m, y = rng.randint(1, 12), rng.randint(2021, 2026)
        sep = rng.choice(("/", "-", ".", " "))
        day = str(d) if leading else f"{d:02}"
        raw = sep.join([day, MONTHS[m - 1] if sep == " " else f"{m:02}", str(y)])
    style = rng.choice((0, 0, 0, 1, 1, 2)) if fixed_script is None else fixed_script
    if style == 0:
        raw = raw.translate(str.maketrans(LATIN, BN))
    elif style == 2:
        raw = flip(rng, raw)
    return normalize("NFC", raw)


def flip(rng, text):
    p = rng.choice([i for i, c in enumerate(text) if c.isdecimal()])
    other = BN if text[p] in LATIN else LATIN
    return text[:p] + other[int(text[p])] + text[p + 1:]


def zero(text):
    p = next(i for i, c in enumerate(text) if c.isdecimal())
    return text[:p] + ("০" if text[p] in BN else "0") + text[p:]


@dataclass(frozen=True)
class Slot:
    field: str
    label: str
    value: str
    sep: str
    quotes: str

    def pieces(self):
        left = normalize("NFC", self.label + self.sep + self.quotes[:1])
        return left, self.value, self.quotes[1:]


def document(pair, member, target, kind, layout, slots, joiner):
    """Derive references from the labels actually present and measure spans while writing."""
    lines = []
    candidates = {f: [] for f in FIELDS}
    explicit = defaultdict(list)
    for line_no, row in enumerate(layout, 1):
        text = ""
        for key in row:
            if text:
                text += joiner
            if key not in slots:
                text += normalize("NFC", key)
                continue
            slot = slots[key]
            before, value, after = slot.pieces()
            text += before
            span = dict(line=line_no, start=len(text), end=len(text) + len(value))
            candidates[slot.field].append(span)
            if slot.label in EXPLICIT[slot.field]:
                explicit[slot.field].append((value, span))
            else:
                check(slot.label in OTHER[slot.field], "Unknown role")
            text += value + after
        lines.append(text)
    answers, evidence = {}, {}
    for field in FIELDS:
        vals = {v for v, span in explicit[field]}
        answers[field] = vals.pop() if len(vals) == 1 else None
        evidence[field] = [span for v, span in explicit[field] if v == answers[field]]
    text = "\n".join(lines)
    key = digest(text.encode())
    ref = dict(id=key, pair=pair, member=member, target=target, kind=kind,
               slice="core" if kind in CORE else kind, answers=answers, evidence=evidence, candidates=candidates)
    return dict(id=key, text=text), ref


def compose(rng, group, target, kind, index):
    """Keep a common layout for both members, except the added duplicate line."""
    slots = {}
    labels = {f: rng.sample(OTHER[f], 2) for f in FIELDS}
    separator = rng.choice((" : ", " ", " — ", "  ", ": ", " – ", " = "))

    def add(key, f, label, edit=""):
        fixed = index % 2 if group in UNIFORM or edit in ("script", "zero") else None
        slots[key] = Slot(f, label, literal(rng, f, fixed, edit == "zero"),
                          rng.choice((separator, separator, separator, " : ", "  ")),
                          rng.choice(("", "", "", "", "", "“”", "[]")))

    add("x", target, rng.choice(EXPLICIT[target]), kind)
    if kind != "repeat":
        add("d", target, labels[target][0])
    neighbors = [f for f in FIELDS if f != target]
    rng.shuffle(neighbors)
    mask = (3, 1, 3, 2, 0, 3, 1, 3)[index % 8]
    directed = group in DIRECTED
    for j, f in enumerate(neighbors):
        if mask & (1 << j):
            add(f, f, rng.choice(EXPLICIT[f]))
        if not mask & (1 << j) or (j == 0 and directed) or rng.randrange(3) == 0:
            add(f + "*", f, labels[f][0])

    sector, *services = SHOPS[group % len(SHOPS)]
    name = HEADS[(group // len(SHOPS) + group % len(SHOPS)) % len(HEADS)]
    title = name + " " + sector
    item = rng.choice(services)
    desc = rng.choice(("বিবরণ: {}", "{} বাবদ", "খাত — {}", "বাবদ: {}", "বিবরণ  {}")).format(item)
    front = rng.choice(([title, desc], [title + " | " + rng.choice(HEADINGS), desc],
                        [title + " — " + desc], [rng.choice(HEADINGS) + " • " + title]))
    layout = [[s] for s in front]
    keys = list(slots)
    rng.shuffle(keys)
    if kind != "repeat":
        # Pop from the right. Counterbalance target position independently within each core edit.
        x, d = keys.index("x"), keys.index("d")
        if (x > d) != (index < CORE.get(kind, 6) // 2):
            keys[x], keys[d] = keys[d], keys[x]
    while keys:
        row = [keys.pop()]
        if keys and slots[keys[-1]].field != slots[row[0]].field and rng.randrange(2):
            row.append(keys.pop())
        layout.append(row)
    if directed:
        k = neighbors[0] + "*"
        p = next(i for i, row in enumerate(layout) if k in row)
        layout.insert(p + rng.randrange(2), [rng.choice(DIRECTIONS).format(slots[k].label)])
    elif rng.randrange(3):
        layout.append([rng.choice(NOTES)])
    joiner = rng.choice(("  |  ", "   ", " • ", "  /  ", "   —   "))
    pair = digest(f"{VERSION}/{group}".encode())
    a = document(pair, "a", target, kind, layout, slots, joiner)
    x = slots["x"]
    if kind == "withdraw":
        slots["x"] = replace(x, label=labels[target][1])
    elif kind == "swap":
        slots["x"] = replace(x, label=slots["d"].label)
        slots["d"] = replace(slots["d"], label=x.label)
    elif kind == "script":
        slots["x"] = replace(x, value=flip(rng, x.value))
    elif kind == "zero":
        slots["x"] = replace(x, value=zero(x.value))
    elif kind == "conflict":
        slots["d"] = replace(slots["d"], label=x.label)
    elif kind == "repeat":
        layout.append(["x"])
    else:
        raise ValueError("Unknown intervention")
    return a, document(pair, "b", target, kind, layout, slots, joiner)


def value(text, span):
    """One-based line, zero-based Unicode code point indices, end exclusive."""
    lines = text.split("\n")
    n, i, j = (span[k] for k in ("line", "start", "end"))
    check(all(type(x) is int for x in (n, i, j)) and 1 <= n <= len(lines)
          and 0 <= i < j <= len(lines[n - 1]), "Out-of-range evidence")
    return lines[n - 1][i:j]


def inspect(item, ref):
    """Independently recover roles from the printed prefix at each proposed location."""
    text = item["text"]
    lines = text.split("\n")
    check(item == dict(id=digest(text.encode()), text=text) and ref["id"] == item["id"], "Identity mismatch")
    check(3 <= len(lines) <= 9 and all(x.strip() == x and 0 < len(x) <= 90 for x in lines)
          and normalize("NFC", text) == text, "Invalid line layout")
    roles = {}
    covered = set()
    for f in FIELDS:
        valid = []
        observed = []
        positive = {normalize("NFC", z) for z in EXPLICIT[f]}
        labels = positive | {normalize("NFC", z) for z in OTHER[f]}
        for span in ref["candidates"][f]:
            s = value(text, span)
            n, start = span["line"], span["start"]
            prefix = lines[n - 1][:start].rstrip(" :—–=“[")
            label = max((w for w in labels if prefix.endswith(w)), key=len, default="")
            check(label and any(c.isdecimal() for c in s), "Invalid printed role")
            observed.append((n, len(prefix) - len(label), label, s))
            if label in positive:
                valid.append((s, span))
            for j in range(start, span["end"]):
                check((n, j) not in covered, "Overlapping candidates")
                covered.add((n, j))
        check(observed and sorted(observed) == observed, "Candidate order")
        choices = {s for s, _ in valid}
        answer = next(iter(choices)) if len(choices) == 1 else None
        evidence = [span for s, span in valid if s == answer]
        check(ref["answers"][f] == answer and ref["evidence"][f] == evidence, "Wrong answer or support")
        roles[f] = observed
    check(all((n, j) in covered for n, row in enumerate(lines, 1)
              for j, c in enumerate(row) if c.isdecimal()), "Unmarked number")
    return roles


def validate_pair(a, b):
    (first, x), (second, y) = a, b
    left, right = inspect(first, x), inspect(second, y)
    target, kind = x["target"], x["kind"]
    check(all(x[k] == y[k] for k in ("pair", "target", "kind", "slice"))
          and (x["member"], y["member"]) == ("a", "b") and target in FIELDS
          and x["slice"] == ("core" if kind in CORE else kind), "Inconsistent pair metadata")
    check(all(x["answers"][f] == y["answers"][f] for f in FIELDS if f != target),
          "Unrelated answer changed")
    u, v = x["answers"][target], y["answers"][target]
    check(u and len(x["evidence"][target]) == 1, "Baseline must have one explicit target")
    old, new = first["text"], second["text"]
    if kind in ("script", "zero"):
        span = x["evidence"][target][0]
        edited = old.split("\n")
        line = edited[span["line"] - 1]
        edited[span["line"] - 1] = line[:span["start"]] + v + line[span["end"]:]
        check("\n".join(edited) == new and len(y["evidence"][target]) == 1, "Edit escaped target")
        if kind == "zero":
            check(v == zero(u), "Wrong leading zero")
        else:
            diff = [(p, q) for p, q in zip(u, v, strict=True) if p != q]
            check(len(diff) == 1 and all(c in LATIN + BN for c in diff[0])
                  and int(diff[0][0]) == int(diff[0][1]), "Wrong script change")
    elif kind == "repeat":
        check(new.split("\n")[:-1] == old.split("\n") and u == v
              and len(y["evidence"][target]) == 2 and len(right[target]) == 2
              and y["evidence"][target][1]["line"] == len(new.split("\n")), "Invalid repeated evidence")
    else:
        src, dst = left[target], right[target]
        check(len(src) == len(dst) == 2 and src[0][0] != src[1][0], "Missing competitor")
        expected = old.split("\n")
        changes = 0
        for (n, p, label, s), (m, q, new_label, t) in zip(src, dst, strict=True):
            check((n, p, s) == (m, q, t), "Label edit moved or changed a value")
            row = expected[n - 1]
            expected[n - 1] = row[:p] + new_label + row[p + len(label):]
            changes += label != new_label
        check("\n".join(expected) == new, "Extra text change")
        labels = [z[2] for z in dst]
        if kind == "swap":
            check(v and v != u and labels == [z[2] for z in reversed(src)], "Incorrect role swap")
        else:
            check(kind in ("withdraw", "conflict") and changes == 1 and v is None
                  and (labels[0] == labels[1]) == (kind == "conflict"), "Incorrect abstention case")


def build():
    schedule = []
    for i, field in enumerate(FIELDS):
        for kind, count in dict(CORE, conflict=5 + (i == 0), repeat=5 + (i == 1)).items():
            schedule.extend((field, kind, j) for j in range(count))
    Random(VERSION).shuffle(schedule)
    rows, used, layouts = [], set(), set()
    for group, (field, kind, index) in enumerate(schedule):
        rng = Random(f"{VERSION}/draw/{group}")
        for _ in range(100):
            pair = compose(rng, group, field, kind, index)
            values = set()
            for item, ref in pair:
                spans = [v for candidates in ref["candidates"].values() for v in candidates]
                literals = Counter(value(item["text"], p) for p in spans)
                if any(item["text"].count(s) != n or n != (2 if ref["member"] == "b" and kind == "repeat"
                       and s == ref["answers"][field] else 1) for s, n in literals.items()):
                    break
                values.update(literals)
            else:
                if values & used:
                    continue
                validate_pair(*pair)
                # Require fresh field layouts after masking all literal values and dropping headers/notes.
                source = pair[0][0]["text"]
                mask = "\n".join(r for r in source.split("\n") if any(c.isdecimal() for c in r))
                for s in sorted(values, key=len, reverse=True):
                    mask = mask.replace(s, "_")
                if mask in layouts:
                    continue
                layouts.add(mask)
                used.update(values)
                rows.extend(pair)
                break
        else:
            raise ValueError("Exhausted collision budget")
    rows.sort(key=lambda sample: sample[0]["id"])
    check(len({sample[0]["id"] for sample in rows}) == len(rows) == 256, "Duplicate document")
    return rows


def artifacts():
    rows = build()
    inputs = b"".join(encode(item) for item, _ in rows)
    refs = b"".join(encode(ref) for _, ref in rows)
    meta = dict(version=VERSION, pairs=len(rows) // 2, documents=len(rows),
                inputs_sha256=digest(inputs), manifest_sha256=digest(refs),
                script_sha256=digest(Path(__file__).read_bytes()), python=sys.version.split()[0],
                intervention_pairs=Counter(r["kind"] for _, r in rows if r["member"] == "a"),
                nonnull=sum(v is not None for _, r in rows for v in r["answers"].values()))
    return {"inputs/manifest.jsonl": inputs, "manifest.jsonl": refs, "summary.json": encode(meta)}


def prepare(root, verify=False):
    """Write only a fresh private stage or re-create and check all existing bytes in memory."""
    check(not root.is_symlink() and not any((p / ".git").exists() for p in root.resolve().parents),
          "Keep this stage private and outside Git")
    files = artifacts()
    if verify:
        check(not (root / "inputs").is_symlink() and {p.name for p in root.iterdir()} ==
              {"inputs", "manifest.jsonl", "summary.json"} and
              {p.name for p in (root / "inputs").iterdir()} == {"manifest.jsonl"}, "Unexpected file")
        for name, data in files.items():
            path = root / name
            check(path.is_file() and not path.is_symlink() and path.read_bytes() == data, "Changed receipt data")
    else:
        root.mkdir(mode=0o700)
        (root / "inputs").mkdir(mode=0o700)
        for name, data in files.items():
            path = root / name
            with path.open("xb") as f:
                path.chmod(0o600)
                f.write(data)
    return digest(files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(prepare(args.directory, args.verify))
