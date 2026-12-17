"""Invent paired receipts from new words and numbers. Never open historical case collections."""
from collections import Counter
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from itertools import product
from pathlib import Path
import random
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "llm-eval/gemma"), str(ROOT / "finetune/printed_words")]
import cases
from vocabulary import ALPHABET

FIELDS = cases.FIELDS
KINDS = ("value", "role", "distractor", "absent")
STYLES = ("sans-regular", "serif-regular", "sans-bold", "serif-bold")
CASES = "422bd81ab06ad992b02fae08b36bcf2347117eda39399bbc3902ecba93e7b593"
EXTRACT = "2a153768a5eca57b6042b92c5c67075c396af805f289d55941cd78328614f5e7"
INVENTORY = "3ac4b406bd44d10b8338b91e3b27dcc5646d726fc66af3b9654304ab0cf38cd7"

# A role edit keeps the literal value and replaces just one printed word.
TARGET = (
    ("receipt_number", ("রসিদ নম্বর", "রসিদের নম্বর", "রসিদ নং", "রসিদের নং")),
    ("grand_total", ("সর্বমোট", "মোট", "সর্বমোট টাকা", "মোট টাকা")),
    ("issue_date", ("রসিদ ইস্যুর তারিখ", "রসিদের তারিখ", "রসিদ প্রদানের তারিখ", "রসিদের ইস্যু তারিখ")),
)
OTHER = (
    ("membership", ("সদস্য নম্বর", "সদস্যের নম্বর", "সদস্য নং", "সদস্যের নং")),
    ("deposit", ("জামানত", "জামানত", "অগ্রিম টাকা", "অগ্রিম টাকা")),
    ("coupon_date", ("কুপন ইস্যুর তারিখ", "কুপনের তারিখ", "কুপন প্রদানের তারিখ", "কুপনের ইস্যু তারিখ")),
)
DISTRACTORS = (
    (("order", "অর্ডার নম্বর"), ("reference", "রেফারেন্স নম্বর")),
    (("notebook_price", "খাতার একক মূল্য"), ("pen_price", "কলমের একক মূল্য")),
    (("ink_expiry", "কালির মেয়াদ শেষের তারিখ"), ("glue_expiry", "আঠার মেয়াদ শেষের তারিখ")),
)
NAMES = "বনছায়া মুক্তডানা জোনাকি মেঘপথ ছায়াবন চাঁদতারা ময়ূরপঙ্খী রূপছটা বালুচর কলতান শিশিরবিন্দু নীলতরী"
SHOPS = "বিপণি বাজার স্টোর বিতান"
NUMERALS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def contract():
    require(digest(Path(cases.__file__).read_bytes()) == CASES and digest(cases.EXTRACT.encode()) == EXTRACT
            and digest(ALPHABET.encode()) == INVENTORY, "changed receipt prompt, roles or recognizer inventory")


@dataclass(frozen=True)
class Line:
    role: str
    prefix: str
    value: str | None = None
    field: str | None = None

    @property
    def text(self):
        text = self.prefix if self.value is None else self.prefix + " " + self.value
        return unicodedata.normalize("NFC", text)


def annotate(identity, kind, lines, duplicate):
    labels = [row.text for row in lines]
    source = "\n".join(labels)
    require(len(set(labels)) == len(labels) == 8 and not set(source) - set(ALPHABET + "\n"),
            "repeated, missing or unsupported receipt line")
    reference = dict.fromkeys(FIELDS)
    roles, offset = [], 0
    for item, label in zip(lines, labels, strict=True):
        first = stop = start = end = None
        if item.value is not None:
            first, stop = len(item.prefix.split()), len(label.split())
            end = offset + len(label)
            start = end - len(item.value)
            require(source[start:end] == item.value == " ".join(label.split()[first:stop]),
                    "value does not cover complete words")
        if item.field is not None:
            require(reference[item.field] is None and item.value, "repeated or empty target")
            reference[item.field] = item.value
        roles.append(dict(role=item.role, field=item.field, first=first, stop=stop, start=start, end=end))
        offset += len(label) + 1
    # The exact original helper requires one source occurrence of each non-null answer.
    case = cases.receipt(identity, kind, source, *(reference[key] for key in FIELDS))
    counts = Counter(row.value for row in lines if row.value)
    require(case.prompt == cases.EXTRACT + source
            and sorted(counts.values()) == ([1] * 5 + [2] if duplicate else [1] * 7)
            and all(source.count(value) == count for value, count in counts.items()),
            "unexpected prompt or duplicate values")
    return dict(id=identity, source=source, reference=reference, roles=roles), labels


def inventory(rng):
    """Choose independent value families before assigning A/B edits. All dates are valid."""
    numbers = rng.sample(range(1000, 10000), 144)
    prices = rng.sample(range(1300, 4800), 48) + rng.sample(range(12, 129), 96)
    # Each ordinary date has a partner differing only in the final day digit.
    slots = list(product(range(1, 13), (1, 3, 5, 7, 10, 12, 14, 16, 20, 22, 24, 26)))
    dates = [(rng.randrange(2023, 2027), *slot) for slot in rng.sample(slots, 48)]
    dates += [(rng.randrange(2027, 2030), *slot) for slot in rng.sample(slots, 96)]
    return numbers, prices, dates


def literal(values, index, field, variant, bn, changed):
    numbers, prices, dates = values
    n = int(changed)
    if field == 0:
        text = f"{numbers[index]:0{5 + variant % 2}d}{(index * 7 + 3 + n) % 10}"
    elif field == 1:
        whole = format(prices[index], "," if variant % 2 else "d")
        amount = f"{whole}.{(index * 3 + n) % 10}0"
        text = ("৳" + amount, amount + " টাকা", "BDT " + amount, "Tk " + amount)[variant]
    else:
        year, month, day = dates[index]
        text = date(year, month, day + n).strftime(("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d.%m.%Y")[variant])
    return text.translate(NUMERALS) if bn else text


def pairs():
    """A pair keeps script, style, label order and seven full lines fixed."""
    contract()
    rng = random.Random(121730)
    values = inventory(rng)
    headings = list(product(NAMES.split(), SHOPS.split()))
    rng.shuffle(headings)
    design = list(product(range(3), range(4), range(4)))
    rng.shuffle(design)
    for index, (focus, k, style) in enumerate(design):
        pair = f"rp{index + 1:02d}"
        kind = KINDS[k]
        extra = (focus + 1 + style % 2) % 3
        duplicate = (focus + k // 2 + style // 2) % 2 == 0
        bn = ((k + style) % 2, (k + style + style // 2) % 2, (focus + k + style // 2) % 2)
        forms = [(style + k + focus + i) % 4 for i in range(3)]
        labels = [(style + 3 * k + 2 * focus + i) % 4 for i in range(3)]
        # Move the focal edit through all seven positions equally to within one pair.
        changing = focus if kind in ("value", "role") else focus + 3
        order = [j for j in range(7) if j != changing]
        rng.shuffle(order)
        order.insert(index * 5 % 7, changing)
        records = []
        for member in ("A", "B"):
            lines = []
            for field in range(3):
                missing = field == focus and (kind == "absent" or (kind == "role" and member == "B"))
                role, names = (OTHER if missing else TARGET)[field]
                change = field == focus and kind == "value" and member == "B"
                value = literal(values, index, field, forms[field], bn[field], change)
                lines.append(Line(role, names[labels[field]] + ":", value, None if missing else FIELDS[field]))
            for field in (*range(3), extra):
                second = len(lines) == 6
                source = index + (96 if second and not duplicate else 48)
                change = field == focus and kind in ("distractor", "absent") and member == "B"
                value = literal(values, source, field, forms[field], bn[field], change)
                role, prefix = DISTRACTORS[field][int(second)]
                lines.append(Line(role, prefix + ":", value))
            heading = Line("heading", " ".join((*headings[index], "বিক্রয়", "রসিদ")))
            ordered = [heading, *(lines[j] for j in order)]
            row, texts = annotate(pair + "-" + member, kind, ordered, duplicate)
            row.update(pair=pair, member=member, kind=kind, focus=FIELDS[focus],
                       style=STYLES[style], duplicate=duplicate)
            records.append((row, texts))
        (a, left), (b, right) = records
        changes = [(i, j) for i, (x, y) in enumerate(zip(left, right, strict=True))
                   for j, (s, t) in enumerate(zip(x.split(), y.split(), strict=True)) if s != t]
        require(len(changes) == 1 and changes[0][0] == 1 + order.index(changing), "not a single focal edit")
        i, j = changes[0]
        if kind != "role":
            delta = [(x, y) for x, y in zip(left[i], right[i], strict=True) if x != y]
            require(len(delta) == 1 and all(c.isdecimal() for c in delta[0]), "expected exactly one digit edit")
        differences = {f for f in FIELDS if a["reference"][f] != b["reference"][f]}
        require(differences == ({FIELDS[focus]} if kind in ("value", "role") else set()), "wrong field contrast")
        for row, _ in records:
            row.update(changed_line=i, changed_word=j)
        yield records
