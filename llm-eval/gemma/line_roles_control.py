"""CPU-only syntax grounding and a deterministic label-based comparator.

The binder has access to a single unchanged page and the line choices.
It never evaluates label semantics. Only select/explain use the semantic rules.
"""
import re
from unicodedata import normalize

NUMBER, TOTAL, DATE = FIELDS = ("নম্বর", "মোট", "তারিখ")
D = "[০-৯0-9]"
AMOUNT = rf"(?:{D}{{1,3}}(?:,{D}{{3}})+|{D}+)(?:\.{D}{{1,2}})?"
FORM = {
    NUMBER: re.compile(rf"(?:[A-Z]{{1,3}}|[ক-হ]{{1,2}})[/-]{D}{{5,8}}"),
    TOTAL: re.compile(rf"(?:৳ ?{AMOUNT}|{AMOUNT} (?:টাকা|BDT))"),
    DATE: re.compile(rf"(?:{D}{{2}}([/.-]){D}{{2}}\1{D}{{4}}|{D}{{4}}([/.-]){D}{{2}}\2{D}{{2}})"),
}
SEP = re.compile("[:—|=]")
WRAPPERS = {"(": ")", "[": "]", "“": "”", "‘": "’"}


def _lines(text):
    if type(text) is not str or not text.strip():
        raise ValueError("Expected an original text page")
    lines = text.split("\n")
    if len(lines) != 8 or any(not line.strip() or not line.isprintable() for line in lines):
        raise ValueError("Unexpected source line count or encoding")
    return lines


def _parts(text):
    """A typed literal must occupy one side of a single separator."""
    for i, line in enumerate(_lines(text), 1):
        cuts = list(SEP.finditer(line))
        if len(cuts) != 1:
            continue
        k = cuts[0].start()
        left, right = (0,k), (k+1,len(line))
        for (a,b), (l,u) in ((left,right), (right,left)):
            label = line[l:u].strip()
            if not label or any(c.isdecimal() for c in label):
                continue
            while a < b and line[a] == " ":
                a += 1
            while b > a and line[b-1] == " ":
                b -= 1
            if b > a and line[b-1] in "।.,":
                b -= 1
            if b-a >= 2 and WRAPPERS.get(line[a]) == line[b-1]:
                a, b = a+1, b-1
            for field, pattern in FORM.items():
                if pattern.fullmatch(line[a:b]):
                    yield field, dict(line=i, start=a, end=b), label


def scan(text):
    result = {field: [] for field in FIELDS}
    for field, where, _ in _parts(text):
        result[field].append(where)
    return result


def bind(text, answers, *, strict=True):
    """Reject untyped selected lines, or return None for that binding in diagnostic mode."""
    if (type(answers) is not dict or answers.keys() != set(FIELDS) or any(
            v is not None and (type(v) is not int or not 1 <= v <= 8) for v in answers.values())):
        raise ValueError("Expected three one-based line numbers or nulls")
    result = {}
    for field, candidates in scan(text).items():
        chosen = [s for s in candidates if s["line"] == answers[field]]
        if strict and answers[field] is not None and len(chosen) != 1:
            raise ValueError("Line lacks a unique literal of the requested type")
        result[field] = chosen[0] if len(chosen) == 1 else None
    return result


# Deliberately lexical. Rules use the whole visible label. No lookup of generator phrases.
OLD = r"আগের|পুরনো|পুরোনো|পূর্ব|বাতিল|খসড়া|অন্য|নমুনা|আগামী|আনুমানিক|মূল কপি নয়"
DOC = r"রসিদ|রশিদ|রিসিট|রিসিপ্ট|receipt"
ROLE = {
    NUMBER: (r"নম্বর|নং|ক্রমিক|আইডি|পরিচিতি|কোড|serial|id|no\b",
             r"গ্রাহক|ফোন|অর্ডার|চালান|লেনদেন|ক্রয়াদেশ|অনুমোদন|সংযুক্তি|আবেদন"),
    TOTAL: (r"মোট|সর্বমোট|প্রদেয়|পরিশোধযোগ্য|চূড়ান্ত|সাকুল্য|grand total",
            r"কর\b|ভ্যাট|ছাড়|উপমোট|জমা|প্রাপ্ত|পরিশোধিত|অগ্রিম|বাকি|ফেরত|বকেয়া|খুচরা|পণ্য|পরিবহন"),
    DATE: (r"তারিখ|দিন|ইস্যু|জারি|date",
           r"পুন|নকল|মেয়াদ|বিতরণ|প্রদানসীমা|পরিশোধ|সরবরাহ|চালান|অর্ডার|আদেশ|হস্তান্তর|জমা|ফেরত"),
}


def _current(field, label):
    value = normalize("NFC", label).casefold()
    has = lambda pattern: re.search(normalize("NFC", pattern), value) is not None
    include, exclude = ROLE[field]
    return not has(OLD) and not has(exclude) and has(include) and (field == TOTAL or has(DOC))


def explain(text):
    matches = {field: [] for field in FIELDS}
    for field, where, label in _parts(text):
        if _current(field, label):
            matches[field].append(where["line"])
    answers = {k: rows[0] if len(rows) == 1 else None for k, rows in matches.items()}
    reasons = {k: ("no_match", "selected", "multiple")[min(len(rows),2)] for k,rows in matches.items()}
    return answers, reasons


def select(text):
    return explain(text)[0]
