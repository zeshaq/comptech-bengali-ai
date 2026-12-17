"""Offline whole-receipt abstention for a small, explicit text layout."""

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from cases import FIELDS, SPLITS
from score import parse_receipt, receipt_score, rescore, span

# A clause must stand alone. Unparsed text, including unrelated labels and
# instructions, causes referral even when the model returned a correct answer.
NUMBER, TOTAL, ISSUED = FIELDS
DIGIT = r"[0-9০-৯]"
IDENTIFIER = r"[a-zA-Zঅ-হ0-9০-৯]+(?:[-/][a-zA-Zঅ-হ0-9০-৯]+)*"
AMOUNT = rf"{DIGIT}+(?:\.{DIGIT}{{1,2}})?"
MONTHS = "জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর".split()
DATE = rf"{DIGIT}{{1,2}}(?:([-/]){DIGIT}{{1,2}}\1|[ \t]+(?:{'|'.join(MONTHS)})[ \t]+){DIGIT}{{4}}"
LABELS = {
    NUMBER: r"রসিদ[ \t]+(?:নম্বর|নং)",
    TOTAL: r"(?:সর্ব)?মোট",
    ISSUED: r"(?:রসিদের[ \t]+|(?:রসিদ[ \t]+)?ইস্যুর[ \t]+)?তারিখ",
}
VALUES = {NUMBER: IDENTIFIER, TOTAL: rf"(?:৳[ \t]*{AMOUNT}|{AMOUNT}[ \t]+টাকা)", ISSUED: DATE}


def supported(field, literal):
    if len(literal) > 40 or not re.fullmatch(VALUES[field], literal) or not re.search(DIGIT, literal):
        return False
    if field == ISSUED:
        day, month, year = re.split(r"[-/ \t]+", literal)
        try:
            month_number = MONTHS.index(month) + 1 if month in MONTHS else int(month)
            date(int(year), month_number, int(day))
        except ValueError:
            return False
    return True


def review_reason(source, text, stopped):
    """Return None to keep the original response, otherwise a reason for referral."""
    if not stopped:
        return "length_limit"
    answer, error = parse_receipt(text)
    if error:
        return error
    if all(value is None for value in answer.values()):
        return "empty"
    for value in answer.values():
        if value is not None and span(source, value) is None:
            return "ambiguous_or_unsupported"

    seen = set()
    for part in re.split(r"[।\r\n]", source):
        clause = part.strip(" \t")
        if not clause:
            continue
        for field, label in LABELS.items():
            match = re.match(label + r"(?:[ \t]*:[ \t]*|[ \t]+)", clause)
            if match:
                break
        else:
            return "unrecognized_clause"
        if field in seen:
            return "duplicate_role"
        seen.add(field)
        literal = clause[match.end():]
        if not supported(field, literal):
            return "unsupported_shape"
        if literal != answer[field]:
            return "role_value_mismatch"
    if any(answer[key] is not None and key not in seen for key in FIELDS):
        return "unmatched_role"
    return None


def report(cases, rows):
    counts = Counter()
    categories = defaultdict(Counter)
    reasons = Counter()
    for case, row in zip(cases, rows, strict=True):
        if case.key != row["key"]:
            raise ValueError("prediction order mismatch")
        reason = review_reason(case.source, row["text"], row["stopped"])
        if reason:
            reasons[reason] += 1
        # References are used only to measure the decision already made.
        score, _ = receipt_score(case, row["text"], row["stopped"])
        outcome = ("referred" if reason else "retained") + ("_exact" if score["exact"] else "_error")
        for group in (counts, categories[case.category]):
            group["rows"] += 1
            group["baseline_exact"] += score["exact"]
            group[outcome] += 1
    return {"counts": counts, "by_category": categories, "first_reason": reasons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=["dev", "role-test"], default="dev")
    args = parser.parse_args()
    _, summaries = rescore(args.directory)
    if args.split not in summaries:
        parser.error("missing split")
    with (args.directory / f"{args.split}.jsonl").open(encoding="utf-8") as stream:
        rows = (row for line in stream for row in json.loads(line)["rows"])
        print(json.dumps(report(SPLITS[args.split](), rows), indent=2))
