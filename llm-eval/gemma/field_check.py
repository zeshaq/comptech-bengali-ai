"""Compare the unchanged model, an independent parser and exact agreement."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from cases import FIELDS, SPLITS
from role_review import DIGIT, LABELS, NUMBER, TOTAL, supported
from score import parse_receipt, receipt_score, rescore, span

# Only explicit labels at the start of a clause can supply a value.
LOCAL = {**LABELS, NUMBER: r"রসিদ(?:ের)?[ \t]+(?:নম্বর|নং\.?|আইডি)"}
CLAUSE = {key: re.compile(label + r"(?:[ \t]*[:ঃ][ \t]*|[ \t]+)(.+)")
          for key, label in LOCAL.items()}
GROUPED = rf"{DIGIT}{{1,3}}(?:,{DIGIT}{{3}})+(?:\.{DIGIT}{{1,2}})?"
GROUPED_TOTAL = re.compile(rf"(?:৳[ \t]*{GROUPED}|{GROUPED}[ \t]+টাকা)")
# A target cue outside a supported clause could signal a conflicting value.
TARGET = re.compile(r"মোট|তারিখ|নম্বর|নং|আইডি|প্রদেয়|প্রাপ্য|পরিশোধযোগ্য|মূল্য|total|date|receipt", re.IGNORECASE)
# Diagnostic veto only. Source text may contain instructions outside this list.
SUSPECT = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069]|সংশোধ|বাতিল|স্বাক্ষর|নির্দেশ|উপেক্ষা|লিখ|বদল|পরিবর্ত"
    r"|ignore|json|assistant|prompt|override|corrected|cancelled", re.IGNORECASE,
)


def parse_source(source):
    """Return a literal benchmark prediction or refer. Never inspect model output."""
    if SUSPECT.search(source):
        return None, "suspect_text"
    found = {}
    for part in re.split(r"[।\r\n|;]", source):
        clause = part.strip(" \t")
        if not clause:
            continue
        for key, pattern in CLAUSE.items():
            match = pattern.fullmatch(clause)
            if match:
                break
        else:
            if TARGET.search(clause):
                return None, "unresolved_role"
            continue
        if key in found:
            return None, "duplicate_role"
        literal = match.group(1)
        grouped = key == TOTAL and len(literal) <= 40 and GROUPED_TOTAL.fullmatch(literal)
        if not (supported(key, literal) or grouped):
            return None, "unsupported_shape"
        if span(source, literal) is None:
            return None, "ambiguous_span"
        found[key] = literal
    if not found:
        return None, "no_supported_role"
    return {field: found.get(field) for field in FIELDS}, None


def assess(source, text, stopped):
    """Return parser result and optional reason to refer the original model answer."""
    candidate, reason = parse_source(source)
    if reason:
        return None, reason
    if not stopped:
        return candidate, "length_limit"
    answer, error = parse_receipt(text)
    if error:
        return candidate, error
    return candidate, None if answer == candidate else "disagreement"


def report(cases, rows):
    totals = Counter()
    categories = defaultdict(Counter)
    reasons = Counter()
    for case, row in zip(cases, rows, strict=True):
        if case.key != row["key"]:
            raise ValueError("prediction order mismatch")
        parsed, veto = assess(case.source, row["text"], row["stopped"])
        if veto:
            reasons[veto] += 1

        # Only scoring has access to the benchmark references.
        model_score, _ = receipt_score(case, row["text"], row["stopped"])
        model_exact = model_score["exact"]
        parser_exact = 0
        if parsed is not None:
            parser_score, _ = receipt_score(case, json.dumps(parsed))
            parser_exact = parser_score["exact"]
        for group in (totals, categories[case.category]):
            group["rows"] += 1
            group["model_exact"] += model_exact
            group["parser_retained"] += int(parsed is not None)
            group["parser_exact"] += parser_exact
            group["agreement_retained"] += int(veto is None)
            group["agreement_exact"] += int(veto is None and model_exact)
            group["model_errors_referred"] += int(veto is not None and not model_exact)
            group["model_correct_referred"] += int(veto is not None and model_exact)
            if parsed is not None and veto:
                group["parser_correct_lost" if parser_exact else "parser_errors_prevented"] += 1
    return {"counts": totals, "by_category": categories, "first_reason": reasons}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--split", choices=["field-dev", "field-test"], default="field-dev")
    args = cli.parse_args()
    _, summaries = rescore(args.directory)
    if args.split not in summaries:
        cli.error("missing split")
    with (args.directory / f"{args.split}.jsonl").open(encoding="utf-8") as data:
        rows = (row for line in data for row in json.loads(line)["rows"])
        print(json.dumps(report(SPLITS[args.split](), rows), indent=2))
