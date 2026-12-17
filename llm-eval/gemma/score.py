"""Dependency-free, fail-closed receipt scorer and separate lexical diagnostics."""

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from cases import FIELDS, SPLITS

SCORER = "receipts-1"


def reject_constant(value):
    raise ValueError("non-standard JSON constant")


def unique_object(items):
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("duplicate JSON key")
    return obj


def span(source, value):
    """Half-open Python code point offsets. A repeated quote cannot identify a region."""
    start = source.find(value)
    if start < 0 or source.find(value, start + 1) >= 0:
        return None
    return [start, start + len(value)]


def receipt_score(case, text, stopped=True):
    result = Counter(rows=1, present=sum(v is not None for v in case.reference),
                     absent=case.reference.count(None))
    try:
        answer = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        result["invalid_json"] = 1
        return result, {}
    result["json"] = 1
    if not (isinstance(answer, dict) and set(answer) == set(FIELDS)
            and all(v is None or isinstance(v, str) and v.strip() for v in answer.values())):
        result["invalid_schema"] = 1
        return result, {}

    result["schema"] = 1
    evidence = {}
    for field, expected in zip(FIELDS, case.reference, strict=True):
        value = answer[field]
        location = None if value is None else span(case.source, value)
        evidence[field] = {"reading": value, "span": location}
        if value is not None and location is None:
            result["unsupported_or_ambiguous"] += 1
        if expected is None:
            result["correct_null" if value is None else "false_fill"] += 1
        elif value is None:
            result["missing_value"] += 1
        elif value == expected and location:
            result["exact_value"] += 1
        else:
            result["wrong_value"] += 1
    result["grounded"] = int(not result["unsupported_or_ambiguous"])
    result["exact"] = int(stopped and result["exact_value"] + result["correct_null"] == len(FIELDS))
    return result, evidence


def terms(pattern):
    return re.compile(r"(?<![\u0980-\u09FF])(?:" + pattern + r")(?![\u0980-\u09FF])")


# Conservative descriptive pairs, independent of factual correctness. Quoting a word
# can count as a hit. Do not label any response wrong based on this lexicon alone.
BD = terms(r"পানি(?:র|তে|কে)?|গোসল(?:ের|ে)?|পিপাসা|তৃষ্ণা|খালা(?:র|কে)?|চাচি(?:র|কে)?|ফুফু(?:র|কে)?|মরিচ|লবণ")
ALTERNATE = terms(r"জল(?:ের|ে|কে)?|স্নান(?:ের|ে)?|তেষ্টা|মাসি(?:মা)?(?:র|কে)?|কাকিমা(?:র|কে)?|পিসি(?:র|কে)?|লঙ্কা|নুন")


def wording_score(text):
    return Counter(rows=1, bd_hit=int(bool(BD.search(text))),
                   alternate_hit=int(bool(ALTERNATE.search(text))), blank=int(not text.strip()))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def case_fingerprint(cases):
    return fingerprint([{
        "key": c.key, "category": c.category, "prompt": c.prompt,
        "source": c.source, "reference": c.reference,
    } for c in cases])


def summarize(split, batches, evidence_file=None):
    """Score every case exactly once in fixed order. Incomplete runs never qualify."""
    cases = SPLITS[split]()
    stats = Counter()
    groups = defaultdict(Counter)
    durations = []
    rows = []
    for batch in batches:
        if not math.isfinite(batch["seconds"]) or batch["seconds"] <= 0 or not batch["rows"]:
            raise ValueError("invalid batch timing or empty batch")
        durations.append(batch["seconds"])
        rows.extend(batch["rows"])
    if [row["key"] for row in rows] != [case.key for case in cases]:
        raise ValueError("missing, duplicated or out-of-order predictions")
    for case, row in zip(cases, rows):
        if not isinstance(row["stopped"], bool) or type(row["tokens"]) is not int or row["tokens"] <= 0:
            raise ValueError("invalid generation metadata")
        stats["tokens"] += row["tokens"]
        stats["length_limited"] += int(not row["stopped"])
        if split == "wording":
            result = wording_score(row["text"])
        else:
            result, evidence = receipt_score(case, row["text"], row["stopped"])
            if evidence_file is not None:
                record = {"key": case.key, "source": case.source, "fields": evidence, "counts": result}
                print(json.dumps(record, ensure_ascii=True), file=evidence_file)
        stats.update(result)
        groups[case.category].update(result)
    seconds = sum(durations)
    return {
        "counts": stats, "by_category": groups,
        "seconds": seconds, "batches": len(durations),
        "median_batch_seconds": statistics.median(durations),
        "p95_batch_seconds": sorted(durations)[math.ceil(0.95 * len(durations)) - 1],
        "generated_tokens_per_second": stats["tokens"] / seconds,
        "requests_per_second": len(cases) / seconds,
    }


def rescore(directory):
    manifest = json.loads((directory / "settings.json").read_text("utf-8"))
    completed = json.loads((directory / "summary.json").read_text("utf-8"))
    if manifest["scorer"] != SCORER:
        raise ValueError("scorer version mismatch")
    if not (manifest["splits"] and completed.get("ended")
            and completed["splits"].keys() == manifest["splits"].keys()):
        raise ValueError("run is incomplete")
    summaries = {}
    for split, hashes in manifest["splits"].items():
        cases = SPLITS[split]()
        if hashes["cases"] != case_fingerprint(cases):
            raise ValueError("evaluation split has changed")
        with (directory / f"{split}.jsonl").open(encoding="utf-8") as stream:
            batches = [json.loads(line) for line in stream]
        size = manifest["batch_size"]
        sizes = [min(size, len(cases) - i) for i in range(0, len(cases), size)]
        if [len(b["rows"]) for b in batches] != sizes:
            raise ValueError("batch boundaries differ from run settings")
        summaries[split] = summarize(split, batches)
        if summaries[split] != completed["splits"][split]:
            raise ValueError("recomputed scores differ from recorded summary")
    return manifest, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-score runs and check prompt/decoding parity")
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    comparison = None
    for directory in args.directories:
        manifest, summaries = rescore(directory)
        settings = (manifest["splits"], manifest["decoding"], manifest["batch_size"])
        if comparison is not None and settings != comparison:
            parser.error("different inputs, tokenization, decoding or batch size")
        comparison = settings
        print(directory, json.dumps(summaries, indent=2))
