"""Post hoc error attribution for the sealed role45 run. Read-only and aggregate-only.

Run python3 -B role_spans.py LAB on the scoring workstation. Count only valid,
stopped, incorrect non-null fields. Each original error remains an error.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from unicodedata import category

from receipt_run import digest, require
import role_metrics
import role_study as study

SCORE = "8dc04811463b5b2e27498579e5d65ee6ba6e0709146d7d9f2cdefcabc9c2ef7b"


def pinned(path, expected):
    raw = study.read(path)
    require(digest(raw) == expected, "Changed role study artifact")
    return raw


def relation(ref, key, value, line, start):
    """One verbatim hit. Require a complete annotated candidate of the requested field type."""
    spans = [s for s in ref["candidates"][key] if s["line"] == line
             and start <= s["start"] and s["end"] <= start + len(value)]
    if not spans:
        return "no_candidate"
    if len(spans) > 1:
        return "multiple_candidates"
    span = spans[0]
    role = "expected" if span in ref["evidence"][key] else "competing"
    extra = value[:span["start"]-start] + value[span["end"]-start:]
    if not extra:
        return role + "_exact"
    if all(c.isspace() or category(c).startswith("P") for c in extra):
        return role + "_punctuation_or_space"
    return role + "_other"


def classify(text, ref, key, value, cited=None):
    """Search within original lines. Repeated hits can agree on a category without a unique location."""
    hits = []
    for number, source in enumerate(text.split("\n"), 1):
        if cited is not None and number != cited:
            continue
        for match in re.finditer("(?=" + re.escape(value) + ")", source):
            hits.append(relation(ref, key, value, number, match.start()))
    if not hits:
        return "unlocated", False
    return (hits[0] if len(set(hits)) == 1 else "ambiguous"), len(hits) > 1


def summarize(docs, refs, mode, rows, official):
    names = ("expected_exact", "expected_punctuation_or_space", "expected_other",
             "competing_exact", "competing_punctuation_or_space", "competing_other",
             "no_candidate", "multiple_candidates", "unlocated", "ambiguous", "multiple_hits")
    counts = {cut: {state: Counter(dict.fromkeys(names, 0)) for state in ("present", "absent")}
              for cut in ("all", "core")}
    for doc, ref, row in zip(docs, refs, rows, strict=True):
        require(doc["id"] == ref["id"], "Unaligned reference")
        result, lines, error = role_metrics.parse(mode, row["text"])
        if error or not row["stopped"]:
            continue
        for key, actual in result.items():
            expected = ref["answers"][key]
            if actual is None or actual == expected:
                continue
            group = "absent" if expected is None else "present"
            bucket, repeated = classify(doc["text"], ref, key, actual, lines.get(key))
            for cut in (("all", "core") if ref["slice"] == "core" else ("all",)):
                counter = counts[cut][group]
                counter[bucket] += 1
                counter["multiple_hits"] += int(repeated)
    for cut, fields in counts.items():
        original = official["all" if cut == "all" else "slice/core"]
        for state, source in (("present", "wrong_value"), ("absent", "false_fill")):
            values = fields[state]
            # Multiple hits flag an overlapping subset. Each field contributes to exactly one category.
            n = values.total() - values["multiple_hits"]
            require(n == original.get(source, 0), "Original error count mismatch")
            values["errors"] = n
    return counts


def analyze(root):
    """Bind source, references and answers to the recorded score. No inference or prompt generation."""
    stage, runs = root / "role45", root / "text45"
    for path in (stage, stage / "inputs", runs):
        study.private(path)
    report = study.strict(pinned(root / "scores/role45.json", SCORE))
    lock = study.strict(pinned(runs / "lock.json", report["lock"]))
    for name, pin in {**lock["sources"], **lock["scorer"]}.items():
        pinned(Path(__file__).with_name(name), pin)
    summary = study.strict(pinned(stage / "summary.json", report["stage"]))
    require(report["stage"] == lock["data"] and summary["inputs_sha256"] == lock["inputs"],
            "Wrong reference lock")
    docs = list(map(study.strict, pinned(stage / "inputs/manifest.jsonl", lock["inputs"]).splitlines()))
    refs = list(map(study.strict, pinned(stage / "manifest.jsonl", summary["manifest_sha256"]).splitlines()))
    results = {}
    for model, runtime in report["runtime"].items():
        folder = runs / model
        study.private(folder)
        run = study.strict(pinned(folder / "summary.json", runtime["summary_sha256"]))
        require(run["checkpoint"] == model and run["answers_sha256"] == runtime["answers_sha256"]
                and run["inputs_sha256"] == lock["inputs"], "Wrong sealed run")
        rows = list(map(study.strict, pinned(folder / "answers.jsonl", run["answers_sha256"]).splitlines()))
        views, _ = study.split(rows, run["prompt_tokens"], run["batch_seconds"])
        for mode, group in views.items():
            name = model + "/" + mode
            results[name] = summarize(docs, refs, mode, group, report["results"][name])
    return dict(official_sha256=SCORE, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    print(json.dumps(analyze(parser.parse_args().lab), allow_nan=False, sort_keys=True))
