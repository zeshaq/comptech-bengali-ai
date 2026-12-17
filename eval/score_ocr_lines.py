#!/usr/bin/env python3
"""Score complete bench_ocr runs on one render_ocr_lines manifest. Print only aggregates."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from gcer import levenshtein_ops, norm, seg


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def load_run(directory, manifest):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    rows = read_rows(directory / "predictions.jsonl")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if summary["input_sha256"] != digest:
        raise ValueError("Wrong input manifest or image hashes")
    if not manifest or len(manifest) != summary["n"] or len({r["id"] for r in manifest}) != len(manifest):
        raise ValueError("Missing or duplicate reference items")
    for expected, row in zip(manifest, rows, strict=True):
        if any(expected[k] != row[k] for k in expected):
            raise ValueError("Changed input record or order")
        if row["engine"] != summary["repo"] or row["revision"] != summary["revision"]:
            raise ValueError("Inconsistent model")
        if row["hyp"] != row["raw_hyp"].strip():
            raise ValueError("Inconsistent decoding")
    if (sum(r["truncated"] for r in rows) != summary["truncated"]
            or sum(not r["hyp"] for r in rows) != summary["empty"]
            or sum(r["tokens"] for r in rows) != summary["tokens"]):
        raise ValueError("Prediction totals disagree with the run summary")
    return summary, rows


def measure(row):
    ref, hyp = norm(row["ref"]), norm(row["hyp"])
    counts = Counter(n=1, empty=int(not hyp), truncated=int(row["truncated"]))
    if not ref:
        if row["split"] != "negative":
            raise ValueError("Unexpected empty reference")
        counts.update(nonempty=int(bool(hyp)), alphanumeric=int(any(c.isalnum() for c in hyp)))
        return counts
    if row["split"] == "negative":
        raise ValueError("Text-free control with text")
    counts["exact"] = int(ref == hyp)
    for unit, x, y in [("cp", ref, hyp), ("g", seg(ref), seg(hyp)), ("w", ref.split(), hyp.split())]:
        counts[unit + "_err"] = levenshtein_ops(x, y)[0]
        counts[unit + "_ref"] = len(x)
    # Ignore separators only for this diagnostic. Bengali and Latin digits stay distinct.
    digits = "".join(c for c in ref if c.isdecimal())
    actual = "".join(c for c in hyp if c.isdecimal())
    # Convert each digit separately so a dropped leading zero still counts.
    changed_values = [int(c) for c in digits] != [int(c) for c in actual]
    counts.update(digit_lines=int(bool(digits)), digit_changes=int(bool(digits) and digits != actual),
                  digit_value_changes=int(bool(digits) and changed_values),
                  invented_digits=int(not digits and bool(actual)))
    return counts


def score(rows, baseline=None):
    groups = defaultdict(Counter)
    if baseline is None:
        baseline = rows
    for row, control in zip(rows, baseline, strict=True):
        if row["id"] != control["id"] or row["image_sha256"] != control["image_sha256"]:
            raise ValueError("Unpaired controls")
        counts = measure(row)
        counts.update(changed_raw=int(row["raw_hyp"] != control["raw_hyp"]),
                      changed_normalized=int(norm(row["hyp"]) != norm(control["hyp"])))
        for group in ("all", row["language"], row["condition"]):
            groups[group].update(counts)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Directory with the original rendered manifest")
    parser.add_argument("runs", nargs="+", type=Path, help="List the singleton reference run first")
    args = parser.parse_args()
    manifest = read_rows(args.input / "manifest.jsonl")
    baseline = settings = None
    for run in args.runs:
        summary, rows = load_run(run, manifest)
        current = tuple(summary[key] for key in ("prompt", "decode", "dtype", "input_sha256", "script_sha256"))
        if settings is not None and current != settings:
            parser.error("Incompatible inputs, runner or generation settings")
        settings = current
        print(json.dumps(dict(repo=summary["repo"], revision=summary["revision"],
                              batch_size=summary["batch_size"], metrics=score(rows, baseline))))
        if baseline is None:
            baseline = rows


if __name__ == "__main__":
    main()
