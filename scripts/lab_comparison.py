"""Compare two synthetic LAB-02 aggregate OCR receipts in memory.

See test_lab_comparison.receipt for the schema. A receipt has one measurement
type throughout. Supply separate receipts for simulated and measured runs.
Latency and cost are totals over the panel. Referrals count pages. Extra
words and numeric errors are events (including inventions), so their counts
can exceed the reference population. Deltas are candidate minus baseline.
Missing or null measurements produce null deltas. Model qualification is
registry metadata, never inferred from a comparison.
"""
from datetime import datetime
import math
import re


CONTEXT = ("schema", "source_snapshot", "split", "protocol_revision",
           "scorer_revision", "measurement")
PROVENANCE = ("run_id", "timestamp", "report_id", "issue", "state", "validation")
POPULATIONS = {
    "correct_words": "words",
    "omissions": "words",
    "extra_words": "words",
    "numeric_errors": "numbers",
    "silent_numeric_errors": "numbers",
    "complete_pages": "pages",
    "referrals": "pages",
    "latency_ms": "pages",
    "cost_usd": "pages",
}


def _check_fields(data, fields):
    if type(data) is not dict or data.keys() != set(fields):
        raise ValueError("Missing or unexpected receipt fields")


def _identifier(value):
    if type(value) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}", value):
        raise ValueError("Expected an opaque identifier")


def _check_metrics(totals, metrics):
    _check_fields(totals, ("pages", "words", "numbers"))
    for key, value in totals.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"Expected positive denominator for {key}")
    if totals["numbers"] > totals["words"]:
        raise ValueError("Numeric words exceed reference words")
    if type(metrics) is not dict or metrics.keys() - POPULATIONS.keys():
        raise ValueError("Unexpected metrics")
    for key, value in metrics.items():
        if value is None:
            continue
        if key in ("latency_ms", "cost_usd"):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}")
        elif type(value) is not int or value < 0:
            raise ValueError(f"Invalid count for {key}")

    for first, second, unit in (("correct_words", "omissions", "words"),
                                ("complete_pages", "referrals", "pages")):
        if (metrics.get(first) or 0) + (metrics.get(second) or 0) > totals[unit]:
            raise ValueError(f"Inconsistent {unit} counts")
    errors = metrics.get("numeric_errors")
    silent = metrics.get("silent_numeric_errors")
    if errors is not None and silent is not None and silent > errors:
        raise ValueError("Silent errors exceed numeric errors")


def _validate(data):
    _check_fields(data, CONTEXT + PROVENANCE + ("denominators", "metrics", "model"))
    if type(data["schema"]) is not int or data["schema"] != 1:
        raise ValueError("Unsupported schema")
    if data["state"] != "completed" or data["validation"] != "passed":
        raise ValueError("Expected a completed, validated run")
    if data["measurement"] not in ("measured", "simulated"):
        raise ValueError("Unknown measurement type")
    for key in ("run_id", "report_id", "source_snapshot", "split",
                "protocol_revision", "scorer_revision"):
        _identifier(data[key])
    if type(data["issue"]) is not int or data["issue"] <= 0:
        raise ValueError("Expected a positive issue number")
    stamp = data["timestamp"]
    if type(stamp) is not str or datetime.fromisoformat(stamp).tzinfo is None:
        raise ValueError("Expected a timestamp with timezone")

    model = data["model"]
    _check_fields(model, ("revision", "licence", "native_evidence", "qualification"))
    _identifier(model["revision"])
    _identifier(model["licence"])
    if type(model["native_evidence"]) is not bool:
        raise ValueError("Expected a native evidence flag")
    if model["qualification"] not in ("unknown", "unqualified", "pending", "qualified"):
        raise ValueError("Unknown qualification state")
    _check_metrics(data["denominators"], data["metrics"])


def compare(baseline, candidate):
    """Return a JSON-ready paired report or raise ValueError before scoring."""
    _validate(baseline)
    _validate(candidate)
    if baseline["run_id"] == candidate["run_id"]:
        raise ValueError("Duplicate run_id")
    for key in CONTEXT:
        if baseline[key] != candidate[key]:
            raise ValueError(f"Incompatible {key}")
    totals = baseline["denominators"]
    for unit in totals:
        if totals[unit] != candidate["denominators"][unit]:
            raise ValueError(f"Incompatible denominator for {unit}")

    rows = {}
    for name, unit in POPULATIONS.items():
        left = baseline["metrics"].get(name)
        right = candidate["metrics"].get(name)
        delta = None if left is None or right is None else right - left
        rows[name] = dict(baseline=left, candidate=right, delta=delta,
                          denominator=totals[unit])

    report = {key: baseline[key] for key in CONTEXT}
    report.update(denominators=totals.copy(), metrics=rows, models={})
    for side, data in (("baseline", baseline), ("candidate", candidate)):
        report[side] = {key: data[key] for key in PROVENANCE}
        report["models"][side] = data["model"].copy()
    return report
