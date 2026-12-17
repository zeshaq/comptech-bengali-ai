"""Aggregate greedy token diagnostics on verified development pairs only.

Call metrics(rows, kind) after token_runs.load_pair verifies the two runs
and their frozen manifest. No text, identifiers or token traces are returned.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum
from typing import NamedTuple

import field_contrast
from gcer import norm
from hw_score import hn

CONTRAST = "5bebc480038a1d5eda78a09e0d7ba50b7fe58a9859c7cbaffcd624701c6cce1c"
THRESHOLDS = (0.50, 0.90, 0.99)
LENGTHS = ((1, 1), (2, 16), (17, 64), (65, 256))


class Line(NamedTuple):
    exact: bool
    empty: bool
    capped: bool
    tokens: int
    mean: float
    minimum: float
    first_eos: float
    digit_line: bool
    changed: bool
    value_changed: bool
    invented: bool


def _line(row, ref, normalize, *, blank=False):
    probs, first = row["token_probs"], row["first_eos"]
    n, capped = row["tokens"], row["truncated"]
    if (type(n) is not int or not 1 <= n <= 256 or type(capped) is not bool
            or (capped and n != 256) or not isinstance(probs, list) or len(probs) != n
            or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in [first, *probs])
            or min(probs) <= 0 or first > probs[0]
            or (n == 1 and (first != probs[0] or row["hyp"] != ""))):
        raise ValueError("invalid greedy trace")
    if not isinstance(ref, str) or not isinstance(row["hyp"], str):
        raise ValueError("missing OCR text")
    ref, hyp = normalize(ref), normalize(row["hyp"])
    if blank != (not ref):
        raise ValueError("unexpected empty reference or mislabeled blank")
    # Compare decimal sequences in order, including any leading zeros.
    expected, actual = (tuple(c for c in s if c.isdecimal()) for s in (ref, hyp))
    changed = bool(expected) and expected != actual
    return Line(not capped and ref == hyp, not hyp, capped, n, fsum(probs) / n,
                min(probs), first, bool(expected), changed,
                changed and list(map(int, expected)) != list(map(int, actual)),
                not expected and bool(actual))


def _auroc(pairs):
    """Positive-vs-negative rank probability, giving equal scores half credit."""
    positive, negative = [], []
    for score, label in pairs:
        (positive if label else negative).append(score)
    if not positive or not negative:
        return None
    negative.sort()
    twice = sum(bisect_left(negative, p) + bisect_right(negative, p) for p in positive)
    return twice / (2 * len(positive) * len(negative))


def _counts(lines):
    n = len(lines)
    exact = sum(r.exact for r in lines)
    changes = sum(r.changed for r in lines)
    values = sum(r.value_changed for r in lines)
    return dict(n=n, exact=exact, wrong=n - exact,
                wrong_nonempty=sum(not r.exact and not r.empty for r in lines),
                empty=sum(r.empty for r in lines), eos_only=sum(r.tokens == 1 for r in lines),
                caps=sum(r.capped for r in lines), digit_lines=sum(r.digit_line for r in lines),
                digit_changes=changes, script_only=changes - values, digit_value_changes=values,
                invented_digits=sum(r.invented for r in lines))


def _summary(lines):
    n = len(lines)
    thresholds = {}
    for p in THRESHOLDS:
        kept = _counts([r for r in lines if r.minimum >= p])
        thresholds[f"{p:.2f}"] = dict(**kept, coverage=kept["n"] / n if n else None,
                                      risk=kept["wrong"] / kept["n"] if kept["n"] else None)
    return dict(**_counts(lines), thresholds=thresholds,
                avg_mean=fsum(r.mean for r in lines) / n if n else None,
                avg_min=fsum(r.minimum for r in lines) / n if n else None,
                auroc_mean=_auroc((r.mean, r.exact) for r in lines),
                auroc_min=_auroc((r.minimum, r.exact) for r in lines))


def _by_length(lines):
    buckets = {f"{a}-{b}": _summary([r for r in lines if a <= r.tokens <= b])
               for a, b in LENGTHS}
    return dict(**_summary(lines), length=buckets)


def _stop(positive, blank):
    """Class 1 means the source is blank, regardless of the answer."""
    scored = [(r.first_eos, label) for label, rows in ((1, blank), (0, positive)) for r in rows]
    tp = sum(r.first_eos >= 0.50 for r in blank)
    fp = sum(r.first_eos >= 0.50 for r in positive)
    return dict(n=len(scored), auroc=_auroc(scored),
                brier=fsum((p - y) ** 2 for p, y in scored) / len(scored),
                tp=tp, fn=len(blank) - tp, fp=fp, tn=len(positive) - fp)


def _contrast(rows):
    cases = field_contrast.build()
    serialized = "".join(json.dumps(item) + "\n" for item, _, _ in cases)
    if sha256(serialized.encode()).hexdigest() != CONTRAST:
        raise ValueError("changed contrast render")
    pairs = defaultdict(dict)
    for row, (item, _, (background, value, mode)) in zip(rows, cases, strict=True):
        group = pairs[background, value]
        if ("ref" in row or any(row.get(k) != v for k, v in item.items())
                or mode not in field_contrast.MODES or mode in group):
            raise ValueError("unpaired contrast inputs")
        blank = mode == "blank"
        group[mode] = _line(row, "" if blank else value, norm, blank=blank)
    groups = list(pairs.values())
    if len(groups) != 48 or any(set(g) != set(field_contrast.MODES) for g in groups):
        raise ValueError("incomplete contrast groups")
    blanks = [g["blank"] for g in groups]
    positives, modes = [], {}
    for mode in ("normal", "faint", "small"):
        subset = [g[mode] for g in groups]
        positives.extend(subset)
        modes[mode] = dict(**_summary(subset), stop=_stop(subset, blanks),
                           exact_and_blank_rejected=sum(g[mode].exact and g["blank"].exact for g in groups),
                           lost_exact=sum(g["normal"].exact and not g[mode].exact for g in groups),
                           lost_to_empty=sum(g["normal"].exact and g[mode].empty for g in groups))
    paired = dict(n=len(groups), all_four_correct=sum(all(r.exact for r in g.values()) for g in groups))
    return dict(positive=_by_length(positives), blank=_by_length(blanks), modes=modes, paired=paired,
                stop=_stop(positives, blanks))


def metrics(rows, kind):
    """Score a single paired run on print, bn, bps or contrast. Ratios are fractions."""
    rows = list(rows)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate records")
    if kind == "contrast":
        return dict(kind=kind, **_contrast(rows))
    if kind not in ("print", "bn", "bps"):
        raise ValueError("unknown development kind")
    normalize = norm if kind == "print" else hn
    lines = [_line(r, r["ref"], normalize) for r in rows]
    return dict(kind=kind, positive=_by_length(lines), stop=_stop(lines, []))
