"""Confidence-free CPU geometry accounting for handwritten line detection.

measure(refs, boxes) takes two nonempty, aligned lists. Each reference is
exactly {width, height, folder_group, boxes} from the fit geometry ledger,
with a nonempty list of distinct rectangles and a zero-based group in [0, 126].
The prediction for each page is a list of ordered rectangles, possibly
empty. Supply [left, top, right, bottom] integer pixel edges in the original
unrotated frame, half-open, with no scores or text. Do not clip detections
here. Duplicate detections are separate outputs.

Return {iou50: stats, iou75: stats} using independent one-to-one matches.
Counts pool pages. Precision, recall, F1 and mean matched IoU are fractions
in [0, 1], or None for an empty denominator. A complete page has every
reference matched and no extras. An ordered page is complete with the same
order as the supplied annotations. Count inversions among matched pairs
even on incomplete pages. No record identifiers are returned.

stats["breakdown"] contains full statistics for portrait (including square)
and landscape pages. It also contains reference-only recall and mean IoU
for close vs isolated lines and edge vs interior lines. A close line has
another center less than 16 rows away after vertical projection to 768.
An edge line touches any image edge. Use the original page assignment for
all slices. Unmatched detections have no reference-defined stratum.
"""
from fractions import Fraction
from itertools import combinations
from math import fsum

if __package__:
    from .pilot_geometry import _assign
else:
    from pilot_geometry import _assign


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _rectangles(items, width, height):
    _require(type(items) in (list, tuple), "Expected an ordered list of line rectangles")
    result = []
    for rect in items:
        _require(type(rect) in (list, tuple) and len(rect) == 4 and all(type(v) is int for v in rect),
                 "Expected four integer pixel edges")
        l, t, r, b = rect
        _require(0 <= l < r <= width and 0 <= t < b <= height, "Invalid original line rectangle")
        result.append((l, t, r, b, (r-l)*(b-t)))
    return result


def _graphs(gold, predicted, width, height):
    """Exact intersection and union. Allocate rational weights only for eligible pairs."""
    _require(type(width) is type(height) is int and min(width, height) > 0, "Invalid page size")
    actual = _rectangles(gold, width, height)
    outputs = _rectangles(predicted, width, height)
    half, three_quarters = {}, {}
    for j, (x, y, u, v, area) in enumerate(outputs):
        for i, (l, t, r, b, other) in enumerate(actual):
            if v <= t or b <= y or u <= l or r <= x:
                continue
            intersection = (min(u, r)-max(x, l)) * (min(v, b)-max(y, t))
            union = area + other - intersection
            if 2*intersection >= union:
                value = Fraction(intersection, union)
                half.setdefault(j, {})[i] = value
                if 4*intersection >= 3*union:
                    three_quarters.setdefault(j, {})[i] = value
    return half, three_quarters


def match(gold, predicted, width, height, threshold=50):
    """Sorted tuple of zero-based (prediction, reference) pairs, without scores.

    Choose maximum cardinality, then maximum exact total IoU, then the
    lexicographically earliest sorted pairs. threshold is 50 or 75 (integer,
    inclusive). Both sides may be empty. The indices always address the
    supplied rectangle order. No transcription or confidence participates.
    """
    _require(type(threshold) is int and threshold in (50, 75), "Expected threshold 50 or 75")
    graphs = _graphs(gold, predicted, width, height)
    return _assign(graphs[0 if threshold == 50 else 1])


def _strata(rectangles, width, height):
    centers = sorted((t+b, i) for i, (_, t, _, b) in enumerate(rectangles))
    close = set()
    for (a, i), (b, j) in zip(centers, centers[1:]):
        if (b-a)*768 < 2*height*16:
            close.update((i, j))
    edge = {i for i, (l, t, r, b) in enumerate(rectangles)
            if l == 0 or t == 0 or r == width or b == height}
    all_refs = set(range(len(rectangles)))
    return dict(close=close, isolated=all_refs-close, edge=edge, interior=all_refs-edge)


def _collect(groups, orientation, strata, graph, n, m):
    pairs = _assign(graph)
    scores = {i: float(graph[j][i]) for j, i in pairs}
    hits = len(pairs)
    order = [i for _, i in pairs]  # reference ordinals in prediction order
    inversions = sum(i > k for i, k in combinations(order, 2))
    complete = n == m == hits
    row = dict(references=n, predictions=m, tp=hits, iou_sum=fsum(scores.values()),
               complete_pages=int(complete), ordered_pages=int(complete and not inversions),
               order_pairs=hits*(hits-1)//2, inversions=inversions)
    groups["all"].append(row)
    groups[orientation].append(row)
    for key, indices in strata.items():
        matched = indices.intersection(scores)
        groups[key].append(dict(references=len(indices), tp=len(matched),
                                iou_sum=fsum(scores[i] for i in matched)))


def _summary(rows, *, references_only=False):
    n = sum(r["references"] for r in rows)
    hit = sum(r["tp"] for r in rows)
    total = fsum(r["iou_sum"] for r in rows)
    out = dict(references=n, tp=hit, fn=n-hit, recall=hit/n if n else None,
               iou_sum=total, mean_iou=total/hit if hit else None)
    if not references_only:
        m = sum(r["predictions"] for r in rows)
        out.update(pages=len(rows), predictions=m, fp=m-hit, precision=hit/m if m else None,
                   f1=2*hit/(n+m) if n+m else None)
        for key in ("complete_pages", "ordered_pages", "order_pairs", "inversions"):
            out[key] = sum(r[key] for r in rows)
    return out


def measure(refs, boxes):
    """Return aggregate geometry statistics. See module docstring for the schema."""
    _require(type(refs) in (list, tuple) and refs and type(boxes) in (list, tuple)
             and len(refs) == len(boxes), "Expected one prediction list per reference page")
    axes = ("portrait", "landscape")
    slices = ("close", "isolated", "edge", "interior")
    table = {k: {s: [] for s in ("all", *axes, *slices)} for k in ("iou50", "iou75")}
    for page, predicted in zip(refs, boxes, strict=True):
        _require(type(page) is dict and page.keys() == {"width", "height", "folder_group", "boxes"}
                 and type(page["folder_group"]) is int and 0 <= page["folder_group"] < 127,
                 "Invalid reference record")
        width, height, gold = page["width"], page["height"], page["boxes"]
        graphs = _graphs(gold, predicted, width, height)
        _require(gold and len(set(map(tuple, gold))) == len(gold), "Empty or repeated reference rectangle")
        orientation = "landscape" if width > height else "portrait"
        strata = _strata(gold, width, height)
        for groups, graph in zip(table.values(), graphs, strict=True):
            _collect(groups, orientation, strata, graph, len(gold), len(predicted))
    result = {}
    for key, groups in table.items():
        result[key] = _summary(groups["all"])
        result[key]["breakdown"] = {k: _summary(groups[k], references_only=k in slices)
                                    for k in (*axes, *slices)}
    return result
