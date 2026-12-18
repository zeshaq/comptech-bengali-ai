"""Joint correctness estimates for emitted horizontal lines and their actual regions.

Only the targets and the subsequent evaluation need references. All features
come from a frozen prediction, including every accepted or rejected cut.
"""
import math
import re

import printed_evidence as ev
from printed_evidence import require


def rectangle(boxes):
    """Tight half-open bounding rectangle, or [] for no observations."""
    if not boxes:
        return []
    x, y, u, v = zip(*boxes)
    return [min(x), min(y), max(u), max(v)]


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def partition(row):
    """Validate original coordinates and bind each gap to the right word or boundary."""
    require(row.keys() == set(ev.IDENTITY) | {"extent", "contrast", "words", "gaps"}
            and re.fullmatch("[a-f0-9]{64}", row["id"]) and row["image_sha256"] == row["id"]
            and row["img"] == row["id"] + ".png", "Unexpected observation identity or fields")
    width, height = row["width"], row["height"]
    require(type(width) is int and type(height) is int and 4 <= width <= 2048 and 4 <= height <= 256
            and type(row["contrast"]) is int and 0 <= row["contrast"] <= 255, "Invalid dimensions")
    words, gaps = row["words"], row["gaps"]
    require(isinstance(words, list) and len(words) <= 256 and isinstance(gaps, list)
            and all(isinstance(g, list) and len(g) == 3 for g in gaps), "Expected ordered gaps and words")
    for w in words:
        require(isinstance(w, dict) and finite(w.get("score")) and 0 <= w["score"] <= 1
                and ev.valid_word(w, width, height), "Invalid word")
    boxes = [w["box"] for w in words]
    require(row["extent"] == rectangle(boxes) and all(type(x) is int for x in row["extent"])
            and all(a[2] < b[0] for a, b in zip(boxes, boxes[1:])), "Unexpected ink extent or order")
    interior = [[] for _ in boxes]
    selected = []
    last = 0
    for a, b, z in gaps:
        i = len(selected)
        require(type(a) is int and type(b) is int and last < a < b < width and finite(z)
                and i < len(words), "Invalid gap")
        if z >= 0:
            require(i + 1 < len(boxes) and boxes[i][2] == a and b == boxes[i + 1][0],
                    "Accepted boundary inconsistent with regions")
            selected.append(z)
        else:
            require(boxes[i][0] < a and b < boxes[i][2], "Rejected gap crosses a word")
            interior[i].append(-z)
        last = b
    require(len(selected) == max(0, len(words) - 1), "Missing accepted cuts")
    return selected, interior


def targets(ref, row):
    """Assign by geometry before comparing raw text. An extra region is always wrong."""
    require(all(ref[k] == row[k] for k in ev.IDENTITY), "Misaligned references")
    gold, words = ref["words"], row["words"]
    match = dict(ev.match(gold, words))
    hits = [j in match and bool(word["text"]) and gold[match[j]]["text"] == word["text"]
            for j, word in enumerate(words)]
    line = (len(words) == len(gold) and all(hits) and all(i == j for i, j in match.items())
            and 2 * ev.iou(rectangle([x["box"] for x in gold]), row["extent"]) >= 1) if words else None
    return hits, line, match


def confidence_terms(p):
    q = min(1 - 1e-12, max(p, 1e-12))
    return dict(p=p, log_p=math.log(q), log_failure=math.log1p(-q))


def ambiguity(margins):
    """Higher near a decision boundary. This is a feature, never a calibrated probability."""
    return math.exp(-min(margins)) if margins else 0.0


def features(row):
    cuts, inside = partition(row)
    words = row["words"]
    if not words:
        return [], None
    _, top, _, bottom = row["extent"]
    height = bottom - top
    shared = dict(contrast=row["contrast"] / 255, line_height=height, regions=len(words))
    records = []
    for i, w in enumerate(words):
        x, y, u, v = w["box"]
        text = w["text"]
        n = len(text)
        bn = any("\u0980" <= ch <= "\u09ff" for ch in text)
        en = any(ch.isascii() and ch.isalpha() for ch in text)
        adjacent = cuts[max(0, i - 1):i + 1]
        records.append(dict(**shared, **confidence_terms(w["score"]), length=n, empty=int(not n),
                            bn=int(bn), latin=int(en), mixed=int(bn and en),
                            digit=int(any(ch.isdecimal() for ch in text)),
                            conjunct=int("্" in text), aspect=(u-x)/(v-y), relative_height=(v-y)/height,
                            relative_width=(u-x)/height/max(1, n), neighboring=ambiguity(adjacent),
                            internal=ambiguity(inside[i]), rejected=len(inside[i])))
    scores = [w["score"] for w in words]
    line = dict(**shared, **confidence_terms(math.prod(scores)), lowest=min(scores),
                worst_cut=ambiguity(cuts), weakest_inside=max(x["internal"] for x in records),
                shortest=min(x["relative_height"] for x in records), gaps=len(row["gaps"]),
                smallest_log_p=min(x["log_p"] for x in records))
    for key in ("length", "empty", "bn", "latin", "mixed", "digit", "conjunct"):
        line[key] = sum(r[key] for r in records)
    return records, line


def fit_head(records, labels):
    """Deterministic full-batch Newton solver, unit L2 penalty, unpenalized intercept."""
    import numpy as np
    require(len(records) == len(labels) > 1 and set(labels) == {False, True}, "Need both target classes")
    names = sorted(records[0])
    require(names and all(sorted(r) == names for r in records), "Changed features")
    x = np.array([[r[k] for k in names] for r in records], dtype=np.float64)
    require(np.isfinite(x).all(), "Nonfinite inputs")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-9] = 1.
    x = np.column_stack([np.ones(len(labels)), (x - mean) / scale])
    y = np.array(labels, dtype=np.float64)
    beta = np.zeros(x.shape[1])
    penalty = np.eye(len(beta))
    penalty[0, 0] = 0

    def loss(coeff):
        z = x @ coeff
        return np.sum(np.logaddexp(0., z) - y*z) + np.sum(coeff[1:]**2)/2

    for iteration in range(80):
        p = np.exp(-np.logaddexp(0., -(x @ beta)))
        grad = x.T @ (p - y) + penalty @ beta
        if np.max(np.abs(grad)) < 1e-6:
            break
        hessian = (x.T * (p * (1 - p))) @ x + penalty
        step = np.linalg.solve(hessian, grad)
        current = loss(beta)
        alpha = 1.
        while loss(beta - alpha * step) > current - 1e-4 * alpha * (grad @ step):
            alpha *= .5
            require(alpha > 1e-10, "Newton step failed")
        beta -= alpha * step
    else:
        raise ValueError("Score model failed to converge")
    require(np.isfinite(beta).all(), "Invalid fitted coefficients")
    return dict(names=names, mean=mean.tolist(), scale=scale.tolist(), weights=beta.tolist(),
                steps=iteration, n=len(labels), correct=sum(labels))


def fit(refs, observations):
    word_x, word_y, line_x, line_y = [], [], [], []
    for ref, row in zip(refs, observations, strict=True):
        word, line = features(row)
        hits, exact, _ = targets(ref, row)
        word_x.extend(word)
        word_y.extend(hits)
        if line is not None:
            line_x.append(line)
            line_y.append(exact)
    return dict(word=fit_head(word_x, word_y), line=fit_head(line_x, line_y))


def estimate(head, record):
    require(sorted(record) == head["names"], "Unknown features")
    intercept, *weights = head["weights"]
    z = intercept + math.fsum(w * (record[k] - m) / s for k, w, m, s in
                              zip(head["names"], weights, head["mean"], head["scale"], strict=True))
    require(math.isfinite(z), "Invalid score")
    exp = math.exp(-abs(z))
    return (1 if z >= 0 else exp) / (1 + exp)


def apply(model, row):
    words, line = features(row)
    return dict(id=row["id"], word_scores=[estimate(model["word"], r) for r in words],
                line_score=estimate(model["line"], line) if line is not None else None)
