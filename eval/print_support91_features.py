"""Risk features and fixed-budget review using only OCR and optional independent numeric evidence."""
import math
from pathlib import Path
import sys
from unicodedata import category

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"finetune"/"printed_words"))
sys.path.insert(0, str(HERE))
import line_confidence as line
import support91_data as data
from ink import require, runs


BASE = ("contrast", "line_height", "regions", "p", "log_p", "log_failure", "lowest", "worst_cut",
        "weakest_inside", "shortest", "gaps", "smallest_log_p", "length", "empty", "bn", "latin",
        "mixed", "digit", "conjunct")
ARMS = ("confidence", "output", "visual")
BUDGET = 1075


def output(row):
    """Validate geometry and retain exactly the original line terms for nonempty readings."""
    records, features = line.features(row)
    if features is None:
        features = dict.fromkeys(BASE, 0.)
        features["contrast"] = row["contrast"] / 255
    require(features.keys() == set(BASE), "Changed line features")
    selected = [i for i, r in enumerate(records) if r["digit"]]
    numeric = [records[i] for i in selected]
    words = row["words"]
    texts = [words[i]["text"] for i in selected]
    digits = [ch for text in texts for ch in text if ch.isdecimal()]
    cuts, interior = line.partition(row)
    margins = [z for i, z in enumerate(cuts) if i in selected or i+1 in selected]
    rejected = [z for i in selected for z in interior[i]]
    scores = [r["p"] for r in numeric]
    aspects = [r["aspect"] for r in numeric]
    widths = [words[i]["box"][2]-words[i]["box"][0] for i in selected]
    logits = [z for _, _, z in row["gaps"]]
    lengths = [sum(c.isdecimal() for c in text) for text in texts]
    bn = any("০" <= c <= "৯" for c in digits)
    latin = any("0" <= c <= "9" for c in digits)
    return dict(**features, no_words=int(not words), no_numbers=int(not selected),
                decimals=len(digits), shortest_number=min(lengths, default=0),
                longest_number=max(lengths, default=0), digit_fraction=len(digits)/max(features["length"], 1),
                numeric_coverage=sum(widths)/row["width"], smallest_aspect=min(aspects, default=0),
                largest_aspect=max(aspects, default=0), highest=max((r["p"] for r in records), default=0),
                numeric_low=min(scores, default=0), numeric_high=max(scores, default=0),
                numeric_failure=-math.fsum(r["log_p"] for r in numeric),
                gap_low=min(logits, default=0), gap_high=max(logits, default=0),
                near_cut=min(margins, default=0), inside_gap=min(rejected, default=0),
                cut_ambiguity=line.ambiguity(margins), gap_ambiguity=line.ambiguity(rejected),
                internal_gaps=len(rejected), bn_digits=int(bn), ascii_digits=int(latin),
                mixed_digits=int(bn and latin), initial_zero=sum(t[0] in "0০" for t in texts),
                letter_code=sum(any(c.isalpha() for c in t) for t in texts),
                punctuation=sum(any(category(c).startswith("P") for c in t) for t in texts),
                point=sum("." in t for t in texts), comma=sum("," in t for t in texts))


def visual(row, maps):
    """Add full-band evidence. Coordinates are bin indices and all occupied spans are inclusive."""
    require(maps.shape == (3, 512) and np.isfinite(maps).all() and 0 <= maps.min() <= maps.max() <= 1,
            "Invalid detector output")
    maps = maps.astype(np.float64)
    mask, n = data.targets(row["words"], row["width"])
    observed = list(data.spans(row["words"], row["width"]))
    signals = {}
    for i, name in enumerate(("area", "start", "end")):
        evidence = maps[i]
        emitted = mask[i].astype(bool)
        # Each edge is allowed two bins of localization slack for the proximity terms only.
        near = emitted if not i else np.convolve(mask[i], np.ones(5), "same") > 0
        outside = evidence[~near]
        inside = 1 - evidence[emitted]
        active = evidence >= .5
        regions = runs(active)
        mass = evidence.sum()
        # Edge mass can fall short of the emitted count even if two edges landed in one bin.
        values = dict(mass=mass, peak=evidence.max(), count=len(regions),
                      excess=mass - (n if i else emitted.sum()),
                      discrepancy=np.abs(evidence-mask[i]).sum(),
                      outside=outside.sum(), missed_peak=outside.max(initial=0.),
                      missing=inside.sum(), unsupported=inside.max(initial=0.),
                      ambiguous=(evidence*(1-evidence)).sum(),
                      unmatched=sum(not near[a:b].any() for a, b in regions))
        if i:
            peaks = [evidence[max(0, k-2):k+3].max() for k in np.flatnonzero(emitted)]
            values.update(weakest=min(peaks, default=0.), absent=sum(v < .5 for v in peaks))
        else:
            ratios = [evidence[a:b+1].mean() for a, b in observed]
            values.update(weakest=min(ratios, default=0.), absent=sum(v < .5 for v in ratios),
                          any_split=sum(sum(a <= d-1 and c <= b for c, d in regions) > 1
                                        for a, b in observed),
                          any_merge=sum(sum(a <= d-1 and c <= b for a, b in observed) > 1
                                        for c, d in regions))
        signals.update({name+"_"+k: float(v) for k, v in values.items()})
    return signals


def features(observations, maps):
    ids = [r["id"] for r in observations]
    require(ids == sorted(set(ids)), "Expected distinct observations in digest order")
    basic, combined = [], []
    for row, evidence in zip(observations, maps, strict=True):
        original = output(row)
        basic.append(original)
        combined.append({**original, **visual(row, evidence)})
    return {"output": basic, "visual": combined}


def fit(observations, maps, targets):
    require(len(targets) == len(observations) and all(type(t) in (bool, int) and t in (0, 1)
            for t in targets), "Invalid issue targets")
    heads = {}
    for key, values in features(observations, maps).items():
        model = line.fit_head(values, targets)
        model["issues"] = model.pop("correct")
        heads[key] = model
    return heads


def rank(observations, maps, heads, budget=BUDGET):
    require(type(budget) is int and 0 < budget < len(observations)
            and heads.keys() == {"output", "visual"}, "Wrong budget or trained heads")
    inputs = features(observations, maps)
    decisions = []
    for i, obs in enumerate(observations):
        risk = {"confidence": 1.0-min((w["score"] if w["text"] else 0.
                                     for w in obs["words"]), default=1.)}
        for name in ("output", "visual"):
            risk[name] = float(line.estimate(heads[name], inputs[name][i]))
        decisions.append(dict(id=obs["id"], accept=dict(all=True), risk=risk))
    for arm in ARMS:
        for position, row in enumerate(sorted(decisions, key=lambda d: (-d["risk"][arm], d["id"]))):
            row["accept"][arm] = position >= budget
    return decisions
