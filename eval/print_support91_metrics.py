"""Study 91. Offline scoring of one fixed OCR stream and sealed review decisions.

labeled(root, groups, pages, observations) returns one 0/1 target per fit
band in input digest order. score(..., decisions) returns only aggregates.
root is the split directory. The caller authenticates the split via load,
verifies the archived models, observations and decision seal, and keeps fit
and dev separate. This module checks the binding, geometry and ranked sets.
It cannot prove when a decision was made or reproduce a fitted risk model.

Each observation has the flat robust_ink.measured schema. Each decision is
{id, accept: {all, confidence, output, visual}, risk: {confidence, output,
visual}}. True means automatic delivery. Risks are Python floats. The
confidence score is a ranking heuristic. Calibration always uses raw issues
before referral, including controls. No label is used to choose a threshold.

Counts and scopes follow study 81. Unique counts each band once. Placed
counts all occurrences, including passed bands on partially referred pages.
The pages table permits credit only when every band passes, including the control.
Field scopes exclude ownerless extras. Band scopes include all outcomes on
that band and can overlap. Paired changes are later minus earlier. Gained
and lost mean a count increased or decreased, even for errors. Rates are
per 100 of each fixed denominator. Burdens can exceed 100. The intervals
condition on frozen assignments, without reranking in bootstrap samples.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import print_review81_metrics as review
else:
    import print_review81_metrics as review


study, metric, check = review.study, review.metric, review.check
PINS = {review: "96d85fbf959c1583b1cdf182e89041cf8c5a14bb6c9c1361ab6e92c9b6631ade", **review.PINS}
GROUPS, REFER, DRAWS, SEED = 512, 1075, 5000, 9101
METHODS = ("all", "confidence", "output", "visual")
RANKED = METHODS[1:]
PAIRS = tuple((b+"-"+a, a, b) for a, b in combinations(METHODS, 2))
RATES = dict(review.RATES,
             failed_fields=("unique", "failed_fields", "fields"),
             extra_claims=("unique", "extra_claims", "fields"),
             correct_words=("unique", "correct_words", "words"),
             correct_bands=("unique", "correct_bands", "bands"),
             unflagged_bands=("unique", "unflagged_bands", "bands"),
             high_wrong_bands=("unique", "high_wrong_bands", "bands"),
             unflagged_pages=("pages", "unflagged_pages", "pages"),
             automatic_page_words=("pages", "correct_words", "words"))


def confidence(words):
    """An empty list looks blank. An emitted empty string always has maximum risk."""
    check(type(words) is list and all(type(w) is dict and type(w.get("text")) is str
          and type(w.get("score")) in (float, int) and 0 <= w["score"] <= 1 for w in words),
          "Invalid OCR confidence")
    return 1.0 - min((w["score"] if w["text"] else 0 for w in words), default=1.0)


def _order(observations):
    check(type(observations) is list and len(observations) == GROUPS*21
          and all(type(row) is dict and type(row.get("id")) is str for row in observations),
          "Expected every observed band")
    ids = [row["id"] for row in observations]
    check(ids == sorted(set(ids)), "Observations must be distinct and in digest order")


def validate(observations, decisions):
    """Replay the sealed ranks using only anonymous observations. No threshold selection."""
    _order(observations)
    check(type(decisions) is list and len(decisions) == len(observations) and 0 < REFER < len(decisions),
          "Expected one decision per observation")
    for obs, row in zip(observations, decisions, strict=True):
        check(type(row) is dict and row.keys() == {"id", "accept", "risk"} and row["id"] == obs["id"]
              and type(row["accept"]) is type(row["risk"]) is dict
              and row["accept"].keys() == set(METHODS) and row["risk"].keys() == set(RANKED)
              and all(type(v) is bool for v in row["accept"].values()) and row["accept"]["all"]
              and all(type(v) is float and 0 <= v <= 1 for v in row["risk"].values())
              and row["risk"]["confidence"] == confidence(obs.get("words")), "Invalid decision or risk")
    result = {}
    for method in RANKED:
        order = sorted(decisions, key=lambda d: (-d["risk"][method], d["id"]))
        check(all(d["accept"][method] is (i >= REFER) for i, d in enumerate(order)),
              "Budget, rank or tie changed")
        cutoff = order[REFER-1]["risk"][method]
        ties = [d for d in order if d["risk"][method] == cutoff]
        result[method] = dict(cutoff=cutoff, tied=len(ties),
                              tied_referred=sum(not d["accept"][method] for d in ties))
    return result


def calibration(targets, risks):
    """Ten equal-width bins. Left edges belong to the bin, including 1 in the last."""
    check(len(targets) == len(risks) > 0 and all(type(y) is int and y in (0, 1) for y in targets)
          and all(type(p) is float and 0 <= p <= 1 for p in risks), "Invalid calibration pairs")
    edges = [i/10 for i in range(1, 10)]
    bins = [[] for _ in range(10)]
    for y, p in zip(targets, risks, strict=True):
        bins[bisect_right(edges, p)].append((y, p))
    report = []
    for j, values in enumerate(bins):
        n, events = len(values), sum(y for y, _ in values)
        report.append(dict(lower=j/10, upper=(j+1)/10, bands=n, issues=events,
                           mean_risk=math.fsum(p for _, p in values)/n if n else None,
                           observed=events/n if n else None))
    brier = math.fsum((p-y)**2 for p, y in zip(risks, targets, strict=True))/len(targets)
    return dict(bands=len(targets), issues=sum(targets), brier=brier, bins=report)


def _evidence(root, ref, item, obs):
    """Consume one authenticated image. Reconstruct foreground and every gap decision."""
    check(type(item) is dict and item.keys() == study.ink.KEYS
          and type(item["width"]) is type(item["height"]) is int
          and obs.keys() == item.keys() | {"extent", "contrast", "gaps", "words"}
          and type(obs["words"]) is list and all(type(w) is dict and type(w.get("box")) is list
              and type(w.get("score")) in (float, int) for w in obs["words"])
          and all(type(ref[k]) is type(obs[k]) is type(v) and obs[k] == ref[k] == v
                  for k, v in item.items()), "Mismatched band or invalid observation")
    pixels = study.ink.load_image(root/"inputs", item)
    line = study.m.robust_ink.RobustLine.observe(pixels)
    gaps = obs["gaps"]
    check(type(obs["contrast"]) is int and obs["contrast"] == int(pixels.max())-int(pixels.min())
          and obs["extent"] == list(line.extent) and all(type(x) is int for x in obs["extent"])
          and type(gaps) is list and len(gaps) == len(line.gaps), "Changed foreground")
    for g, (x, u) in zip(gaps, line.gaps, strict=True):
        check(type(g) is list and len(g) == 3 and type(g[0]) is type(g[1]) is int
              and g[:2] == [x, u] and type(g[2]) in (float, int) and math.isfinite(g[2]),
              "Changed gap or invalid logit")
    # Preserve the study 81 exact decimal threshold and CTC alphabet/budget checks.
    words = study.m.decode(json.dumps(dict(item, words=obs["words"]), allow_nan=False).encode(), item)
    cuts = {(x, u) for x, u, logit in gaps if logit >= 0}
    check(cuts == set(study.m.partition(line, [w["box"] for w in words])), "Cuts disagree with boxes")
    config = dict(ref, dimensions=pixels.shape[::-1], ruled=ref["paper"] == "rule")
    bg, _ = study.panel.old.canvas(config, ref["kind"])
    shape = metric.geometry(ref, words, pixels != np.asarray(bg), line.gaps, cuts)
    reading = metric.reading(ref, words, shape)
    raw, fields = review.band(ref, words, shape, reading)
    high = all(w["text"] and w["score"] >= study.m.HIGH for w in words)
    raw.update(high_bands=int(high), high_wrong_bands=int(high and raw["unflagged_bands"]))
    return pixels.tobytes(), shape, reading, raw, fields


def _movement(left, right, cut):
    if cut == "fields":
        c = Counter()
        keys = ("correct_fields", "failed_fields", "referred_fields", *review.FAILURES)
    else:
        c = review.transitions(left, right, cut)
        keys = ("high_wrong_bands", "unflagged_pages" if cut == "pages" else "unflagged_bands")
    for k in keys:
        change = right[k]-left[k]
        c[k+"_gained"] = max(0, change)
        c[k+"_lost"] = max(0, -change)
    return c


def _table():
    return dict(unique=Counter(), placed=Counter(), pages=Counter(),
                bands_by=defaultdict(Counter), fields_by=defaultdict(Counter), pages_by=defaultdict(Counter))


class Tables:
    original = review.Tables.original

    def __init__(self):
        self.baseline = dict(geometry=defaultdict(Counter), readings=defaultdict(Counter))
        self.methods = {m: _table() for m in METHODS}
        self.paired = {name: _table() for name, _, _ in PAIRS}

    def add(self, group, raw, passed, cut, scopes, copies=1):
        scopes = tuple(scopes)
        by = {"unique": "bands_by", "fields": "fields_by", "pages": "pages_by"}[cut]

        def record(table, counts, totals=None):
            for scope in scopes:
                table[by][scope].update(counts)
            if cut != "fields":
                for level, c in review.expand(cut, copies, counts):
                    table[level].update(c)
                    if totals is not None:
                        totals[level].update(c)

        values = {m: review.automatic(raw, passed[m]) for m in METHODS}
        for m, c in values.items():
            record(self.methods[m], c, group[m])
        for name, a, b in PAIRS:
            record(self.paired[name], _movement(values[a], values[b], cut))


def _group(root, key, rows, pages, observations, decisions, targets, tables):
    refs, pixels, bands, flags = {}, {}, {}, {}
    totals = {m: {cut: Counter() for cut in review.CUTS} for m in METHODS}
    check(len(rows) == 21, "Incomplete source group")
    for j, ref, item in rows:
        i = ref["id"]
        check(ref["group"] == key and i not in refs and type(j) is int and 0 <= j < len(targets)
              and targets[j] is None, "Repeated or unbound reference")
        refs[i] = ref
        pixels[i], shape, reading, raw, fields = _evidence(root, ref, item, observations[j])
        bands[i] = raw
        targets[j] = raw["unflagged_bands"]
        tables.original(metric.line_scopes(ref), shape[0], reading[0])
        for idx, term in enumerate(shape[1]):
            tables.original(metric.word_scopes(ref, idx), term, reading[1][idx])
        if decisions is not None:
            flags[i] = decisions[j]["accept"]
            tables.add(totals, raw, flags[i], "unique", review.band_scopes(ref, fields),
                       copies=16 if ref["blank"] else 4)
            for idx, c in fields.items():
                tables.add(totals, c, flags[i], "fields", review.field_scopes(ref, idx))
    for page, ids in metric.page_ids(pages, refs, pixels):
        raw, scopes = review.page_counts(refs, ids, bands, tables, page)
        if decisions is not None:
            raw["high_wrong_bands"] = sum(bands[i]["high_wrong_bands"] for i in ids)
            passed = {m: all(flags[i][m] for i in ids) for m in METHODS}
            tables.add(totals, raw, passed, "pages", scopes)
    if decisions is not None:
        return [[*(totals[m][cut][num] for m in METHODS), totals["all"][cut][den]]
                for cut, num, den in RATES.values()]


def _measure(root, groups, pages, observations, decisions):
    check(all(study.ink.digest(Path(mod.__file__)) == pin for mod, pin in PINS.items()), "Changed scoring code")
    check(len(groups) == GROUPS and groups.keys() == pages.keys(), "Incomplete group or page roster")
    targets, tables = [None]*len(observations), Tables()
    data = {k: _group(Path(root), k, groups[k], pages[k], observations, decisions, targets, tables)
            for k in sorted(groups)}
    g = tables.baseline["geometry"]
    check(None not in targets and g["unique"]["bands"] == GROUPS*21 and g["unique"]["spaces"] == GROUPS*64
          and g["unique"]["gold"] == GROUPS*84
          and tables.baseline["readings"]["unique"]["digit_words"] == GROUPS*12
          and g["unique"]["candidates"] == sum(len(obs["gaps"]) for obs in observations)
          and g["ordinary"]["bands"] == g["pages"]["pages"] == GROUPS*16
          and g["target"]["pairs"] == g["target"]["singles"] == GROUPS*2
          and g["ordinary/numeric"]["gold"] == g["role/code"]["gold"] == GROUPS*6
          and g["negative/rule"]["bands"] == g["negative/plain"]["bands"] == GROUPS//2
          and all(g["role/"+r]["gold"] == GROUPS*2 for r in ("number", "price", "stock")),
          "Changed source design or missing labels")
    return targets, tables, data


def labeled(root, groups, pages, observations):
    """Fit targets in anonymous manifest order. Never call on development observations."""
    _order(observations)
    return _measure(root, groups, pages, observations, None)[0]


def estimate(groups):
    """One shared matrix of paired group draws. Pool counts before each division."""
    data = np.asarray([groups[key] for key in sorted(groups)], dtype=np.int64)
    n = len(data)
    check(data.shape == (n, len(RATES), len(METHODS)+1) and n and (data >= 0).all(),
          "Invalid group totals")
    indices = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, (DRAWS, n))
    weights = np.array([np.bincount(row, minlength=n) for row in indices])
    sampled = (weights @ data.reshape(n, -1)).reshape(DRAWS, *data.shape[1:])
    check((sampled[:, :, -1] > 0).all(), "No references in a resample")
    estimates = {}
    for name, a, b in PAIRS:
        left, right = METHODS.index(a), METHODS.index(b)
        rates = 100*(sampled[:, :, right]-sampled[:, :, left])/sampled[:, :, -1]
        limits = np.percentile(rates, [2.5, 97.5], axis=0, method="linear")
        result = estimates[name] = {}
        for i, key in enumerate(RATES):
            base = data[:, i, left]
            after = data[:, i, right]
            changes = after-base
            den, delta = int(data[:, i, -1].sum()), int(changes.sum())
            result[key] = dict(n=den, before=int(base.sum()), after=int(after.sum()), delta=delta,
                               delta_pp=100*delta/den, interval_pp=limits[:, i].tolist(),
                               up=int((changes > 0).sum()), down=int((changes < 0).sum()),
                               tied=int((changes == 0).sum()))
    return estimates


def gates(contrast):
    """Only the prespecified Visual minus Output comparison controls further study."""
    tests = dict(upper_below_zero=contrast["unflagged"]["interval_pp"][1] < 0,
                 correct_fields=contrast["correct_fields"]["delta"] >= 0,
                 correct_words=contrast["correct_words"]["delta"] >= 0,
                 correct_pages=contrast["correct_pages"]["delta"] >= 0,
                 failed_fields=contrast["failed_fields"]["delta"] <= 0,
                 extra_claims=contrast["extra_claims"]["delta"] <= 0,
                 high_wrong_bands=contrast["high_wrong_bands"]["delta"] <= 0)
    return dict(**tests, advance=all(tests.values()))


def _balance(c):
    check(c["passed"]+c["referred"] == c["bands"]+c["pages"]
          and c["fields"] == c["correct_fields"]+c["failed_fields"]+c["referred_fields"]
          and c["unflagged"] == c["failed_fields"]+c["extra_claims"]
          and c["words"] == c["ordinary_words"]+c["fields"]
          and c["correct_words"]+c["referred_words"] <= c["words"]
          and c["isolated_correct_words"] <= c["correct_words_strict_fields"] <= c["correct_words"]
          and c["words"] == c["referred_words"]+c["correct_words_strict_fields"]
              + c["wrong_ordinary"]+c["failed_fields"], "Lost automatic outcome")
    if "bands" in c:
        check(c["passed"] == c["positive_passed"]+c["controls_passed"]
              and c["extra_claims"] == c["extra_unmatched"]+c["extra_nonnumeric"]
              and c["ordinary_words"] == c["correct_ordinary"]+c["wrong_ordinary"]+c["referred_ordinary_words"]
              and c["high_wrong_bands"] <= c["high_bands"] <= c["passed"]
              and c["high_wrong_bands"] <= c["unflagged_bands"] <= min(c["passed"], c["unflagged"])
              and c["correct_bands"]+c["unflagged_bands"] <= c["passed"]
              and c["failed_fields"] == sum(c[k] for k in review.FAILURES), "Band outcome drift")
    else:
        check(c["passed"] == c["correct_pages"]+c["wrong_pages"]
              and c["unflagged_pages"] <= c["wrong_pages"], "Page outcome drift")


def _compare(moves, left, right):
    if "passed" in left:
        check(moves["passed_both"]+moves["passed_lost"] == left["passed"]
              and moves["referred_both"]+moves["passed_gained"] == left["referred"],
              "Changed decision pairing")
    for field in moves:
        if field.endswith("_gained"):
            key = field.removesuffix("_gained")
            check(moves[field]-moves[key+"_lost"] == right[key]-left[key], "Paired count drift")


def reconcile(tables, estimates):
    """Check fixed references, placement weights, denominator preservation and movements."""
    methods = tables.methods
    g, r = tables.baseline["geometry"], tables.baseline["readings"]
    baseline = methods["all"]
    for cut in ("unique", "placed"):
        c = baseline[cut]
        check(c["words"] == g[cut]["gold"] == r[cut]["gold"] == c["located"]+c["missed"]
              and c["fields"] == r[cut]["digit_words"] and c["correct_words"] == r[cut]["correct"]
              and c["isolated_correct_words"] == r[cut]["isolated_correct"]
              and c["emitted"] == c["located"]+c["extras"]
              and c["located"] == c["correct_words"]+r[cut]["wrong_matched"]
              and all(c[k] == g[cut][k] for k in ("partition_exact", "located", "extras", "missed", "emitted")),
              "Baseline disagreement")
    check(baseline["pages"]["partition_exact"] == g["pages"]["exact"]
          and baseline["pages"]["complete"] == r["pages"]["exact"], "Baseline page disagreement")
    for method, result in methods.items():
        u, p, pages = (result[cut] for cut in review.CUTS)
        check(u["positive"] == GROUPS*20 and u["bands"] == GROUPS*21 and u["controls"] == GROUPS
              and u["fields"] == GROUPS*12 and u["words"] == GROUPS*84
              and u["referred"] == (0 if method == "all" else REFER)
              and p["bands"] == GROUPS*96 and pages["pages"] == GROUPS*16
              and p["words"] == pages["words"] == 4*u["words"]
              and p["fields"] == pages["fields"] == 4*u["fields"]
              and all(p[k] >= pages[k] for k in ("correct_fields", "failed_fields", "extra_claims",
                                                 "high_wrong_bands", "correct_words")), "Incomplete comparison")
        for c in (u, p, pages, *result["bands_by"].values(), *result["pages_by"].values()):
            _balance(c)
        fields = result["fields_by"]
        for c in fields.values():
            check(c["failed_fields"] == sum(c[k] for k in review.FAILURES)
                  and c["fields"] == c["correct_fields"]+c["failed_fields"]+c["referred_fields"],
                  "Field outcome drift")
        for names in (("leading/yes", "leading/no"), ("script/ascii", "script/bengali", "script/mixed"),
                      ("role/number", "role/price", "role/stock", "role/code")):
            for k in ("fields", "correct_fields", "failed_fields", "referred_fields"):
                check(sum(fields.get(name, Counter())[k] for name in names) == u[k], "Missing field stratum")
    for name, a, b in PAIRS:
        left, right, moves = methods[a], methods[b], tables.paired[name]
        for cut in review.CUTS:
            _compare(moves[cut], left[cut], right[cut])
        for by in ("bands_by", "fields_by", "pages_by"):
            check(moves[by].keys() == left[by].keys() == right[by].keys(), "Lost paired stratum")
            for key, c in moves[by].items():
                _compare(c, left[by][key], right[by][key])
        for k, (cut, num, den) in RATES.items():
            e = estimates[name][k]
            check(e["n"] == left[cut][den] == right[cut][den] and e["before"] == left[cut][num]
                  and e["after"] == right[cut][num] and e["delta"] == e["after"]-e["before"]
                  and e["up"]+e["down"]+e["tied"] == GROUPS, "Unpaired bootstrap counts")


def score(root, groups, pages, observations, decisions):
    """Score frozen dev decisions. Caller must authenticate blind receipts before opening labels."""
    ranking = validate(observations, decisions)
    targets, tables, data = _measure(root, groups, pages, observations, decisions)
    estimates = estimate(data)
    reconcile(tables, estimates)
    check(sum(targets) == tables.methods["all"]["unique"]["unflagged_bands"], "Changed risk targets")
    for result in tables.methods.values():
        result["rates"] = {k: 100*result[cut][num]/result[cut][den] for k, (cut, num, den) in RATES.items()}
    reliability = {m: calibration(targets, [d["risk"][m] for d in decisions]) for m in RANKED}
    primary = estimates["visual-output"]
    return dict(sources=len(groups), budget=REFER, ranking=ranking, calibration=reliability,
                baseline=tables.baseline, methods=tables.methods, paired=tables.paired, estimates=estimates,
                primary=dict(comparison="visual-output", **primary["unflagged"]), gates=gates(primary),
                bootstrap=dict(draws=DRAWS, seed=SEED, method="PCG64", percentile="linear"))
