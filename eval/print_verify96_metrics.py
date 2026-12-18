"""Paired agreement with a second whole-field reader, retaining incorrect matches and refusals."""
from collections import Counter, defaultdict
from decimal import Decimal
import math

import numpy as np

if __package__:
    from . import reader_amount94_metrics as prev
else:
    import reader_amount94_metrics as prev

old, ev, check = prev.old, prev.ev, prev.check
ARMS = ("marks", "joint")
TAGS = tuple(f"{a}-{s}" for a in ARMS for s in old.SEEDS)
METHODS = ("tight", "pad", "learned")
REASONS = ("unsupported", "empty", "disagree")
SYMBOLS = "0123456789০১২৩৪৫৬৭৮৯.,৳"
CHECKERS = (9601, 9602)
DRAWS, RNG = 5000, 9601


def validate(row, item):
    """Replay the decision from the two unedited outputs before reference access."""
    texts, logits = row["texts"], row["logits"]
    check(row.keys() == {*item, "texts", "logits", "offer", "reason"}
          and all(type(row[k]) is type(v) and row[k] == v for k, v in item.items())
          and type(texts) is type(logits) is list and len(texts) == len(logits) == 2
          and all(type(t) is str and len(t) <= 128 and set(t) <= set(SYMBOLS)
                  and len(t)+sum(a == b for a, b in zip(t, t[1:])) <= 128 for t in texts)
          and all(type(z) is float and math.isfinite(z) and abs(z) <= np.finfo(np.float32).max
                  and float(np.float32(z)) == z for z in logits), "Invalid raw checker output")
    cause = ("unsupported" if any(z <= 0 for z in logits) else
             "empty" if "" in texts else "disagree" if texts[0] != texts[1] else None)
    check(row["reason"] == cause and row["offer"] == (None if cause else texts[0]), "Changed offer")


def individual(ref, text, logit):
    positive = ref["view"] in old.SINGLE
    exact = positive and text == ref["words"][0]["text"]
    return Counter(n=1, nonempty=int(bool(text)), eligible=int(logit > 0), exact=int(exact),
                   eligible_exact=int(logit > 0 and exact), outside_eligible=int(not positive and logit > 0))


def proposal(ref, boxes, row):
    value, cause = row["offer"], row["reason"]
    positive = ref["view"] in old.SINGLE
    correct = bool(positive and value and value == ref["words"][0]["text"])
    both = bool(row["texts"][0]) and row["texts"][0] == row["texts"][1]
    totals = Counter(n=1, token=int(bool(value)), outside=int(not positive and bool(value)),
                     exact=int(correct), located_exact=int(correct and prev.positioned(boxes, ref)),
                     raw_agree=int(both), raw_agree_withheld=int(both and not value),
                     wrong=int(positive and bool(value) and not correct))
    totals.update({k: int(k == cause) for k in REASONS})
    check(sum(totals[k] for k in REASONS)+totals["token"] == 1, "Missing outcome")
    return totals


def paired(groups, n=1536):
    """Resample complete sources. Every cell is a paired binary difference on the same OCR reading."""
    check(len(groups) == n and all(len(v) == 6 for v in groups.values()), "Incomplete Marks pairs")
    data = np.array([groups[g] for g in sorted(groups)], dtype=np.int64)
    check(data.shape == (n, 6, 2) and data.min() >= 0 and data.max() <= 1, "Invalid comparisons")
    diff = data[:, :, 1]-data[:, :, 0]
    net = diff.sum(axis=1)
    draws = np.empty(DRAWS, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(RNG))
    for start in range(0, DRAWS, 100):
        samples = rng.integers(n, size=(min(100, DRAWS-start), n))
        draws[start:start+len(samples)] = net[samples].sum(axis=1)*100/(n*6)
    result = dict(n=n*6, tight=int(data[:, :, 0].sum()), learned=int(data[:, :, 1].sum()),
                  gained=int((diff > 0).sum()), lost=int((diff < 0).sum()), delta=int(net.sum()),
                  groups_up=int((net > 0).sum()), groups_down=int((net < 0).sum()),
                  groups_tied=int((net == 0).sum()), delta_pp=int(net.sum())*100/(n*6),
                  interval_pp=np.percentile(draws, [2.5, 97.5], method="linear").tolist(),
                  bootstrap=dict(groups=n, draws=DRAWS, seed=RNG))
    check(result["delta"] == result["gained"]-result["lost"] == result["learned"]-result["tight"],
          "Inconsistent paired differences")
    return result


def comparison(ref, words, token):
    check(type(words) is list and len(words) <= 1 and all(type(w) is dict
          and (type(w["score"]) is int or type(w["score"]) is Decimal and w["score"].is_finite())
          and ev.valid_word(w, 512, 80) for w in words), "Invalid OCR word")
    outcome = prev.compare(ref, words, token)
    if ref["view"] in old.SINGLE:
        check(sum(outcome[k] for k in prev.PARTS) == 1, "Overlapping outcomes")
    else:
        outcome["outside_agreement"] = int(bool(token and words and ev.nfc(words[0]["text"]) == token))
    return outcome


def gates(primary, methods, proposals):
    by_capture = methods["marks"]["pooled"]
    checks = dict(positive_lower=primary["interval_pp"][0] > 0)
    for name in old.CAPTURES:
        totals = by_capture["amount/capture/"+name]
        check(totals["n"] == 4608, "Incomplete capture denominator")
        checks["half_"+name] = 2*totals["joint_exact"] >= totals["n"]
    for arm in ARMS:
        for view in old.SINGLE:
            tally = methods[arm]["pooled"][view]
            check(tally["n"] == 9216, "Incomplete OCR comparison")
            checks["no_shared_wrong_"+arm+"_"+view] = tally["shared_wrong"] == 0
    for name, count in old.COUNTS.items():
        if name != "single":
            check(proposals[name]["n"] == count*2, "Incomplete controls")
            checks["no_offer_"+name] = proposals[name]["token"] == 0
    return checks


def score(refs, readings, observations, checker):
    old._groups(refs)
    check(readings.keys() == set(ARMS) and all(d.keys() == set(old.SEEDS)
          and all(type(v) is list and len(v) == len(refs) for v in d.values()) for d in readings.values()),
          "Missing control streams")
    proposals = {m: {} for m in METHODS}
    raw = {str(seed): {} for seed in CHECKERS}
    methods = {m: {a: {k: {} for k in ("pooled", *map(str, old.SEEDS))} for a in ARMS} for m in METHODS}
    unanimous = {m: {a: {} for a in ARMS} for m in METHODS}
    pairs, distinct = defaultdict(list), defaultdict(set)
    for i, (ref, view, row) in enumerate(zip(refs, observations, checker, strict=True)):
        check(ref["id"] == view["id"] == row["id"], "Unpaired observations")
        keys, group, boxes = list(prev.scopes(ref)), ref["group"], view["boxes"]
        tokens = {m: view[m]["token"] for m in prev.observer.VIEWS}
        tokens["learned"] = row["offer"]
        for seed, text, value in zip(CHECKERS, row["texts"], row["logits"], strict=True):
            prev.record(raw[str(seed)], keys, individual(ref, text, value), group, distinct)
        for name in METHODS:
            counts = proposal(ref, boxes, row) if name == "learned" else prev.shape(ref, boxes, view[name])
            prev.record(proposals[name], keys, counts, group, distinct)
        for arm in ARMS:
            streams = []
            for seed in old.SEEDS:
                words = readings[arm][seed][i]
                check([w["box"] for w in words] == boxes, "Changed original geometry")
                streams.append(words)
                events = {}
                for name, token in tokens.items():
                    counts = events[name] = comparison(ref, words, token)
                    for label in ("pooled", str(seed)):
                        prev.record(methods[name][arm][label], keys, counts, group, distinct)
                if arm == "marks" and ref["view"] == "amount":
                    pairs[group].append([events[m]["joint_exact"] for m in ("tight", "learned")])
            if ref["view"] in old.SINGLE:
                for name, token in tokens.items():
                    count = prev.consensus(ref, streams, token)
                    prev.record(unanimous[name][arm], keys, count, group, distinct)
    primary = paired(pairs)
    check(all(primary[m] == methods[m]["marks"]["pooled"]["amount"]["joint_exact"]
              for m in ("tight", "learned")), "Primary denominator drift")
    checks = gates(primary, methods["learned"], proposals["learned"])
    return dict(primary=primary, gates=checks, raw=raw, proposals=proposals,
                methods=methods, unanimous=unanimous)
