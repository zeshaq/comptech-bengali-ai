"""Measure how often either veto removes a suggestion. No veto can create or change text."""
from collections import Counter, defaultdict
import math

import numpy as np

if __package__:
    from . import print_verify96_metrics as base
else:
    import print_verify96_metrics as base

prev, check, old = base.prev, base.check, base.old
CHECKS = ("local", "pooled")
METHODS = ("unguarded", *CHECKS)
SIZES = dict(amount=2048, digits=2048, letter=2048, code=768, pair=256, bn=384, en=384, blank=128)
SEED, DRAWS = 10001, 5000


def calibrate(views, scores, n=2048):
    """Fit on all genuine fields. The code images are counted but cannot affect the maximum."""
    check(Counter(views) == dict(amount=n, digits=n, letter=n) and scores.keys() == set(CHECKS),
          "Incomplete cutoff panel")
    genuine = np.array([v in old.SINGLE for v in views])
    thresholds, evidence = {}, {}
    for method, values in scores.items():
        check(values.shape == (3*n,) and np.isfinite(values).all(), "Invalid scores")
        positives = values[genuine]
        limit = thresholds[method] = float(positives.max())
        evidence[method] = dict(genuine=2*n, ties=int((positives == limit).sum()), letters=n,
                                vetoed_letters=int((values[~genuine] > limit).sum()))
    return dict(thresholds=thresholds, evidence=evidence)


def scopes(ref):
    yield from prev.scopes(ref)
    view = ref["view"]
    if view not in (*old.SINGLE, "letter"):
        return
    for k in ("length", "leading"):
        yield view+"/"+k+"/"+str(ref[k]).lower()
    if view == "letter":
        for k in ("script", "format"):
            yield view+"/"+k+"/"+ref[k]
        text = ref["words"][0]["text"]
        ids = [i for i, c in enumerate(text) if c.isascii() and c.isalpha()]
        check(len(ids) == 1 and len(text) == ref["length"] and
              all(c in base.SYMBOLS[:20] for i, c in enumerate(text) if i != ids[0]), "Missing substitution")
        j = ids[0]
        yield "letter/position/"+("first" if j == 0 else "last" if j == len(text)-1 else "interior")
        yield "letter/case/"+("upper" if text[j].isupper() else "lower")


def guarded(counts, veto):
    """Preserve original refusals, including agreement already withheld by the two readers."""
    out = counts.copy()
    out.update(veto=int(veto), withheld_offer=int(veto and counts["token"]),
               lost_exact=int(veto and counts["exact"]), lost_located_exact=int(veto and counts["located_exact"]))
    if veto and counts["token"]:
        out["raw_agree_withheld"] += 1
        for key in ("token", "exact", "located_exact", "wrong", "outside"):
            out[key] = 0
    check(sum(out[k] for k in base.REASONS)+out["token"]+out["withheld_offer"] == 1,
          "Missing original decision")
    return out


def paired(groups, n=1024):
    """Choose 1,024 source indices per draw, retaining both captures for every index."""
    check(len(groups) == n and all(set(g) == set(old.CAPTURES) for g in groups.values()),
          "Incomplete letter pairs")
    t = np.array([[groups[g][cap] for cap in old.CAPTURES] for g in sorted(groups)])
    check(t.shape == (n, 2, 2) and np.isin(t, (0, 1)).all() and (t[:, :, 0] >= t[:, :, 1]).all(),
          "Unexpected new offer")
    counts = t.astype(np.int64).sum(axis=1)
    net = counts[:, 0]-counts[:, 1]
    draws = np.empty(DRAWS, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(SEED))
    for start in range(0, DRAWS, 100):
        picked = rng.integers(n, size=(100, n))
        draws[start:start+100] = net[picked].sum(axis=1)*100/(2*n)
    return dict(n=2*n, unguarded=int(counts[:, 0].sum()), local=int(counts[:, 1].sum()),
                delta=int(net.sum()), groups_changed=int((net > 0).sum()), both_removed=int((net == 2).sum()),
                delta_pp=int(net.sum())*100/(2*n), interval_pp=np.percentile(
                    draws, [2.5, 97.5], method="linear").tolist(), bootstrap=dict(seed=SEED, draws=DRAWS, groups=n))


def gates(primary, proposals, methods):
    checks = dict(positive_lower=primary["interval_pp"][0] > 0)
    for view, n in SIZES.items():
        p = proposals["local"][view]
        check(p["n"] == n, "Incomplete view")
        if view not in old.SINGLE:
            checks["no_offer_"+view] = p["token"] == 0
            continue
        checks["no_lost_exact_"+view] = p["lost_exact"] == 0
        for arm in base.ARMS:
            c = methods["local"][arm]["pooled"][view]
            check(c["n"] == n*len(old.SEEDS), "Missing comparison")
            for k in ("shared_wrong", "lost_joint_exact", "lost_recovery"):
                checks["no_"+k+"_"+arm+"_"+view] = c[k] == 0
    for cap in old.CAPTURES:
        c = methods["local"]["marks"]["pooled"]["amount/capture/"+cap]
        check(c["n"] == 3072, "Missing amount comparison")
        checks["half_"+cap] = 2*c["joint_exact"] >= c["n"]
    return checks


def compare(ref, words, token, original):
    out = base.comparison(ref, words, token)
    if ref["view"] in old.SINGLE:
        for k in ("joint_exact", "recovery"):
            check(out[k] <= original[k], "New text from veto")
            out["lost_"+k] = original[k]-out[k]
    elif out["outside_agreement"]:
        out["outside_high_agreement"] = int(words[0]["score"] >= prev.HIGH)
    else:
        out["outside_high_agreement"] = 0
    return out


def score(refs, streams, checker, values, thresholds):
    check(Counter(r["view"] for r in refs) == SIZES and
          values.keys() == thresholds.keys() == set(CHECKS) and all(type(t) is float and math.isfinite(t)
          for t in thresholds.values()) and all(v.shape == (len(refs),) and np.isfinite(v).all()
          for v in values.values()), "Incomplete observations")
    check(streams.keys() == set(base.ARMS) and all(d.keys() == set(old.SEEDS) and
          all(len(lst) == len(refs) for lst in d.values()) for d in streams.values()), "Incomplete controls")
    proposals = {m:{} for m in METHODS}
    methods = {m:{a:{k:{} for k in ("pooled", *map(str, old.SEEDS))} for a in base.ARMS} for m in METHODS}
    unanimous = {m:{a:{} for a in base.ARMS} for m in METHODS}
    raw = {str(seed):{} for seed in base.CHECKERS}
    distinct, pairs = defaultdict(set), defaultdict(dict)
    for i, (ref, row) in enumerate(zip(refs, checker, strict=True)):
        check(ref["id"] == row["id"], "Unpaired rows")
        keys, group = list(scopes(ref)), ref["group"]
        veto = dict(unguarded=False, **{m:float(values[m][i]) > thresholds[m] for m in CHECKS})
        tokens = {m:None if veto[m] else row["offer"] for m in METHODS}
        boxes = [w["box"] for w in streams["marks"][old.SEEDS[0]][i]]
        for seed, text, value in zip(base.CHECKERS, row["texts"], row["logits"], strict=True):
            prev.record(raw[str(seed)], keys, base.individual(ref, text, value), group, distinct)
        candidate = base.proposal(ref, boxes, row)
        for m in METHODS:
            prev.record(proposals[m], keys, guarded(candidate, veto[m]), group, distinct)
        if ref["view"] == "letter":
            check(ref["capture"] not in pairs[group], "Duplicate capture")
            pairs[group][ref["capture"]] = (bool(row["offer"]), bool(tokens["local"]))
        for arm in base.ARMS:
            group_streams = []
            for seed in old.SEEDS:
                words = streams[arm][seed][i]
                check([w["box"] for w in words] == boxes, "Unpaired geometry")
                group_streams.append(words)
                original = base.comparison(ref, words, row["offer"])
                for m, token in tokens.items():
                    result = compare(ref, words, token, original)
                    for label in ("pooled", str(seed)):
                        prev.record(methods[m][arm][label], keys, result, group, distinct)
            if ref["view"] in old.SINGLE:
                for m, token in tokens.items():
                    summary = prev.consensus(ref, group_streams, token)
                    prev.record(unanimous[m][arm], keys, summary, group, distinct)
    primary = paired(pairs)
    check(all(primary[m] == proposals[m]["letter"]["token"] for m in ("unguarded", "local"))
          and primary["delta"] == proposals["local"]["letter"]["withheld_offer"], "Denominator drift")
    return dict(primary=primary, gates=gates(primary, proposals, methods), proposals=proposals,
                raw=raw, methods=methods, unanimous=unanimous)
