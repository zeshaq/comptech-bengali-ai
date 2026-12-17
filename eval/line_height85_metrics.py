"""Paired height-85 handwriting metrics on the original internal line split.

score(refs, runs, *, archived) expects the pinned line_pilot.reference() and
six blind-order string streams per arm. The caller verifies emission and
path receipts, maps logical IDs once, and counts reserved markers on raw
paths before the lossy logical mapping. No examples appear in this report.

scopes[scope][method].contrasts.adaptive is Adaptive minus Uniform.
archived[scope][method] is Uniform minus the archived Both readings.
Pooled totals include each line once per seed. Ensemble totals count it
once. All comparisons resample the same eight anonymous folder positions.

cp_gained and word_gained count newly correct reference positions under
the existing scorer's deterministic alignment. The *_err_added and
*_err_removed counters sum increases and decreases in per-line edit
distance, so they include insertions. Gaining invented digits is adverse.
"""
from collections import Counter

if __package__:
    from . import line_variation_metrics as old
else:
    import line_variation_metrics as old

pilot, check = old.pilot, old.check
SEEDS, METHODS, SCOPES = old.SEEDS, old.METHODS, old.SCOPES
ARMS = ("uniform", "adaptive")
PAIRS = (("archived", "uniform"), ARMS)
PRIMARY = "scopes/strict/pooled/contrasts/adaptive/delta_pp/ger"


def _streams(refs, runs, archived):
    slots = [(w, i) for w, n in pilot.BUCKETS.items() for i in range(n)]
    check(type(refs.characters) is str and len(refs.characters) == len(set(refs.characters)) == 161
          and len(refs.lines) == len(slots) == 702, "Different vocabulary or line inventory")
    check(all(type(r.bucket) is type(r.slot) is type(r.folder) is int and (r.bucket, r.slot) == key
              and 0 <= r.folder < old.FOLDERS and type(r.strict) is bool and type(r.text) is str and r.text
              for r, key in zip(refs.lines, slots, strict=True)), "Invalid reference order, folder or line")
    check(Counter(r.bucket for r in refs.lines if r.strict) == {512:179, 768:323, 1024:62}
          and len({r.folder for r in refs.lines if r.strict}) == old.FOLDERS, "Incorrect strict split")
    check(type(runs) is dict and runs.keys() == set(ARMS), "Expected two matched arms")
    streams = {}
    for arm, data in dict(runs, archived=archived).items():
        check(type(data) is dict and data.keys() == set(METHODS), "Missing or unexpected reading method")
        for method in METHODS:
            seq = data[method]
            check(isinstance(seq, (tuple, list)) and len(seq) == len(slots) and all(
                  type(s) is str and len(s) <= w//4 and all(c in refs.characters for c in s)
                  for s, (w, _) in zip(seq, slots, strict=True)), "Invalid or incomplete reading stream")
            streams[arm, method] = seq
    return streams


def _events(x, y, units, positions):
    """A recovered reference position and a removed insertion are distinct."""
    before, after = units[x], units[y]
    changes = old._events(x, y, before, after)
    for key in ("g_err", "cp_err", "w_err"):
        delta = after[0][key]-before[0][key]
        changes[key+"_added"] = max(0, delta)
        changes[key+"_removed"] = max(0, -delta)
    for index, name in enumerate(("cp", "word")):
        gained = lost = 0
        if changes["changed_normalized"]:
            left, right = positions(x)[index], positions(y)[index]
            gained = sum(not a and b for a, b in zip(left, right, strict=True))
            lost = sum(a and not b for a, b in zip(left, right, strict=True))
        changes[name+"_gained"] = gained
        changes[name+"_lost"] = lost
    return changes


def _collect(refs, streams):
    cells = {s: {key: [Counter() for _ in range(old.FOLDERS)] for key in streams} for s in SCOPES}
    events = {s: {(arm, m): Counter() for arm in ARMS for m in METHODS} for s in SCOPES}
    for i, row in enumerate(refs.lines):
        scopes = ("all", "strict" if row.strict else "overlap")
        raw = {key: seq[i] for key, seq in streams.items()}
        units = {s: old._units(row.text, s, refs.characters) for s in set(raw.values())}
        target = pilot.normalized(row.text)
        cache, seen = {}, {}

        def positions(text):
            if text not in cache:
                result = pilot.normalized(text)
                cp = pilot.gcer.levenshtein_ops(target, result)
                words = pilot.gcer.levenshtein_ops(target.split(), result.split())
                counts = units[text][0]
                check((cp[0], words[0]) == (counts["cp_err"], counts["w_err"]), "Alignment drift")
                cache[text] = (cp[1], words[1])
            return cache[text]

        for key, text in raw.items():
            for s in scopes:
                cells[s][key][row.folder].update(units[text][0])
        for source, dest in PAIRS:
            for method in METHODS:
                pair = raw[source, method], raw[dest, method]
                if pair not in seen:
                    seen[pair] = _events(*pair, units, positions)
                for s in scopes:
                    events[s][dest, method].update(seen[pair])
    return cells, events


def _paired(bounds, left, right, events):
    changes = []
    for a, b in zip(left, right, strict=True):
        diff = b.copy()
        diff.subtract(a)
        check(all(diff[k] == 0 for _, k in pilot.RATES.values()), "Unpaired denominators")
        changes.append(diff)
    result = old._effect(bounds, left, changes)
    check(sum(events[k] for k in ("fewer_g", "more_g", "tied_g")) == result["denominators"]["n"],
          "Incomplete transition counts")
    for name, key in (("exact", "exact"), ("literal", "literal"), ("nfc", "nfc"), ("conj", "conj_ok"),
                      ("digits_ok", "digits_ok"), ("value_ok", "value_ok"), ("invented_digits", "invented_digits")):
        check(events[name+"_gained"]-events[name+"_lost"] == result["delta_counts"][key],
              "Gains and losses do not reconcile")
    for key in ("g_err", "cp_err", "w_err"):
        check(events[key+"_added"]-events[key+"_removed"] == result["delta_counts"][key],
              "Edit changes do not reconcile")
    return dict(result, **events)


def _scope(cells, events, bounds):
    current, history = {}, {}
    for method in ("pooled", *METHODS):
        names = SEEDS if method == "pooled" else (method,)
        # Pool the seeds *within* each writer before drawing a single folder.
        by_arm = {a: [old._sum(cells[a, m][i] for m in names) for i in range(old.FOLDERS)]
                  for a in (*ARMS, "archived")}
        diffs = {b: _paired(bounds, by_arm[a], by_arm[b], old._sum(events[b, m] for m in names))
                 for a, b in PAIRS}
        writers = [dict(n=r["n"], g_ref=r["g_ref"], g_err={a: by_arm[a][i]["g_err"] for a in ARMS})
                   for i, r in enumerate(by_arm["uniform"])]
        current[method] = dict(arms={a: old._stats(by_arm[a]) for a in ARMS}, folders=writers,
                               contrasts={"adaptive": diffs["adaptive"]})
        history[method] = dict(diffs["uniform"], baseline=old._stats(by_arm["archived"]))
    return current, history


def gates(strict):
    """Apply only the registered strict greedy conditions and the one ensemble guard."""
    primary = strict["pooled"]["contrasts"]["adaptive"]
    interval = primary["bootstrap"]["metrics"]["ger"]["paired_95_pp"]
    delta = primary["delta_counts"]
    seeds = {s: strict[s]["contrasts"]["adaptive"]["delta_counts"]["g_err"] for s in SEEDS}
    improved = sum(x < 0 for x in seeds.values())
    prior = strict["prior"]["contrasts"]["adaptive"]["delta_counts"]["g_err"]
    checks = dict(primary_upper_below_zero=interval is not None and interval[1] < 0,
                  two_seeds_improve=improved >= 2, exact=delta["exact"] >= 0, conj_ok=delta["conj_ok"] >= 0,
                  digits_ok=delta["digits_ok"] >= 0, invented_digits=delta["invented_digits"] <= 0,
                  prior_g_err=prior <= 0)
    failed = [name for name, passed in checks.items() if not passed]
    return dict(delta_pp=primary["delta_pp"]["ger"], paired_95_pp=interval,
                seed_g_err_changes=seeds, improved_seeds=improved, prior_g_err_change=prior,
                checks=checks, failed=failed, advance=not failed,
                decision="keep_existing" if failed else "independent_comparison")


def score(refs, runs, *, archived):
    """Return anonymous measurement totals and the decision for further research."""
    cells, events = _collect(refs, _streams(refs, runs, archived))
    bounds = old._Bounds()
    scopes, history = {}, {}
    for s in SCOPES:
        scopes[s], history[s] = _scope(cells[s], events[s], bounds)
    return dict(primary=PRIMARY, scopes=scopes, archived=history, gates=gates(scopes["strict"]))
