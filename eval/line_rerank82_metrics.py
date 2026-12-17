"""Paired aggregate metrics for the three frozen study 82 rankings.

The caller authenticates raw paths, order, sealed choices and the original
#61 replay before scoring. Each row has sixteen logical candidate strings.
The zero-based ranks refer to paths, so the strings need not be distinct.
This module never chooses a reading. Reference-based candidate ceilings
and missed opportunities are retrospective diagnostics only.

Each scope has #61 arm counts, anonymous folder aggregates, contrasts
against original, selected rank histograms and candidate limits. The
ceiling's g_err is the sum of line-wise minimum normalized grapheme edits.
Its exact count is the number of lines with some normalized exact option.
moved_same_logical counts changed path ranks with identical raw decoded
strings. moved_same_normalized includes those lines. GER and paired changes
are percent and percentage points. An invented_digits gain is a regression.
"""
from collections import Counter

if __package__:
    from . import line_variation_metrics as prior
else:
    import line_variation_metrics as prior

pilot, check = prior.pilot, prior.check
ARMS = ("original", "blend", "neural")
SIZE = 16


def _validate(refs, candidates, choices):
    order = [(w, j) for w, n in pilot.BUCKETS.items() for j in range(n)]
    n = len(order)
    check(type(refs.characters) is str and len(refs.characters) == len(set(refs.characters)) == 161
          and len(refs.lines) == n, "Wrong reference inventory")
    check(all(type(r.bucket) is type(r.slot) is type(r.folder) is int and (r.bucket, r.slot) == key
              and 0 <= r.folder < prior.FOLDERS and type(r.strict) is bool and type(r.text) is str and r.text
              for r, key in zip(refs.lines, order, strict=True)), "Invalid line, order or folder")
    check(Counter(r.bucket for r in refs.lines if r.strict) == {512: 179, 768: 323, 1024: 62}
          and len({r.folder for r in refs.lines if r.strict}) == prior.FOLDERS, "Wrong wording population")
    chars = set(refs.characters)
    check(type(candidates) is list and len(candidates) == n
          and all(type(paths) is list and len(paths) == SIZE
                  and all(type(s) is str and len(s) <= r.bucket//4 and set(s) <= chars for s in paths)
                  for paths, r in zip(candidates, refs.lines, strict=True)), "Invalid logical candidate set")
    check(type(choices) is dict and choices.keys() == set(ARMS)
          and all(type(ranks) is list and len(ranks) == n
                  and all(type(j) is int and 0 <= j < SIZE for j in ranks) for ranks in choices.values())
          and not any(choices["original"]), "Invalid choices or changed original rank")


def _ceiling(text, paths, units):
    """Reuse selected edit counts. Score other distinct normalized texts with the same grapheme DP."""
    normalized = {s: pilot.normalized(s) for s in dict.fromkeys(paths)}
    target = pilot.normalized(text)
    ref = pilot.gcer.seg(target)
    errors = {normalized[s]: c["g_err"] for s, (c, _) in units.items()}
    for s in normalized.values():
        if s not in errors:
            errors[s] = pilot.gcer.levenshtein_ops(ref, pilot.gcer.seg(s))[0]
    best = min(errors.values())
    possible = target in errors
    check(possible == (best == 0), "Inconsistent exact option")
    return Counter(n=1, g_ref=len(ref), g_err=best, exact=int(possible), literal=int(text in normalized),
                   paths=len(paths), distinct_logical=len(normalized), distinct_normalized=len(errors),
                   duplicate_logical_lines=int(len(normalized) < SIZE),
                   tied_minimum_lines=int(sum(errors[normalized[s]] == best for s in paths) > 1))


def _collect(refs, candidates, choices):
    def empty():
        return dict(arms={k: [Counter() for _ in range(prior.FOLDERS)] for k in ARMS},
                    events={k: Counter() for k in ARMS[1:]}, ceiling=Counter(),
                    ranks={k: Counter() for k in ARMS})

    scopes = {s: empty() for s in prior.SCOPES}
    chars = set(refs.characters)
    for i, (r, paths) in enumerate(zip(refs.lines, candidates, strict=True)):
        selected = {k: paths[choices[k][i]] for k in ARMS}
        units = {s: prior._units(r.text, s, chars) for s in dict.fromkeys(selected.values())}
        changes = {k: prior._events(paths[0], selected[k], units[paths[0]], units[selected[k]]) for k in ARMS[1:]}
        limit = _ceiling(r.text, paths, units)
        for scope in ("all", "strict" if r.strict else "overlap"):
            data = scopes[scope]
            data["ceiling"].update(limit)
            for k, raw in selected.items():
                counts = units[raw][0]
                data["arms"][k][r.folder].update(counts)
                data["ranks"][k].update({choices[k][i]: 1, "at_minimum": int(counts["g_err"] == limit["g_err"])})
            for k, events in changes.items():
                data["events"][k].update(events)
    return scopes


def _contrast(bounds, base, compared, events):
    changes = []
    for a, b in zip(base, compared, strict=True):
        diff = b.copy()
        diff.subtract(a)
        check(all(diff[d] == 0 for _, d in pilot.RATES.values()), "Unpaired denominators")
        changes.append(diff)
    result = prior._effect(bounds, base, changes)
    check(events["more_g"]+events["fewer_g"]+events["tied_g"] == result["denominators"]["n"],
          "Missing transition")
    for name, num in (("conj", "conj_ok"), ("exact", "exact"), ("nfc", "nfc"), ("literal", "literal"),
                      ("digits_ok", "digits_ok"), ("value_ok", "value_ok"), ("invented_digits", "invented_digits")):
        check(events[name+"_gained"]-events[name+"_lost"] == result["delta_counts"][num], "Transition drift")
    return dict(result, **events)


def _scope(data, bounds):
    columns = data["arms"]
    base = columns["original"]
    arms = {k: prior._stats(v) for k, v in columns.items()}
    contrasts = {k: _contrast(bounds, base, columns[k], data["events"][k]) for k in ARMS[1:]}
    folders = [dict(n=c["n"], g_ref=c["g_ref"], g_err={k: v[i]["g_err"] for k, v in columns.items()})
               for i, c in enumerate(base)]
    limit = data["ceiling"]
    ranks = {}
    for k, counts in arms.items():
        hist = [data["ranks"][k][j] for j in range(SIZE)]
        n, total, moved = sum(hist), sum(i*v for i, v in enumerate(hist)), sum(hist[1:])
        events = data["events"].get(k, Counter())
        check(n == counts["n"] == limit["n"] and limit["g_ref"] == counts["g_ref"]
              and counts["g_err"] >= limit["g_err"] and counts["exact"] <= limit["exact"]
              and 0 <= events["changed_normalized"] <= events["changed_raw"] <= moved,
              "Inconsistent choice or candidate bounds")
        ranks[k] = dict(n=n, histogram=hist, rank_sum=total, mean_rank=total/n, moved=moved,
                        moved_same_logical=moved-events["changed_raw"],
                        moved_same_normalized=moved-events["changed_normalized"],
                        at_minimum=data["ranks"][k]["at_minimum"], excess_g_err=counts["g_err"]-limit["g_err"],
                        missed_available_exact=limit["exact"]-counts["exact"])
    ceiling = dict(limit, ger=100*limit["g_err"]/limit["g_ref"] if limit["g_ref"] else None)
    return dict(arms=arms, folders=folders, contrasts=contrasts, ranks=ranks, ceiling=ceiling)


def gates(primary):
    """Only the prespecified strict comparison can motivate further research."""
    interval = primary["bootstrap"]["metrics"]["ger"]["paired_95_pp"]
    supported = interval is not None and interval[1] < 0
    counts = primary["delta_counts"]
    safeguards = {k: counts[k] >= 0 for k in ("exact", "conj_ok", "digits_ok", "value_ok")}
    safeguards["invented_digits"] = counts["invented_digits"] <= 0
    return dict(primary_supported=supported, safeguards=safeguards, advance=supported and all(safeguards.values()))


def score(refs, candidates, choices):
    """Return aggregate outcomes, preserving every rank and every anonymous folder."""
    _validate(refs, candidates, choices)
    cells = _collect(refs, candidates, choices)
    bounds = prior._Bounds()
    scopes = {s: _scope(data, bounds) for s, data in cells.items()}
    return dict(primary="scopes/strict/contrasts/blend/delta_pp/ger", scopes=scopes,
                gates=gates(scopes["strict"]["contrasts"]["blend"]))
