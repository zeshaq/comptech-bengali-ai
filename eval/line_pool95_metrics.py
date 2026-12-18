"""Score five sealed handwriting selectors on the internal study 95 line split.

The caller authenticates candidate membership, order and all decisions before
opening the references. Candidates are distinct raw nonblank ID lists. The
first 16 are always in study 82 order. Path indices start at zero. Identical
logical readings can have different raw paths.

Contrast names without a dash compare to Original. A-B means A minus B.
All intervals retain the eight anonymous folder positions. A gain in
invented digits is adverse. 'ceiling16' and 'ceiling' describe the original
and full pools after selection. Their edit minima require the answers in
advance and earn no credit. Rank histograms have 64 bins. Rank diagnostics
use the full pool's minimum and exact availability for every method.
'outside16' counts selections from the added paths. 'new_exact' counts
selected normalized exact readings unavailable in the first sixteen.
"""
from collections import Counter

if __package__:
    from . import line_rerank82_metrics as previous
    from .line_study import order
else:
    import line_rerank82_metrics as previous
    from line_study import order

pilot, prior, check, gates = previous.pilot, previous.prior, previous.check, previous.gates
SIZE, MAXIMUM = 16, 64
ARMS = ("original", "frame16", "sequence16", "frame", "sequence")
PAIRS = {k: ("original", k) for k in ARMS[1:]}
PAIRS.update({after+"-"+before: (before, after) for before, after in (
    ("frame16", "frame"), ("sequence16", "sequence"), ("frame", "sequence"), ("frame16", "sequence16"))})
PRIMARY = "scopes/strict/contrasts/sequence/delta_pp/ger"


def _validate(refs, candidates, choices):
    slots = [(w, j) for w, n in pilot.BUCKETS.items() for j in range(n)]
    n = len(slots)
    check(type(refs.characters) is str and len(refs.characters) == len(set(refs.characters)) == order.SYMBOLS
          and len(refs.lines) == n == 702, "Wrong reference inventory")
    check(all(type(r.bucket) is type(r.slot) is type(r.folder) is int and (r.bucket, r.slot) == key
              and 0 <= r.folder < prior.FOLDERS and type(r.strict) is bool and type(r.text) is str and r.text
              for r, key in zip(refs.lines, slots, strict=True)), "Invalid line, order or folder")
    check(Counter(r.bucket for r in refs.lines if r.strict) == {512: 179, 768: 323, 1024: 62}
          and len({r.folder for r in refs.lines if r.strict}) == prior.FOLDERS, "Wrong wording population")
    check(type(candidates) is list and len(candidates) == n
          and all(type(paths) is list and SIZE <= len(paths) <= MAXIMUM for paths in candidates),
          "Unexpected candidate count")
    check(type(choices) is dict and choices.keys() == set(ARMS)
          and all(type(ranks) is list and len(ranks) == n
                  and all(type(j) is int and 0 <= j < (SIZE if k.endswith("16") else len(paths))
                          for j, paths in zip(ranks, candidates, strict=True)) for k, ranks in choices.items())
          and not any(choices["original"]), "Invalid choices or changed original rank")
    for arm in ("frame", "sequence"):
        check(all(j == first or j >= SIZE for first, j in zip(choices[arm+"16"], choices[arm], strict=True)),
              "Expansion changed the winner within the original pool")


def _decode(paths, frames, characters):
    decoded, seen = [], set()
    for ids in paths:
        check(type(ids) is list and len(ids) <= frames, "Invalid collapsed sequence")
        logical, _ = order.logical(ids)
        check(len(ids)+sum(a == b for a, b in zip(ids, ids[1:])) <= frames, "Insufficient CTC frames")
        key = bytes(ids)
        check(key not in seen, "Repeated raw candidate")
        seen.add(key)
        decoded.append("".join(characters[i-1] for i in logical))
    return decoded


def _ceilings(text, paths, units):
    """Evaluate each distinct normalized hypothesis at most once per line."""
    normalized = {s: pilot.normalized(s) for s in dict.fromkeys(paths)}
    target = pilot.normalized(text)
    ref = pilot.gcer.seg(target)
    errors = {normalized[s]: c["g_err"] for s, (c, _) in units.items()}
    for s in normalized.values():
        if s not in errors:
            errors[s] = pilot.gcer.levenshtein_ops(ref, pilot.gcer.seg(s))[0]

    def limit(options):
        strings = set(options)
        distinct = {normalized[s] for s in strings}
        best = min(errors[s] for s in distinct)
        check((target in distinct) == (best == 0), "Inconsistent exact option")
        return Counter(n=1, g_ref=len(ref), g_err=best, exact=int(best == 0), literal=int(text in strings),
                       paths=len(options), distinct_logical=len(strings), distinct_normalized=len(distinct),
                       duplicate_logical_lines=int(len(strings) < len(options)),
                       tied_minimum_lines=int(sum(errors[normalized[s]] == best for s in options) > 1))

    return limit(paths[:SIZE]), limit(paths)


def _collect(refs, candidates, choices):
    def empty():
        return dict(arms={k: [Counter() for _ in range(prior.FOLDERS)] for k in ARMS},
                    events={k: Counter() for k in PAIRS}, ceiling16=Counter(), ceiling=Counter(),
                    ranks={k: Counter() for k in ARMS})

    scopes = {s: empty() for s in prior.SCOPES}
    chars = set(refs.characters)
    for i, (row, raw) in enumerate(zip(refs.lines, candidates, strict=True)):
        paths = _decode(raw, row.bucket//4, refs.characters)
        selected = {k: paths[choices[k][i]] for k in ARMS}
        units = {s: prior._units(row.text, s, chars) for s in dict.fromkeys(selected.values())}
        first, full = _ceilings(row.text, paths, units)
        changes = {}
        for name, (a, b) in PAIRS.items():
            x, y = selected[a], selected[b]
            changes[name] = prior._events(x, y, units[x], units[y])
            changes[name]["changed_path"] = int(choices[a][i] != choices[b][i])
        for scope in ("all", "strict" if row.strict else "overlap"):
            data = scopes[scope]
            data["ceiling16"].update(first)
            data["ceiling"].update(full)
            for k, text in selected.items():
                counts = units[text][0]
                data["arms"][k][row.folder].update(counts)
                data["ranks"][k].update({choices[k][i]: 1, "at_minimum": int(counts["g_err"] == full["g_err"]),
                                         "new_exact": int(counts["exact"] and not first["exact"])})
            for name, events in changes.items():
                data["events"][name].update(events)
    return scopes


def _scope(data, bounds):
    columns = data["arms"]
    arms = {k: prior._stats(v) for k, v in columns.items()}
    folders = [dict(n=c["n"], g_ref=c["g_ref"], g_err={k: v[i]["g_err"] for k, v in columns.items()})
               for i, c in enumerate(columns["original"])]
    contrasts = {k: previous._contrast(bounds, columns[a], columns[b], data["events"][k])
                 for k, (a, b) in PAIRS.items()}
    for c in contrasts.values():
        check(0 <= c["changed_normalized"] <= c["changed_raw"] <= c["changed_path"] <= c["denominators"]["n"],
              "Inconsistent path and reading changes")

    def ceiling(limit):
        return dict(limit, ger=100*limit["g_err"]/limit["g_ref"] if limit["g_ref"] else None)

    first, full = ceiling(data["ceiling16"]), ceiling(data["ceiling"])
    check(first["n"] == full["n"] and first["g_ref"] == full["g_ref"] and first["paths"] == SIZE*first["n"]
          and first["g_err"] >= full["g_err"] and first["exact"] <= full["exact"], "Non-nested pools")
    ranks = {}
    for k, counts in arms.items():
        hist = [data["ranks"][k][j] for j in range(MAXIMUM)]
        n, total, moved = sum(hist), sum(i*v for i, v in enumerate(hist)), sum(hist[1:])
        events = data["events"].get(k, Counter())
        available = full if k in ("frame", "sequence") else first
        check(n == counts["n"] == full["n"] and full["g_ref"] == counts["g_ref"]
              and counts["g_err"] >= available["g_err"] and counts["exact"] <= available["exact"]
              and moved == events["changed_path"]
              and data["ranks"][k]["new_exact"] <= min(sum(hist[SIZE:]), full["exact"]-first["exact"]),
              "Inconsistent choice or candidate bounds")
        ranks[k] = dict(n=n, histogram=hist, rank_sum=total, mean_rank=total/n, moved=moved,
                        moved_same_logical=moved-events["changed_raw"],
                        moved_same_normalized=moved-events["changed_normalized"],
                        outside16=sum(hist[SIZE:]), new_exact=data["ranks"][k]["new_exact"],
                        at_minimum=data["ranks"][k]["at_minimum"], excess_g_err=counts["g_err"]-full["g_err"],
                        missed_available_exact=full["exact"]-counts["exact"])
    return dict(arms=arms, folders=folders, contrasts=contrasts, ranks=ranks, ceiling16=first, ceiling=full)


def score(refs, candidates, choices):
    """Return aggregate outcomes with no individual paths or source text."""
    _validate(refs, candidates, choices)
    cells = _collect(refs, candidates, choices)
    bounds = prior._Bounds()
    scopes = {s: _scope(data, bounds) for s, data in cells.items()}
    return dict(primary=PRIMARY, scopes=scopes, gates=gates(scopes["strict"]["contrasts"]["sequence"]))
