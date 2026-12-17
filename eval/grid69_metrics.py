"""Frozen grid transfer on ten already verified, raw projected runs.

score(runs) returns aggregates only. The caller verifies the Grid 62 stage,
weights, projection, and raw observations. All ten runs of each method
must have identical locations, reading order and reference geometry.
Use the original strict eligibility, ownership and 16-crop rules. This
measures transfer on examined synthetic development pages only.

The primary comparison is mixed_minus_homogeneous, closed tables. Pair all
four views and three fits within each of 32 source groups. Each pooled point
retains 384 page/seed occurrences. A single parent reading is reused for
each paired fit. Percentile intervals resample sources, keeping views and
seeds together. Repeated positions are scored independently in the original
word assignment. Their agreement has no role in selecting or scoring text.

For a leading zero, first_literal and first_value use the first emitted
decimal digit. A whole-word literal additionally requires every character.
The closed-table numeric_transitions separate pure digits from other text.
Gains in error indicators such as dropped_zero count additional errors.
"""
from collections import Counter, defaultdict
from random import Random

import grid62_metrics as frozen

require = frozen.require
SEEDS = (1217, 1218, 1219)
SEED, DRAWS = 6901, 5000
PARENT = "syllable-27"
FITS = ("numbers42-homogeneous", "numbers42-mixed", "keep48-latin")
TAGS = (PARENT,) + tuple(f"{fit}-{s}" for fit in FITS for s in SEEDS)
VIEWS = frozen.VIEWS[:4]
ENDPOINT = "structural_complete16"
PRIMARY = "mixed_minus_homogeneous"
CONTRASTS = {
    PRIMARY: (FITS[0], FITS[1]),
    "latin_minus_mixed": (FITS[1], FITS[2]),
    "mixed_minus_parent": (PARENT, FITS[1]),
    "latin_minus_parent": (PARENT, FITS[2]),
}


def _geometry(lines):
    return [(line["crop"], line["quad"], [w["quad"] for w in line["words"]]) for line in lines]


def _positions(page, lines):
    """Assign once by polygon alone for diagnostics that need the matched strings."""
    ref = [(word, q) for r in page["lines"]
           for word, q in zip(r["ref"].split(), r["words"], strict=True)]
    words, _ = frozen.grid.flatten(lines)
    indices = {j: i for i, j in frozen.grid.match(
        [[frozen.iou(w["quad"], q) for _, q in ref] for w in words])}
    return [text for text, _ in ref], indices


def _number_state(text, answer):
    if answer is None:
        return "unlocated"
    if not answer:
        return "empty"
    if not answer.isdecimal():
        return "other_text"
    if text == answer:
        return "exact"
    return "script_only" if frozen.ink.values(text) == frozen.ink.values(answer) else "changed_value"


def _diagnostics(page, lines, positions, totals, points):
    """Keep missing, empty, and wrong words distinct. No text is returned."""
    ref, matched = positions
    words, _ = frozen.grid.flatten(lines)
    answers = {j: words[i]["text"] for j, i in matched.items()}
    exact = {j for j, text in answers.items() if text == ref[j]}
    keys = [(line, i) for line in frozen._keys(page) for i in range(2)]
    require({keys[j] for j in exact} == points["words"][1] and
            {keys[j] for j in matched} == points["located_words"][1],
            "Inconsistent placement")
    domains = defaultdict(set)
    numbers = defaultdict(list)
    leading, states = Counter(), {}
    first, zero = set(), set()
    for j, text in enumerate(ref):
        if not text.isdecimal():
            domains["ordinary"].add(j)
            domains[frozen.ink.script(text) + "_label"].add(j)
            continue
        numbers[text].append(j)
        states[j] = _number_state(text, answers.get(j))
        kind = "ascii" if text.isascii() else "mixed" if any(c.isascii() for c in text) else "bengali"
        domains["numeric"].add(j)
        domains[kind].add(j)
        if len(text) < 2 or int(text[0]) != 0:
            if kind == "mixed":
                domains["mixed_nonleading"].add(j)
            continue
        domains["leading"].add(j)
        got = frozen.ink.digits(answers.get(j, ""))
        if got and got[0] == text[0]:
            first.add(j)
        if got and int(got[0]) == 0:
            zero.add(j)
        leading.update(n=1, literal=int(j in exact), first_literal=int(j in first),
                       first_value=int(j in zero), first_script_changed=int(j in zero and j not in first),
                       missed=int(j not in matched), no_digits=int(not got),
                       changed_value=int(frozen.ink.values(got) != frozen.ink.values(text)))
    for key, members in domains.items():
        points[key + "_literal"] = members, members & exact
    if leading:
        totals["leading"] = leading
        points["first_zero_literal"] = domains["leading"], first
        points["first_zero_value"] = domains["leading"], zero
        points["first_zero_script_changed"] = domains["leading"], zero - first
    if not page["table"]:
        for name in ("blank_text", "blank_regions", "false_declaration"):
            if page["blank"] or name == "false_declaration":
                points[name] = {0}, {0} if totals["activity"][name] else set()
        return states
    repeated = [js for js in numbers.values() if len(js) > 1]
    require(len(repeated) == 1 and len(repeated[0]) == 2, "Missing repeated numeric pair")
    a, b = repeated[0]
    first_cell, second_cell = (page["lines"][j//2]["cell"] for j in (a, b))
    require(first_cell is not None and second_cell is not None and first_cell != second_cell,
            "Repeated positions require distinct anchors")
    left, right = answers.get(a), answers.get(b)
    # An unlocated or empty answer cannot demonstrate agreement.
    comparable = bool(left and right)
    agree = comparable and left == right
    hits = int(a in exact) + int(b in exact)
    totals["repeated"] = Counter(
        pairs=1, both_located=int(a in matched and b in matched),
        both_nonempty=int(comparable), agreed=int(agree), both_right=int(hits == 2),
        one_right=int(hits == 1), both_wrong=int(hits == 0),
        wrong_agreement=int(agree and hits == 0),
        wrong_disagreement=int(comparable and not agree and hits == 0))
    for key, ok in (("repeated_both_right", hits == 2), ("repeated_wrong_agreement", agree and hits == 0)):
        points[key] = {0}, {0} if ok else set()
    return states


def _evaluate(page, route, method, rows):
    """Exact placements cannot silently change between fitting arms."""
    first = rows[PARENT]
    geometry = _geometry(first)
    positions = _positions(page, first)
    for tag, lines in rows.items():
        require(_geometry(lines) == geometry, "Changed projected regions")
        totals, points = frozen.quality(page, route, lines, method)
        points = {k: v for k, v in points.items() if k in (
            ENDPOINT, "ordered_complete16", "lines", "located_lines", "joint", "words", "located_words",
            "digit_exact", "digit_value", "numeric_clean_value", "leading_value",
            "dropped_zero", "unexpected_digit_words", "blank_clean", "control_clear")}
        states = _diagnostics(page, lines, positions, totals, points)
        yield tag, {k: totals[k] for k in (
            "activity", "joint", "words", "lines", "digits", "scripts", "leading", "repeated")
                    if k in totals}, points, states


def _changes(pairs):
    counts = Counter(pairs)
    return dict(n=counts.total(), before=counts[1, 1]+counts[1, 0],
                after=counts[1, 1]+counts[0, 1], gained=counts[0, 1],
                lost=counts[1, 0], both=counts[1, 1], neither=counts[0, 0])


def _effect(cells, groups, seeds, draws):
    """Before and after counts include every closed table for every specified seed."""
    panel = [[cells[s, g, v] for s in seeds for v in VIEWS] for g in groups]
    out = _changes(pair for row in panel for pair in row)
    by_source = [(sum(a for a, _ in row), sum(b for _, b in row)) for row in panel]
    delta = [b-a for a, b in by_source]
    maximum = len(seeds)*len(VIEWS)
    all_pass = _changes((a == maximum, b == maximum) for a, b in by_source)
    counts = Counter(delta)
    latent = dict(n=len(groups), maximum=maximum, all_pass=all_pass,
                  improved=sum(x > 0 for x in delta), declined=sum(x < 0 for x in delta), tied=counts[0],
                  before_hist=Counter(str(a) for a, _ in by_source),
                  after_hist=Counter(str(b) for _, b in by_source))
    scale = 100/out["n"]
    sampled = sorted(sum(delta[i] for i in draw)*scale for draw in draws)
    interval = []
    for p in (.025, .975):
        x = p*(len(sampled)-1)
        i = int(x)
        interval.append(sampled[i] + (x-i)*(sampled[i+1]-sampled[i]))
    views = {view: _changes(cells[s, g, view] for g in groups for s in seeds) for view in VIEWS}
    return dict(**out, delta_pp=scale*sum(delta), paired_95_pp=interval, sources=latent, views=views)


def score(runs):
    """Accept only paired 192-record streams. A change of text is the sole treatment."""
    require(set(runs) == set(TAGS) and all(isinstance(rows, list) and len(rows) == 192
                                         for rows in runs.values()), "Expected ten complete runs")
    groups = sorted(frozen._sources(runs[PARENT]))
    reports = {tag: {m: {} for m in frozen.METHODS} for tag in TAGS}
    pairs = {key: {seed: {} for seed in SEEDS} for key in CONTRASTS}
    cells = {key: {} for key in CONTRASTS}
    for records in zip(*(runs[k] for k in TAGS), strict=True):
        base = records[0]
        page, routes = base["page"], base["routes"]
        require(all(row["page"] == page and row["routes"] == routes
                    and row["lines"].keys() == routes.keys() for row in records), "Changed source or routes")
        scope = "tables" if page["table"] else "blank" if page["blank"] else "ink_controls"
        for method in frozen.METHODS:
            rows = {tag: row["lines"][method] for tag, row in zip(TAGS, records, strict=True)}
            events, numbers = {}, {}
            for tag, counts, hits, states in _evaluate(page, routes[method], method, rows):
                events[tag] = hits
                numbers[tag] = states
                target = reports[tag][method]
                frozen._accumulate(target.setdefault(scope, {}), counts)
                if not page["table"]:
                    frozen._accumulate(target.setdefault("controls", {}), counts)
            for contrast, (original, treatment) in CONTRASTS.items():
                for seed in SEEDS:
                    before = PARENT if original == PARENT else f"{original}-{seed}"
                    after = f"{treatment}-{seed}"
                    left, right = events[before], events[after]
                    shifts = frozen._paired(left, right)
                    target = pairs[contrast][seed].setdefault(method, {}).setdefault(scope, {})
                    if page["table"] and method == "closed":
                        shifts["numeric_transitions"] = Counter(
                            state + "_to_" + numbers[after][j] for j, state in numbers[before].items())
                        cells[contrast][seed, page["group"], page["view"]] = (
                            int(bool(left[ENDPOINT][1])), int(bool(right[ENDPOINT][1])))
                    frozen._accumulate(target, shifts)
    rng = Random(SEED)
    draws = [rng.choices(range(len(groups)), k=len(groups)) for _ in range(DRAWS)]
    comparisons = {}
    for key, by_seed in pairs.items():
        per_seed, pooled = {}, {}
        for seed, by_route in by_seed.items():
            frozen._accumulate(pooled, by_route)
            per_seed[str(seed)] = dict(_effect(cells[key], groups, (seed,), draws), by_route=by_route)
        combined = dict(_effect(cells[key], groups, SEEDS, draws), by_route=pooled)
        comparisons[key] = dict(pooled=combined, seeds=per_seed)
    return dict(primary=PRIMARY, endpoint="closed/" + ENDPOINT, sources=len(groups), seeds=list(SEEDS),
                draws=DRAWS, bootstrap_seed=SEED, runs=reports, comparisons=comparisons)
