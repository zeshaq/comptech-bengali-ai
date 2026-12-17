"""Aggregate scoring for the matched hand50-dev review gate.

score(stage, {arm: {integer_seed: predictions_path}}) keeps all three seeds
and both sides of a pair together when resampling sheets. Rates pool counts.
Only nonempty predictions can be delivered. Withholding is a referral.
"""
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import random
import re

if __package__:
    from . import hand_route_set as panel
else:
    import hand_route_set as panel

ARMS = ("distinct", "repeat", "intruder")
SEEDS = (1217, 1218, 1219)
CUTS = ("0.50", "0.90", "0.99")
DRAWS = 10000
RATES = {
    "positive_exact": ("accepted_exact", "positive"),
    "positive_wrong": ("accepted_wrong", "positive"),
    "negative_leak": ("leaked", "negative"),
    "mixed_leak": ("mixed_leaked", "mixed"),
    "coverage": ("accepted", "n"),
    "precision": ("accepted_exact", "accepted"),
}
GROUP_RATES = {
    "all_three_exact": ("positive_all_exact", "groups"),
    "all_three_withheld": ("negative_all_referred", "groups"),
    "joint": ("joint", "groups"),
}


def unique(pairs):
    obj = dict(pairs)
    panel.check(len(obj) == len(pairs), "Duplicate prediction key")
    return obj


def read(items, path, pin=None):
    """Decimal avoids rounding across gates and masking tiny negative or changed probabilities."""
    path = Path(path)
    panel.check(path.is_file() and not path.is_symlink(), "Missing prediction file")
    raw = path.read_bytes()
    if pin is not None:
        panel.check(panel.digest(raw) == pin, "Changed gate score file")
    lines = raw.splitlines()
    panel.check(len(lines) == len(items), "Wrong prediction count")
    rows = []
    for item, line in zip(items, lines, strict=True):
        r = json.loads(line.decode("utf8"), object_pairs_hook=unique, parse_float=Decimal)
        panel.check(type(r) is dict and r.keys() == {"id", "hyp", "ctc", "gate"} and r["id"] == item["id"]
                    and type(r["hyp"]) is str and re.fullmatch("[০-৯]*", r["hyp"]) is not None
                    and all(type(v) is Decimal and v.is_finite() and 0 <= v <= 1 for v in (r["ctc"], r["gate"])),
                    "Wrong order, transcription or probability")
        rows.append((r["hyp"], r["ctc"], r["gate"]))
    return rows


def field(ref, row, cutoff):
    text, ctc, gate = row
    pos = ref["kind"] == "digits"
    mixed = ref["kind"] == "mixed"
    usable = bool(text)
    exact = pos and text == ref["label"]
    passed = cutoff is None or gate >= cutoff
    accepted = usable and passed
    stats = dict(n=1, positive=pos, negative=not pos, mixed=mixed,
                 raw_exact=exact, empty=not usable, gate_pass=passed, accepted=accepted,
                 referred=not accepted, withheld_nonempty=usable and not passed,
                 accepted_exact=exact and accepted, accepted_wrong=pos and accepted and not exact,
                 lost_exact=exact and not accepted, leaked=not pos and accepted, mixed_leaked=mixed and accepted)
    for suffix, high in (("90", ctc >= Decimal(".90")), ("99", ctc >= Decimal(".99"))):
        stats["ctc"+suffix] = high
        stats["ctc"+suffix+"_empty"] = high and not usable
        stats["ctc"+suffix+"_raw_error"] = high and usable and not exact
        stats["ctc"+suffix+"_accepted"] = high and accepted
        stats["ctc"+suffix+"_accepted_error"] = high and accepted and not exact
    return {k: int(v) for k, v in stats.items()}


def rates(counts, metrics=RATES):
    values = {k: 100*counts[x]/counts[y] if counts[y] else None for k, (x, y) in metrics.items()}
    return dict(counts, percent=values)


def breakdown(cells, groups, detail):
    total, kinds, views = Counter(), defaultdict(Counter), defaultdict(Counter)
    crosses = defaultdict(dict)
    for (kind, view), values in cells.items():
        total.update(values)
        kinds[kind].update(values)
        views[view].update(values)
        if detail:
            crosses[kind][view] = rates(values)
    overall = Counter()
    for group in groups.values():
        overall.update(group)
    result = dict(all=rates(total), groups=rates(overall, GROUP_RATES),
                  by_kind={k: rates(c) for k, c in kinds.items()},
                  by_view={v: rates(c) for v, c in views.items()})
    if detail:
        result.update(by_kind_view=dict(crosses), groups_by_control={k: rates(c, GROUP_RATES)
                                                                   for k, c in groups.items()})
    return result


def policy(refs, streams, cutoff):
    """Count a repeated six-image group once per seed. A withheld negative earns no OCR credit."""
    sheets, cells, groups = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    seeds, delivered = {}, []
    for seed in SEEDS:
        seed_cells, seed_groups = defaultdict(Counter), defaultdict(Counter)
        paired = defaultdict(dict)
        for ref, row in zip(refs, streams[seed], strict=True):
            c = field(ref, row, cutoff)
            key = ref["kind"], ref["view"]
            seed_cells[key].update(c)
            sheets[ref["sheet"]].update(c)
            paired[ref["group"]][key] = (ref["sheet"], c["accepted_exact"], c["referred"])
            delivered.append(c["accepted"])
        for members in paired.values():
            control, = {kind for kind, _ in members if kind != "digits"}
            sheet, = {s for s, _, _ in members.values()}
            success = all(members["digits", v][1] for v in panel.VIEWS)
            withheld = all(members[control, v][2] for v in panel.VIEWS)
            c = dict(groups=1, positive_all_exact=int(success), negative_all_referred=int(withheld),
                     joint=int(success and withheld))
            seed_groups[control].update(c)
            sheets[sheet].update(c)
        seeds[str(seed)] = breakdown(seed_cells, seed_groups, False)
        for k, counts in seed_cells.items():
            cells[k].update(counts)
        for k, counts in seed_groups.items():
            groups[k].update(counts)
    result = breakdown(cells, groups, True)
    result["by_seed"] = seeds
    return result, sheets, delivered


def resample(sheets, draws):
    """Complete sheet totals across all seeds and views. Index zero is the original inventory."""
    fields = {key for pair in (RATES | GROUP_RATES).values() for key in pair}
    out = {}
    for key in fields:
        values = [sheets[w][key] for w in sorted(sheets)]
        if min(values) == max(values):
            out[key] = [sum(values)] * (1 + len(draws))
        else:
            out[key] = [sum(values)] + [sum(map(values.__getitem__, draw)) for draw in draws]
    return out


def delta(a, b, x, y):
    """Signed change in percentage points. Precision denominators can differ or be zero."""
    def diff(ax, ay, bx, by):
        return 100*(bx*ay-ax*by)/(ay*by) if ay and by else None
    differences = list(map(diff, a[x], a[y], b[x], b[y]))
    point = differences[0]
    sample = sorted(p for p in differences[1:] if p is not None)
    n = len(sample)
    interval = [sample[(n-1)//40], sample[(39*n-1)//40]] if n else None
    return dict(delta_pp=point, paired_95_pp=interval, undefined_draws=len(differences)-1-n)


def compare(refs, streams, left, right):
    """Frozen specialist outputs imply that only delivery decisions can change."""
    old, a = left
    new, b = right
    gained, lost = Counter(), Counter()
    i = 0
    for seed in SEEDS:
        for ref, row in zip(refs, streams[seed], strict=True):
            if a[i] != b[i]:
                direction = gained if b[i] else lost
                direction["accepted"] += 1
                if ref["kind"] == "digits":
                    direction["accepted_exact" if row[0] == ref["label"] else "accepted_wrong"] += 1
                else:
                    direction["leaked"] += 1
                    direction["mixed_leaked"] += int(ref["kind"] == "mixed")
            i += 1
    result = {}
    for metric, (num, den) in (RATES | GROUP_RATES).items():
        change = delta(old, new, num, den)
        if metric in RATES and metric != "precision":
            panel.check(gained[num]-lost[num] == new[num][0]-old[num][0], "Inconsistent paired counts")
            change.update(gained=gained[num], lost=lost[num])
        result[metric] = change
    return result


def check_grid(grid):
    panel.check(set(grid) == set(ARMS) and all(set(p) == set(SEEDS) and all(type(s) is int for s in p)
                                               for p in grid.values()), "Missing or unexpected arms or seeds")


def score_pinned(root, paths, hashes):
    """Pass independently authenticated SHA-256 strings in the same arm/seed grid as paths."""
    check_grid(hashes)
    panel.check(all(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin)
                    for pins in hashes.values() for pin in pins.values()), "Invalid score pins")
    return _score(root, paths, hashes)


def score(root, paths):
    """Primary estimate is comparisons/intruder_minus_repeat/0.50/mixed_leak/delta_pp."""
    return _score(root, paths, None)


def _score(root, paths, hashes):
    check_grid(paths)
    items, refs = panel.load(root)
    streams = {arm: {s: read(items, paths[arm][s], hashes[arm][s] if hashes else None) for s in SEEDS}
               for arm in ARMS}
    frozen = streams["distinct"]
    for arm in ARMS[1:]:
        for s in SEEDS:
            panel.check(all(x[:2] == y[:2] for x, y in zip(frozen[s], streams[arm][s], strict=True)),
                        "Changed transcription or CTC across arms")
    n = len({r["sheet"] for r in refs})
    rng = random.Random(1217)
    draws = [rng.choices(range(n), k=n) for _ in range(DRAWS)]

    def evaluate(rows, cutoff):
        report, sheets, delivered = policy(refs, rows, cutoff)
        return report, (resample(sheets, draws), delivered)

    baseline, always = evaluate(frozen, None)
    arms, comparisons = {arm: {} for arm in ARMS}, defaultdict(dict)
    contrasts = [("repeat", "distinct"), ("intruder", "repeat")] + [(arm, "baseline") for arm in ARMS]
    for cut in CUTS:
        states = {"baseline": always}
        for arm in ARMS:
            arms[arm][cut], states[arm] = evaluate(streams[arm], Decimal(cut))
        for arm, previous in contrasts:
            key = arm + "_minus_" + previous
            comparisons[key][cut] = compare(refs, frozen, states[previous], states[arm])
    return dict(sheets=n, paired_draws=DRAWS, baseline=baseline, arms=arms, comparisons=dict(comparisons))
