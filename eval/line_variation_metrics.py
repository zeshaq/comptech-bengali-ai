"""CPU-only paired measurements for the four frozen handwriting conditions.

score(refs, runs, archived=...) takes line_pilot.reference() and blind-order
lists of decoded strings indexed by arm and method. The caller binds paths,
IDs and order before passing any text. No text leaves this module. Archived
inputs, if present, map the three greedy seed names to the earlier logical
readings. Their contrasts are new original minus archived.

scopes[scope][method] reports arms, contrasts relative to original, and the
interaction both - shape - stroke + original. The pooled method includes
three readings of each line. Folder slots retain the original anonymous ranks
even in scopes where some have no lines. A gained adverse event, for example
invented_digits_gained, is a regression. folder_ger denotes signed edit counts,
folder_ger_pp denotes changes in percentage points.

decoding[scope][arm] gives ensemble greedy vs the three individual greedy
readings, beam vs ensemble greedy and prior vs beam. For the ensemble pairing
only, repeat its single reading against each seed. Never mix repeated counts
with the one-reading totals in scopes[scope]["greedy"].
"""
from collections import Counter
from itertools import product
from operator import itemgetter

if __package__:
    from . import line_pilot as pilot
else:
    import line_pilot as pilot

check = pilot.check
ARMS = ("original", "shape", "stroke", "both")
SEEDS = ("greedy-1217", "greedy-1218", "greedy-1219")
METHODS = (*SEEDS, "greedy", "beam", "prior")
SCOPES = ("strict", "overlap", "all")
DECODING = {"ensemble": ("pooled", "greedy"), "acoustic": ("greedy", "beam"),
            "language": ("beam", "prior")}
FOLDERS = 8


def _streams(refs, runs, archived):
    """Check the expected inventory and structural constraints on collapsed paths."""
    expected = [(width, i) for width, n in pilot.BUCKETS.items() for i in range(n)]
    check(type(refs.characters) is str and len(refs.characters) == len(set(refs.characters)) == 161
          and len(refs.lines) == len(expected), "Incorrect diagnostic inventory")
    check(all(type(row.bucket) is type(row.slot) is type(row.folder) is int and
              (row.bucket, row.slot) == key and 0 <= row.folder < FOLDERS and type(row.strict) is bool
              and type(row.text) is str and row.text for row, key in zip(refs.lines, expected, strict=True)),
          "Invalid diagnostic line, folder or order")
    check(Counter(r.bucket for r in refs.lines if r.strict) == {512:179, 768:323, 1024:62}
          and len({r.folder for r in refs.lines if r.strict}) == FOLDERS, "Incorrect wording subset")
    check(isinstance(runs, dict) and runs.keys() == set(ARMS), "Missing or unexpected arm")
    result = {}
    inputs = dict(runs)
    if archived is not None:
        inputs["archived"] = archived
    for arm, data in inputs.items():
        names = SEEDS if arm == "archived" else METHODS
        check(isinstance(data, dict) and data.keys() == set(names), "Missing or unexpected decoding")
        for name in names:
            texts = data[name]
            check(isinstance(texts, (list,tuple)) and len(texts) == len(expected) and
                  all(type(raw) is str and len(raw) <= row.bucket//4 and
                      all(c in refs.characters for c in raw)
                      for row, raw in zip(refs.lines, texts, strict=True)), "Invalid decoded stream")
            result[arm,name] = texts
    return result


def _units(ref, raw, chars):
    """Keep line_decisions' conjunct transitions without importing its emission loader."""
    counts = pilot.measure(ref, raw, chars)
    if not counts["conj_ref"]:
        return counts, ()
    gt, hyp = (pilot.gcer.seg(pilot.normalized(x)) for x in (ref,raw))
    aligned = pilot.gcer.levenshtein_ops(gt,hyp)[1]
    matches = tuple(ok for unit,ok in zip(gt,aligned,strict=True) if pilot.gcer.conj_class(unit))
    check(len(matches) == counts["conj_ref"] and sum(matches) == counts["conj_ok"], "Alignment drift")
    return counts, matches


def _events(x, y, before, after):
    a, left = before
    b, right = after
    changes = pilot.transitions(x,y,a,b)
    changes.update(conj_gained=sum(not i and j for i,j in zip(left,right,strict=True)),
                   conj_lost=sum(i and not j for i,j in zip(left,right,strict=True)),
                   nfc_gained=int(b["nfc"] > a["nfc"]), nfc_lost=int(b["nfc"] < a["nfc"]))
    return changes


def _collect(refs, streams):
    edges = [(("original",m),(arm,m)) for arm,m in product(ARMS[1:], METHODS)]
    for arm in ARMS:
        edges.extend(((arm,m),(arm,"greedy")) for m in SEEDS)
        edges.extend([((arm,"greedy"),(arm,"beam")), ((arm,"beam"),(arm,"prior"))])
    if ("archived",SEEDS[0]) in streams:
        edges.extend((("archived",m),("original",m)) for m in SEEDS)
    cells = {s:{key:[Counter() for _ in range(FOLDERS)] for key in streams} for s in SCOPES}
    events = {s:{pair:Counter() for pair in edges} for s in SCOPES}
    for i, row in enumerate(refs.lines):
        scopes = ("all", "strict" if row.strict else "overlap")
        raw = {k:v[i] for k,v in streams.items()}
        units = {x:_units(row.text,x,refs.characters) for x in set(raw.values())}
        for key,text in raw.items():
            for scope in scopes:
                cells[scope][key][row.folder].update(units[text][0])
        seen = {}
        for a,b in edges:
            pair = raw[a], raw[b]
            if pair not in seen:
                x, y = pair
                seen[pair] = _events(x,y,units[x],units[y])
            for scope in scopes:
                events[scope][a,b].update(seen[pair])
    return cells, events


class _Bounds:
    """Use all 8**8 ordered draws. Cache only aggregate vectors within one score call."""

    def __init__(self):
        # Reuse each fixed draw for every numerator, denominator and method.
        self.draws = tuple((itemgetter(*choice), mass) for choice,mass in pilot.draws(FOLDERS))
        check(sum(mass for _,mass in self.draws) == FOLDERS**FOLDERS, "Incomplete bootstrap")
        self.bottoms = {}
        self.results = {}

    def interval(self, nums, dens):
        check(len(nums) == len(dens) == FOLDERS, "Missing paired folder")
        if (nums,dens) in self.results:
            return self.results[nums,dens]
        if dens not in self.bottoms:
            self.bottoms[dens] = [sum(pick(dens)) for pick,_ in self.draws]
        hist = Counter()
        for (pick, mass), denominator in zip(self.draws,self.bottoms[dens],strict=True):
            if denominator:
                hist[100 * sum(pick(nums)) / denominator] += mass
        total, seen, bounds = hist.total(), 0, []
        for value, mass in sorted(hist.items()):
            for q in (1,39):
                if 40*seen < q*total <= 40*(seen+mass):
                    bounds.append(value)
            seen += mass
        check(len(bounds) == (2 if total else 0), "Missing percentile")
        result = dict(paired_95_pp=bounds or None, undefined_draws=FOLDERS**FOLDERS-total)
        self.results[nums,dens] = result
        return result


def _sum(counters):
    """Counter addition would discard zero counts and negative differences."""
    total = Counter()
    for c in counters:
        total.update(c)
    return total


def _stats(folders):
    total = _sum(folders)
    return pilot.summary(total,total,Counter())["logical"]


def _effect(bounds, base, changes):
    """The denominator is one arm's reference count even for the factorial contrast."""
    counts, denominators, delta, intervals = {}, {}, {}, {}
    for metric,(num,den) in pilot.RATES.items():
        top = tuple(c[num] for c in changes)
        bottom = tuple(c[den] for c in base)
        counts[num] = sum(top)
        denominators[den] = sum(bottom)
        delta[metric] = 100*counts[num]/denominators[den] if denominators[den] else None
        intervals[metric] = bounds.interval(top,bottom)
    return dict(delta_counts=counts, denominators=denominators, delta_pp=delta,
                folder_ger=[c["g_err"] for c in changes],
                folder_ger_pp=[100*c["g_err"]/a["g_ref"] if a["g_ref"] else None
                               for a,c in zip(base,changes,strict=True)],
                bootstrap=dict(folders=FOLDERS, draws=FOLDERS**FOLDERS, metrics=intervals))


def _scope(cells, events, bounds, archived):
    def members(key):
        arm, method = key
        return [(arm,m) for m in SEEDS] if method == "pooled" else [key]

    def folders(keys):
        return [_sum(column) for column in zip(*(cells[key] for key in keys),strict=True)]

    def paired(a,b):
        left, right = members(a), members(b)
        if len(left) > 1 and len(right) == 1:
            right *= len(left)
        base, compared = folders(left), folders(right)
        changes = []
        for x,y in zip(base,compared,strict=True):
            diff = y.copy()
            diff.subtract(x)
            check(all(diff[den] == 0 for _,den in pilot.RATES.values()), "Unpaired denominators")
            changes.append(diff)
        transitions = _sum(events[pair] for pair in zip(left,right,strict=True))
        result = _effect(bounds,base,changes)
        check(sum(transitions[k] for k in ("more_g","fewer_g","tied_g")) == result["denominators"]["n"],
              "Incomplete pair transitions")
        for key, numerator in (("exact","exact"), ("literal","literal"), ("nfc","nfc"),
                               ("conj","conj_ok"), ("digits_ok","digits_ok"), ("value_ok","value_ok"),
                               ("invented_digits","invented_digits")):
            check(transitions[key+"_gained"] - transitions[key+"_lost"] == result["delta_counts"][numerator],
                  "Paired gains and losses do not reconcile")
        return dict(result, **transitions)

    report = {}
    for name in ("pooled", *METHODS):
        data = {arm:folders(members((arm,name))) for arm in ARMS}
        contrasts = {arm:paired(("original",name),(arm,name)) for arm in ARMS[1:]}
        interaction, writers = [], []
        for i,control in enumerate(data["original"]):
            diff = _sum((control,data["both"][i]))
            diff.subtract(data["shape"][i])
            diff.subtract(data["stroke"][i])
            interaction.append(diff)
            writers.append(dict(n=control["n"], g_ref=control["g_ref"],
                                g_err={k:v[i]["g_err"] for k,v in data.items()}))
        report[name] = dict(arms={arm:_stats(v) for arm,v in data.items()}, folders=writers,
                            contrasts=contrasts, interaction=_effect(bounds,data["original"],interaction))
    decoders = {arm:{effect:paired((arm,a),(arm,b)) for effect,(a,b) in DECODING.items()} for arm in ARMS}
    history = {}
    if archived:
        for m in ("pooled", *SEEDS):
            history[m] = dict(paired(("archived",m),("original",m)),
                              baseline=_stats(folders(members(("archived",m)))))
    return report, decoders, history


def score(refs, runs, *, archived=None):
    """Return JSON-compatible aggregates only. Every input prediction participates."""
    cells, events = _collect(refs,_streams(refs,runs,archived))
    bounds = _Bounds()
    scopes, decoding, history = {}, {}, {}
    for s in SCOPES:
        scopes[s], decoding[s], history[s] = _scope(cells[s],events[s],bounds,archived is not None)
    result = dict(primary="scopes/strict/pooled/contrasts/both/delta_pp/ger",
                  scopes=scopes, decoding=decoding)
    if archived is not None:
        result["archived"] = history
    return result
