"""Separate assignment changes from same-proposal recognition and bound conjunct alignment ties."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import os
from pathlib import Path

from . import hand_guard98_score as study

check, digest, seal = study.check, study.digest, study.seal
metrics, obs, gcer = study.metrics, study.obs, study.metrics.pilot.gcer
PROTOCOL = "d175cad579d608af7393144e7c57690ef51cbd045d12524f0126986493c78a7b"
SOURCE = "2a07161a5bc8246fd67edf440e013cb74373573ae25c813a60674257db50adb6"
SCORE = "acf7a3c77ca186a09140cd89690dd231dfdccebdfcd730678ec4571c67ac101d"
DECODED = "7a1977088333bd86f34229db334259dbc5ad2e509497e2bb6fd769979a160d2e"
PAIRS = (("base", "guard"), ("base", "learned"), ("learned", "guard"))
CLASSES = ("reph", "3+consonant", "ya-phala", "ra-phala", "other-2c")
ASSIGNMENTS = ("same", "lost", "gained", "reassigned", "neither")
PARTITIONS = ("height", "natural", "bucket")
DIRECTIONS = ("lower", "equal", "higher")
METRICS = ("n", "g_ref", "g_err", "exact", "digit_refs", "digits_ok", "value_ok", "invented_digits",
           "conj_ref", "conj_ok")


@dataclass(frozen=True)
class Paths:
    distance: int
    minimum: int
    maximum: int
    always: int
    possible: int


def optimal(left, right, target):
    """Prefix DP with a count interval and two bitsets. Never sum per-position possibilities."""
    check(type(target) is int and 0 <= target < (1 << len(left)), "Bad reference mask")
    # Entries are edit cost, minimum and maximum exact target matches, intersection and union.
    row = [(j, 0, 0, 0, 0) for j in range(len(right)+1)]
    for i, a in enumerate(left):
        current = [(i+1, 0, 0, 0, 0)]
        for j, b in enumerate(right):
            cost, lo, hi, common, possible = row[j]
            cost += a != b
            if a == b and target & (1 << i):
                lo += 1
                hi += 1
                common |= 1 << i
                possible |= 1 << i
            for d, low, high, both, either in (row[j+1], current[j]):
                if d+1 < cost:
                    cost, lo, hi, common, possible = d+1, low, high, both, either
                elif d+1 == cost:
                    lo, hi = min(lo, low), max(hi, high)
                    common &= both
                    possible |= either
            current.append((cost, lo, hi, common, possible))
        row = current
    return Paths(*row[-1])


def measure(ref, raw, chars, units, mask):
    hyp = metrics._parse(raw)
    counts = metrics.measure(ref, hyp, chars)
    observed = gcer.seg(hyp.norm)
    errors, flags = metrics.edits(units, observed, align=True)
    credited = sum(1 << i for i, ok in enumerate(flags) if ok) & mask
    paths = optimal(units, observed, mask)
    check(errors == paths.distance == counts["g_err"] and mask.bit_count() == counts["conj_ref"]
          and paths.minimum <= credited.bit_count() == counts["conj_ok"] <= paths.maximum
          and not (paths.always & ~credited or credited & ~paths.possible or paths.possible & ~mask),
          "Conjunct path disagreement")
    return counts, credited, paths


def transitions(left, right, mask):
    _, a, u = left
    _, b, v = right
    return Counter(reference=mask.bit_count(), before=(mask & a).bit_count(), after=(mask & b).bit_count(),
                   gained=(mask & b & ~a).bit_count(), lost=(mask & a & ~b).bit_count(),
                   guaranteed_gained=(mask & v.always & ~u.possible).bit_count(),
                   guaranteed_lost=(mask & u.always & ~v.possible).bit_count(),
                   before_ambiguous=(mask & u.possible & ~u.always).bit_count(),
                   after_ambiguous=(mask & v.possible & ~v.always).bit_count())


def events(left, right, mask):
    totals = transitions(left, right, mask)
    a, b = left[0], right[0]
    for prefix, (counts, _, paths) in (("before", left), ("after", right)):
        totals.update({prefix+"_"+k: int(counts[k]) for k in METRICS})
        totals[prefix+"_minimum"] = paths.minimum
        totals[prefix+"_maximum"] = paths.maximum
    for k in ("exact", "digits_ok", "value_ok", "invented_digits"):
        totals.update({k+"_gained": int(b[k] > a[k]), k+"_lost": int(b[k] < a[k])})
    totals.update(n=1, improved=int(b["g_err"] < a["g_err"]), worsened=int(b["g_err"] > a["g_err"]),
                  lower=right[2].minimum-left[2].maximum, upper=right[2].maximum-left[2].minimum)
    return totals


def category(a, b):
    if a is None:
        return "neither" if b is None else "gained"
    if b is None:
        return "lost"
    return "same" if a == b else "reassigned"


def dimension(crop, key):
    if key == "height":
        return crop["box_r"][3]-crop["box_r"][1]
    return crop[key]


def scopes(link, a, b, strict):
    yield "all"
    yield link
    if strict:
        yield "strict"
    if link != "same":
        return
    yield "same/strict" if strict else "same/complement"
    for key in PARTITIONS:
        old, new = dimension(a, key), dimension(b, key)
        direction = "lower" if new < old else "higher" if new > old else "equal"
        yield f"same/{key}/{direction}"


def reconcile(tables, classes, truth, left, right):
    for name, total in tables.items():
        check(total["after"]-total["before"] == total["gained"]-total["lost"]
              and total["guaranteed_lost"] <= total["lost"] and total["guaranteed_gained"] <= total["gained"]
              and total["lower"] <= total["after"]-total["before"] <= total["upper"],
              "Inconsistent conjunct transitions")
    for name, children in [("all", ASSIGNMENTS), ("same", ("same/strict", "same/complement")),
                           *(("same", [f"same/{part}/{d}" for d in DIRECTIONS]) for part in PARTITIONS)]:
        total = tables[name]
        check(all(sum(tables[k][field] for k in children) == value for field,value in total.items()),
              "Subsets do not cover the parent")
    for subset in ("all", "strict"):
        for method, side in ((left, "before"), (right, "after")):
            expected = truth[method][subset]["total"]
            check(all(tables[subset][side+"_"+k] == expected[k] for k in METRICS),
                  "Changed line score")
    for key in ("before", "after", "reference", "gained", "lost", "guaranteed_gained", "guaranteed_lost"):
        check(sum(c[key] for c in classes.values()) == tables["same"][key], "Missing conjunct class")


def compare(plan, records, refs, texts, left, right, truth):
    """Use annotation and proposal ordinals on the same page. Slots locate readings only."""
    tables = defaultdict(Counter)
    classes = {k: Counter() for k in CLASSES}
    chars = set(refs.characters)
    check(len(refs.lines) == len(plan.membership) == 702 and
          tuple((r.folder, r.strict) for r in refs.lines) == plan.membership, "Different linked references")
    for i, ((_, labels, inputs), row) in enumerate(zip(plan.pages, records, strict=True)):
        maps = [{j:k for k,j in plan.matches[side][i]} for side in ("v3","v5")]
        for j, index in enumerate(labels):
            if index is None:
                continue
            line = refs.lines[index]
            ref = metrics._parse(line.text)
            units = gcer.seg(ref.norm)
            masks = Counter()
            for pos, unit in enumerate(units):
                kind = gcer.conj_class(unit)
                if kind is not None:
                    check(kind in classes, "Unknown conjunct class")
                    masks[kind] |= 1 << pos
            mask = sum(masks.values())
            first, second = (mapping.get(j) for mapping in maps)
            link = category(first, second)
            results, crops = [], []
            for side, method, k in (("v3", left, first), ("v5", right, second)):
                crop = row["routes"][method]["crops"][k] if k is not None else None
                crops.append(crop)
                slot = inputs[side][k] if crop else None
                check(crop is None or (slot is not None and crop["ordinal"] == k+1), "Changed proposal")
                results.append(measure(ref, "" if slot is None else texts[slot], chars, units, mask))
            counts = events(*results, mask)
            for scope in scopes(link, *crops, line.strict):
                tables[scope].update(counts)
            if link == "same":
                for kind, bits in masks.items():
                    classes[kind].update(transitions(*results, bits))
    reconcile(tables, classes, truth, left, right)
    return dict(scopes=dict(tables), classes=classes)


def score(lab):
    protocol = Path(__file__).resolve().parents[1]/"finetune/hand_lines/PAIRED101.md"
    check(digest(protocol) == PROTOCOL and digest(Path(study.__file__)) == SOURCE, "Changed study source")
    earlier = seal.document(lab/"scores/guard98.json", SCORE)
    doc, traces = study.sealed(lab, DECODED)
    records, stats = study.crops.verify(lab, study.CROPS)
    layout = study.original.layout
    check(earlier["source"] == SOURCE and earlier["decoded"] == DECODED and earlier["crops"] == study.CROPS
          and earlier["emissions"] == doc["emissions"] and earlier["references"] == layout.SOURCE
          and earlier["inputs"] == stats["inputs"] == study.decode.INPUTS, "Changed evidence")
    pages = layout.pages.verify(lab/"hand-page67", layout.SOURCE)
    known = layout.verify(lab/"hand-layout67", obs.old.LAYOUT)
    refs = study.pilot.reference(lab)
    modes = {name:study.transport(traces, study.decode.SIZES, obs.old.COUNTS, key, refs.characters)
             for name,key in study.MODES.items()}
    results = {}
    for left, right in PAIRS:
        name = right+"_minus_"+left
        rows = []
        for page, baseline, record in zip(pages, known, records, strict=True):
            check(page["id"] == baseline["id"] == record["id"], "Changed page order")
            routes = record["routes"]
            rows.append(dict(id=page["id"], routes=dict(direct=baseline["routes"]["direct"],
                             v3=study.offset(routes[left], obs.old.COUNTS),
                             v5=study.offset(routes[right], obs.old.COUNTS))))
        plan = metrics.prepare(pages, rows)
        check(plan.geometry["v3"] == earlier["geometry"][left] and plan.geometry["v5"] == earlier["geometry"][right]
              and study.assignments(plan) == earlier["assignments"][name], "Changed geometry")
        results[name] = {mode:compare(plan, records, refs, texts, left, right, earlier["results"][mode]["routes"])
                         for mode,texts in modes.items()}
    main = results["guard_minus_base"]["prior"]["scopes"]["same"]
    return dict(protocol=PROTOCOL, source=digest(Path(__file__)), reference=SCORE, decoded=DECODED,
                results=results, geometry={k:earlier["geometry"][k] for k in study.crops.METHODS},
                upper=main["upper"], loss_with_all_alignments=main["upper"] < 0)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    args = cli.parse_args()
    obs._private(args.lab/"scores", True)
    print(study.decode.save(args.lab/"scores/paired101.json", seal.encode(score(args.lab))))
