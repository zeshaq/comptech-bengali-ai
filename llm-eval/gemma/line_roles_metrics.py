"""Strict receipt line choices and paired four-page comparisons. No quoted content leaves the scorer."""
from collections import Counter, defaultdict
from itertools import product
import json
from random import Random

import line_roles_control as control
from line_roles_b_prompt import FIELDS, LINES
from receipt_run import require
from score import unique_object, reject_constant

SLOTS = tuple(product(range(2), repeat=2))
REASONS = ("unique", "absent", "conflict", "duplicate")
OUTCOMES = ("correct", "invalid", "omitted", "wrong_role", "wrong_type", "false_typed", "false_untyped")
BOOTSTRAP = dict(seed=5702, draws=5000)


def parse(text):
    try:
        obj = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return None
    if (type(obj) is dict and obj.keys() == set(FIELDS) and
            all(v is None or type(v) is int and 1 <= v <= LINES for v in obj.values())):
        return obj
    return None


def literal(text, where):
    if where is None:
        return None
    return text.split("\n")[where["line"] - 1][where["start"]:where["end"]]


def assess(text, ref, answer):
    """Validate a choice by role and exact visible span. Wrong-type choices never count as abstentions."""
    expected = ref["answers"]
    truth = control.bind(text, expected)
    valid = answer is not None
    grounded = control.bind(text, answer, strict=False) if valid else {}
    decisions = {}
    for f in FIELDS:
        active = [{k: p[k] for k in ("line", "start", "end")} for p in ref["candidates"][f] if p["current"]]
        require(truth[f] == (active[0] if len(active) == 1 else None) and
                (truth[f] is None) == (ref["reasons"][f] != "unique"), "Inconsistent role evidence")
        if not valid:
            outcome = "invalid"
        elif answer[f] is None:
            outcome = "omitted" if truth[f] else "correct"
        elif truth[f] is None:
            outcome = "false_typed" if grounded[f] else "false_untyped"
        elif grounded[f] is None:
            outcome = "wrong_type"
        else:
            outcome = "correct" if (answer[f] == expected[f] and grounded[f] == truth[f] and
                                     literal(text, grounded[f]) == literal(text, truth[f])) else "wrong_role"
        decisions[f] = outcome
    return decisions, grounded


def breakouts():
    return Counter(dict.fromkeys(("n", *OUTCOMES), 0))


def totals(d):
    return {k:dict(v) for k, v in d.items()}


def summarize(pages, answers=None):
    """For the control run only the CPU parser. Keep model omissions, abstention and malformed distinct."""
    by = {key: defaultdict(breakouts) for key in
          ("reason", "field", "focus", "change", "position", "control_reason", "placement")}
    groups, statuses = defaultdict(dict), Counter(dict.fromkeys(
        ("pages", "invalid", "nonstop", "malformed", "complete", "supported", "supported_complete"), 0))
    if answers is None:
        answers = [None] * len(pages)
        cpu = True
    else:
        cpu = False
    for (page, ref), row in zip(pages, answers, strict=True):
        require(page["id"] == ref["id"], "Reordered input")
        text = page["text"]
        if cpu:
            answer, why = control.explain(text)
        else:
            parsed = parse(row["text"])
            statuses["nonstop"] += int(not row["stopped"])
            statuses["malformed"] += int(parsed is None)
            answer = parsed if row["stopped"] else None
        decisions, bound = assess(text, ref, answer)
        success = {f: d == "correct" for f, d in decisions.items()}
        full = all(success.values())
        support = any(v is not None for v in ref["answers"].values())
        statuses.update(pages=1, invalid=int(answer is None), complete=int(full), supported=int(support),
                        supported_complete=int(full and support))
        for f, decision in decisions.items():
            reason, slot = ref["reasons"][f], ref["answers"][f]
            focus = ref["target"] == f
            require(reason in REASONS, "Unknown withholding reason")
            labels = dict(reason=reason, field=f, focus="target" if focus else "unchanged")
            if focus:
                labels["change"] = ref["change"] + "-" + str(ref["state"])
            if slot is not None:
                labels["position"] = str(slot)
                labels["placement"] = "first" if slot == ref["candidates"][f][0]["line"] else "second"
            if cpu:
                labels["control_reason"] = reason + "-" + why[f]
            for name, label in labels.items():
                by[name][label].update(("n", decision))
        key = (ref["state"], ref["order"])
        group = groups[ref["group"]]
        require(key in SLOTS and key not in group, "Repeated source state")
        group[key] = (ref["target"], ref["change"], success, answer, {f: literal(text, v) for f, v in bound.items()})
    records, changes, checks = {}, defaultdict(Counter), Counter()
    for name, group in groups.items():
        require(set(group) == set(SLOTS) and len({v[:2] for v in group.values()}) == 1, "Broken source group")
        target, change = group[0, 0][:2]
        flags = tuple(group[slot][2] for slot in SLOTS)
        fields = tuple(row[f] for row in flags for f in FIELDS)
        focus = tuple(r[target] for r in flags)
        others = tuple(r[f] for r in flags for f in FIELDS if f != target)
        pages_ok = tuple(all(row.values()) for row in flags)
        records[name] = dict(groups=(all(fields),), pages=pages_ok, fields=fields, target=focus, unchanged=others)
        changes[change].update(groups=1, complete=int(all(fields)), target_all=int(all(focus)),
                               unchanged_all=int(all(others)))
        for i in (0, 1):
            # Reverse all lines within a fixed state. Track mapping even for two incorrect answers.
            _, _, a, x, left = group[i, 0]
            _, _, b, y, right = group[i, 1]
            for f in FIELDS:
                correct = a[f] and b[f]
                comparable = x is not None and y is not None
                stable = comparable and ((x[f] is None and y[f] is None) or
                         (x[f] is not None and y[f] == LINES+1-x[f] and left[f] and left[f] == right[f]))
                checks.update(order_pairs=1, order_both=int(correct), order_one=int(a[f] != b[f]),
                              order_neither=int(not (a[f] or b[f])), order_mapped=int(bool(stable)),
                              order_same_index=int(comparable and x[f] is not None and x[f] == y[f]),
                              order_unusable=int(not comparable))
                require(not correct or stable, "Unmapped correct order pair")
            # Change one role or value while preserving the order. Check the resulting binding.
            _, _, a, x, left = group[0, i]
            _, _, b, y, right = group[1, i]
            exact = a[target] and b[target]
            if exact:
                if change == "swap_values":
                    require(x[target] == y[target] and left[target] != right[target], "No value change")
                elif change == "swap_roles":
                    require(x[target] != y[target] and left[target] != right[target], "No role change")
                else:
                    require(x[target] is not None and y[target] is None, "Did not withhold")
            stable = all(a[f] and b[f] for f in FIELDS if f != target)
            changes[change].update(edit_pairs=1, target_pair=int(exact), unaffected_pair=int(stable),
                                   full_pair=int(exact and stable))
    require(len(groups) == 60 and statuses["pages"] == 240, "Incomplete panel")
    return dict(status=dict(statuses), order=dict(checks), change_pairs=totals(changes),
                **{k:totals(v) for k, v in by.items()}), records


def quantile(arr, p):
    x = p*(len(arr)-1)
    i = int(x)
    return arr[i] + (x-i)*(arr[i+1]-arr[i])


def paired(before, after):
    """One common resample of whole source groups across outcomes and comparisons."""
    names = sorted(before)
    require(before.keys() == after.keys() and len(names) == 60, "Unpaired sources")
    rng = Random(BOOTSTRAP["seed"])
    draws = [rng.choices(range(len(names)), k=len(names)) for _ in range(BOOTSTRAP["draws"])]
    out = {}
    for scope in ("groups", "pages", "fields", "target", "unchanged"):
        deltas = [[int(b)-int(a) for a,b in zip(before[k][scope], after[k][scope], strict=True)] for k in names]
        counts = Counter(n for row in deltas for n in row)
        scale = 100/counts.total()
        values = list(map(sum,deltas))
        samples = sorted(sum(values[j] for j in draw)*scale for draw in draws)
        out[scope] = dict(n=counts.total(), gained=counts[1], lost=counts[-1], delta_pp=scale*sum(values),
                          paired_95_pp=[quantile(samples, p) for p in (.025, .975)])
    return out
