"""Strict page evidence, paired edits and whole-group uncertainty on sealed study-71 answers."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from random import Random

from line_roles_metrics import FIELDS, OUTCOMES, REASONS, SLOTS, assess, literal, parse, breakouts
from receipt_run import require

TRANSITIONS = {
    "swap_roles": ("unique", "unique"), "swap_values": ("unique", "unique"),
    "withdraw": ("unique", "absent"), "reinstate": ("absent", "unique"),
    "create_conflict": ("unique", "conflict"), "resolve_conflict": ("conflict", "unique"),
    "create_duplicate": ("unique", "duplicate"), "resolve_duplicate": ("duplicate", "unique"),
}


@dataclass(frozen=True)
class Status:
    target: str
    change: str
    decisions: dict
    reasons: dict
    truth: dict
    answer: dict | None
    values: dict

    def correct(self, field):
        return self.decisions[field] == "correct"

    def selected(self, field):
        return self.answer is not None and self.answer[field] is not None

    def full(self):
        return all(map(self.correct, FIELDS))


def choices(generated):
    result, stats = [], Counter(capped=0, malformed=0, invalid=0)
    for row in generated:
        parsed = parse(row["text"])
        accepted = parsed if row["stopped"] else None
        stats.update(capped=int(not row["stopped"]), malformed=int(parsed is None), invalid=int(accepted is None))
        result.append(accepted)
    return result, stats


def inspect(pages, answers):
    groups = defaultdict(dict)
    tables = {k:defaultdict(breakouts) for k in ("by_reason", "by_field", "by_field_reason", "by_position",
                                                   "by_focus", "by_equal_literal", "by_unedited_state")}
    pages_ok = Counter(pages=0, complete=0, invalid=0)
    for (page, ref), answer in zip(pages, answers, strict=True):
        text = "\n".join(page["lines"])
        require(page["id"] == ref["id"] and (answer is None or
                parse(json.dumps(answer)) is not None), "Mismatched or unparsed decision")
        outcomes, bound = assess(text, ref, answer)
        item = Status(ref["target"], ref["change"], outcomes, ref["reasons"], ref["answers"], answer,
                      {f:literal(text, b) for f, b in bound.items()})
        group, slot = groups[ref["group"]], (ref["state"], ref["order"])
        require(slot in SLOTS and slot not in group, "Unexpected or repeated state")
        group[slot] = item
        pages_ok.update(pages=1, complete=int(item.full()), invalid=int(answer is None))
        for f in FIELDS:
            reason = item.reasons[f]
            labels = dict(by_reason=reason, by_field=f, by_field_reason=f+"/"+reason,
                          by_focus="edited" if item.target == f else "untouched")
            if item.target != f:
                labels["by_unedited_state"] = str(ref["state"])
            if reason == "unique":
                labels["by_position"] = str(item.truth[f])
                a, b = (literal(text, c) for c in ref["candidates"][f])
                labels["by_equal_literal"] = "equal" if a == b else "unequal"
            require(reason in REASONS and item.decisions[f] in OUTCOMES, "Unknown status")
            for key, category in labels.items():
                tables[key][category].update(("n", item.decisions[f]))
    return groups, dict(status=pages_ok, **tables)


def reversal(a, b):
    """A mapped null can still be an omission. Count correctness separately from consistency."""
    out = Counter()
    for f in FIELDS:
        gt = a.truth[f]
        require(b.truth[f] == (None if gt is None else 9-gt), "Invalid reverse answer")
        comparable = a.answer is not None and b.answer is not None
        mapped = comparable and (a.answer[f] is None and b.answer[f] is None or
                 a.selected(f) and b.answer[f] == 9-a.answer[f] and a.values[f] is not None
                 and a.values[f] == b.values[f])
        exact = a.correct(f) and b.correct(f)
        require(not exact or mapped, "Unmapped correct reverse pair")
        out.update(pairs=1, both=int(exact), one=int(a.correct(f) != b.correct(f)),
                   neither=int(not (a.correct(f) or b.correct(f))), mapped=int(mapped),
                   unusable=int(not comparable), same_line=int(comparable and a.selected(f)
                   and a.answer[f] == b.answer[f]))
    return out


def edit(a, b):
    f = a.target
    same = [j for j in FIELDS if j != f]
    require((a.target, a.change) == (b.target, b.change)
            and TRANSITIONS.get(a.change) == (a.reasons[f], b.reasons[f])
            and all(a.truth[j] == b.truth[j] and a.reasons[j] == b.reasons[j] for j in same),
            "Different change or unstable reference")
    exact = a.correct(f) and b.correct(f)
    other = [a.correct(j) and b.correct(j) for j in same]
    valid = a.answer is not None and b.answer is not None
    if a.change in ("swap_values", "swap_roles"):
        require(a.truth[f] is not None and b.truth[f] is not None and
                (a.truth[f] == b.truth[f]) == (a.change == "swap_values"), "Bad exchange")
        reacts = valid and a.selected(f) and b.selected(f) and a.values[f] and b.values[f] and (
                 (a.answer[f] == b.answer[f]) == (a.change == "swap_values") and a.values[f] != b.values[f])
    else:
        require((a.truth[f] is None) != (b.truth[f] is None), "No withholding transition")
        reacts = valid and (a.truth[f] is None) == (a.answer[f] is None) and (
                  b.truth[f] is None) == (b.answer[f] is None)
    require(not exact or reacts, "Missing reaction on exact answer")
    typed = reacts and all(not item.selected(f) or item.values[f] is not None for item in (a,b))
    return Counter(pairs=1, target_exact=int(exact), full_pair=int(exact and all(other)),
                   direction=int(bool(reacts)), typed_direction=int(bool(typed)),
                   others_exact=int(all(other)), other_fields=sum(other),
                   target_one=int(a.correct(f) != b.correct(f)), unusable=int(not valid))


def summarize(pages, answers):
    groups, report = inspect(pages, answers)
    core, order, changes, overall = {}, Counter(), defaultdict(Counter), Counter()
    for name, g in groups.items():
        require(set(g) == set(SLOTS) and len({(v.target,v.change) for v in g.values()}) == 1,
                "Incomplete group")
        items = [g[slot] for slot in SLOTS]
        target, change = items[0].target, items[0].change
        full = all(row.full() for row in items)
        support = sum(row.correct(f) and row.truth[f] is not None for row in items for f in FIELDS)
        false = tuple(row.truth[f] is None and row.selected(f) for row in items for f in FIELDS)
        core[name] = dict(full=full, pages=sum(row.full() for row in items), supported=support, false=false)
        counts = Counter(groups=1, complete=int(full), target_all=int(all(row.correct(target) for row in items)),
                         others_all=int(all(row.correct(f) for row in items for f in FIELDS if f != target)))
        for i in (0,1):
            order.update(reversal(g[i,0], g[i,1]))
            counts.update(edit(g[0,i], g[1,i]))
        changes[change].update(counts)
        overall.update(counts)
    reasons = report["by_reason"]
    false_total = sum(sum(row["false"]) for row in core.values())
    require(false_total == sum(d["false_typed"]+d["false_untyped"] for d in reasons.values())
            and sum(row["supported"] for row in core.values()) == reasons["unique"]["correct"],
            "Different decision totals")
    report["status"].update(dict(supported=reasons["unique"]["correct"], false_assertions=false_total,
                                 fields=sum(d["correct"] for d in reasons.values())))
    report.update(order=order, edits=overall, changes=changes)
    return report, core


def paired(left, right):
    groups = sorted(left)
    require(len(groups) == 96 and left.keys() == right.keys(), "Broken pairing")
    diff = [int(right[k]["full"])-int(left[k]["full"]) for k in groups]
    false = [int(b)-int(a) for k in groups for a,b in zip(left[k]["false"], right[k]["false"], strict=True)]
    rng = Random(7101)
    counts = sorted(sum(rng.choice(diff) for _ in range(len(groups))) for _ in range(5000))
    return dict(groups=len(groups), gains=diff.count(1), losses=diff.count(-1), delta_pp=sum(diff)*100/96,
                lower_pp=counts[124]*100/96, upper_pp=counts[4874]*100/96, extra_false=sum(false),
                new_false=false.count(1), removed_false=false.count(-1),
                passes=counts[124] > 0 and sum(false) <= 0,
                passes_without_any_new_false=counts[124] > 0 and 1 not in false)
