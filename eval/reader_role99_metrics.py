"""Count assigned source rows from the private role-99 replay, independent of digit equality."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product

if __package__:
    from . import reader_fields92_metrics as fields
else:
    import reader_fields92_metrics as fields

encode = fields.encode
ROLES = ("paid", "due")
OUTCOMES = ("wrong_owner", "wrong_owner_unlinked", "correct", "correct_unlinked")
STATUSES = ("observed", "ambiguous", "missing", "invalid", "empty", "unavailable")
COMPARISONS = ("agrees", "differs", "inconclusive", "absent")


def check(ok):
    if not ok:
        raise ValueError("Invalid field or comparison evidence")


def ref(node):
    i, j = node["line_index"], node["word_index"]
    check(type(i) is type(j) is int and 0 <= i < 2 and 0 <= j < 2)
    return i, j


def checks(report, lines):
    """The two comparison methods are distinct. Require the exact compared source occurrence."""
    check(report["version"] == "observations-v1" and report["extraction"]["version"] == "extraction-v1"
          and report["extraction"]["tables"] == [] and report["checks"]["method"] == "noto-digits-v1"
          and report["amount_checks"]["method"] == "printed-amount-v1")
    for issue in report["issues"]:
        check(issue["field_id"] in (*ROLES, None) and issue["cell_id"] is None)
        for pair in issue["refs"]:
            check(type(pair) is list and len(pair) == 2)
            ref(dict(line_index=pair[0], word_index=pair[1]))
        box = issue["box"]
        if box is not None:
            check(any(encode(box) == encode(word["box"]) for line in lines for word in line["words"]))
    for item in report["checks"]["items"]:
        check(ref(item)[1] == 1)
    comparisons = {}
    for item in report["amount_checks"]["items"]:
        role = item["field_id"]
        check(role in ROLES and role not in comparisons and item["cell_id"] is None
              and ref(item)[1] == 1 and item["status"] in COMPARISONS[:-1])
        comparisons[role] = item
    return comparisons


def empty_counts():
    return Counter(dict.fromkeys((
        "pages", "slots", "review_missing", "review_rejected", "transport_failed",
        "withheld", "linked", "inline", "anchor_only", "anchor_only_issues", "field_id", "value_ref_only",
        "issues", "correct", "correct_unlinked", "wrong_owner", "wrong_owner_linked",
        "wrong_owner_unlinked", "wrong_owner_same_literal", "wrong_owner_unlinked_agrees",
        "value_identity", "anchor_identity", "anchor_literal_identity", "observed_wrong_anchor",
        "missing_value", "missing_anchor", "duplicate_value", "duplicate_anchor",
        "fields_without_value", "fields_without_anchor", "observed_without_comparison",
        "amount_comparable", "wrong_owner_not_comparable",
        *("status_"+s for s in STATUSES), *("amount_"+s for s in COMPARISONS),
        *("wrong_owner_"+s for s in COMPARISONS)), 0))


def result(source, row, arm):
    """Per returned field counts and per *original* occurrence sets for the paired comparisons."""
    response = row["response"]
    report = row["reports"].get(arm)
    counts = empty_counts()
    counts.update(pages=1, slots=2)
    events = {key: set() for key in OUTCOMES}
    if report is None or report == "rejected":
        failure = ("transport_failed" if response["status"] != "ok" else
                   "review_missing" if report is None else "review_rejected")
        counts[failure] += 1
        counts.update(status_unavailable=2, withheld=2, amount_absent=2, missing_value=2, missing_anchor=2)
        return counts, events

    lines = response["lines"]
    comparisons = checks(report, lines)
    issues = report["issues"]
    counts["issues"] += len(issues)
    for issue in issues:
        counts["issue_"+issue["code"]] += 1
    assigned = Counter()
    by_role = {item["role"]: i for i, item in enumerate(source["rows"])}
    for role, field in zip(ROLES, report["extraction"]["fields"], strict=True):
        i = by_role[role]
        status = field["status"]
        observed = status == "observed"
        check(field["id"] == role and field["kind"] == "amount" and status in STATUSES[:-1]
              and observed == (field["normalized"] is not None))
        words = fields.evidence(field["words"], lines)
        anchors = fields.evidence(field["anchors"], lines)
        check(all(j == 1 for _, j in words) and all(j == 0 for _, j in anchors))
        assigned.update(words + anchors)
        check(not observed or len(words) == len(anchors) == 1)
        if len(words) == 1:
            check(encode(field["box"]) == encode(field["words"][0]["box"])
                  and field["text"] == field["words"][0]["text"])
        counts["status_"+status] += 1
        counts["withheld"] += int(not observed)
        counts["fields_without_value"] += int(not words)
        counts["fields_without_anchor"] += int(not anchors)
        linked = fields.links(field, words, anchors, issues)
        counts.update(linked)
        for issue in issues:
            refs = set(map(tuple, issue["refs"]))
            if issue["field_id"] != role and refs.intersection(anchors) and not refs.intersection(words):
                counts["anchor_only_issues"] += 1
        for code in field["issues"]:
            counts["inline_"+code] += 1

        item = comparisons.pop(role, None)
        if item is not None:
            check(observed and [ref(item)] == words)
            if "reason" in item:
                counts["amount_reason_"+item["reason"]] += 1
        comparison = item["status"] if item is not None else "absent"
        counts["amount_"+comparison] += 1
        comparable = comparison in ("agrees", "differs")
        counts["amount_comparable"] += int(comparable)
        counts["observed_without_comparison"] += int(observed and item is None)

        anchor, amount = source["rows"][i]["words"]
        value_identity, anchor_identity = words == [(i, 1)], anchors == [(i, 0)]
        literal_anchor = anchor_identity and field["anchors"][0]["text"] == anchor["text"]
        counts["value_identity"] += int(value_identity)
        counts["anchor_identity"] += int(anchor_identity)
        counts["anchor_literal_identity"] += int(literal_anchor)
        if not observed:
            continue
        owner = words[0][0]
        source_value = source["rows"][owner]["words"][1]["text"]
        check(field["text"] == source_value)
        normalized = source_value.translate(fields.DIGITS)
        check(field["normalized"] == normalized)
        counts["observed_wrong_anchor"] += int(not anchor_identity)
        if not value_identity:
            counts["wrong_owner"] += 1
            counts["wrong_owner_same_literal"] += int(field["text"] == amount["text"])
            counts["wrong_owner_"+comparison] += 1
            counts["wrong_owner_not_comparable"] += int(not comparable)
            counts["wrong_owner_linked" if linked["linked"] else "wrong_owner_unlinked"] += 1
            events["wrong_owner"].add(owner)
            if not linked["linked"]:
                counts["wrong_owner_unlinked_agrees"] += int(comparison == "agrees")
                events["wrong_owner_unlinked"].add(owner)
        elif literal_anchor:
            counts["correct"] += 1
            events["correct"].add(owner)
            if not linked["linked"]:
                counts["correct_unlinked"] += 1
                events["correct_unlinked"].add(owner)
    check(not comparisons)
    for i, (j, kind) in product(range(2), enumerate(("anchor", "value"))):
        counts["missing_"+kind] += int(not assigned[i, j])
        counts["duplicate_"+kind] += int(assigned[i, j] > 1)
    return counts, events


def transitions(before, after):
    changes = Counter(slots=2)
    for key in OUTCOMES:
        a, b = before[key], after[key]
        changes[key+"_new"] += len(b-a)
        changes[key+"_lost"] += len(a-b)
        changes[key+"_retained"] += len(a & b)
    return changes


def signature(row):
    """Ignore only transform-dependent data already checked in the two pixel frames."""
    def neutral(node):
        if type(node) is list:
            return [neutral(x) for x in node]
        if type(node) is dict:
            return {k: neutral(v) for k, v in node.items() if k not in ("copy_version", "original_box")}
        return node

    response = row["response"]
    attempts = [{k: v for k, v in a.items() if k not in ("native", "accepted_bytes")} for a in response["attempts"]]
    return sha256(encode(neutral(dict(response=dict(response, attempts=attempts),
                                      reports=row["reports"])))).hexdigest()


def account(totals, response):
    totals["contexts"] += 1
    totals["pages_"+response["status"]] += 1
    totals["pages_rejected_or_overflow"] += int(response["status"] != "ok")
    totals["planned_attempts"] += 2
    totals["attempts"] += len(response["attempts"])
    totals["unattempted"] += 2-len(response["attempts"])
    for item in response["attempts"]:
        totals["attempts_"+item["stage"]] += 1
        totals["attempts_rejected_or_overflow"] += int(item["stage"] != "accepted")
        for key in ("native_usage", "reader_usage"):
            if key in item:
                totals[key] += 1
                for kind, cost in item[key].items():
                    totals[key+"_"+kind] += cost


def summary(records, pin, arms, conditions, contexts):
    """Collapse eight presentations only after exact agreement. Otherwise retain separate outcomes."""
    check(arms == ("labels", "bounded") and conditions == ("faithful", "both", "line_only", "words_only"))
    check(len(set(contexts)) == 8 and contexts[0] == (0, "digidoc"))
    total = Counter()
    by_condition = defaultdict(Counter)
    observations, paired, shifts = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    scripts = defaultdict(Counter)
    seen, signatures, differences, events = set(), {}, [], {}
    pages = {}
    for source, row in records:
        uid, condition = source["id"], row["condition"]
        context = (row["turn"], row["issuer"])
        relation = source["relation"]
        key = uid, condition, context
        check(key not in seen and condition in conditions and context in contexts and uid == row["id"])
        seen.add(key)
        pages[uid] = relation
        account(total, row["response"])
        account(by_condition[condition], row["response"])
        sig = signature(row)
        counted = {arm: result(source, row, arm) for arm in arms}
        if context != contexts[0]:
            first = signatures[uid, condition]
            if first != sig:
                differences.append(dict(page=list(pages).index(uid), condition=condition, turn=context[0],
                                        issuer=context[1], expected=first, actual=sig,
                                        counts={arm: counted[arm][0] for arm in arms}))
            continue
        signatures[uid, condition] = sig
        for arm, (counts, outcomes) in counted.items():
            observations[relation, condition, arm].update(counts)
            events[uid, condition, arm] = outcomes
            if condition == "both":
                scripts[relation, source["script"], arm].update({
                    k: counts[k] for k in ("slots", "wrong_owner", "wrong_owner_unlinked",
                                           "wrong_owner_agrees", "wrong_owner_not_comparable")})
        paired[relation, condition].update(transitions(counted["labels"][1], counted["bounded"][1]))
    check(Counter(pages.values()) == {"distinct": 12, "equal": 12} and len(seen) == 768)
    for uid, relation in pages.items():
        for condition, arm in product(conditions[1:], arms):
            shifts[relation, condition, arm].update(
                transitions(events[uid, "faithful", arm], events[uid, condition, arm]))
    for counts in observations.values():
        check(sum(counts["status_"+s] for s in STATUSES) == 24 == counts["slots"]
              and sum(counts["amount_"+s] for s in COMPARISONS) == 24)
        counts["empty_observed_denominator"] = int(counts["status_observed"] == 0)
        counts["empty_comparable_denominator"] = int(counts["amount_comparable"] == 0)
    primary = {}
    for arm in arms:
        counts = observations["distinct", "both", arm]
        primary[arm] = {k: counts[k] for k in ("slots", "wrong_owner", "wrong_owner_unlinked",
                                              "wrong_owner_unlinked_agrees", "wrong_owner_not_comparable")}
    primary["prevented"] = paired["distinct", "both"]["wrong_owner_unlinked_lost"]
    primary["new"] = paired["distinct", "both"]["wrong_owner_unlinked_new"]
    wrong_agrees = any(x["wrong_owner_agrees"] for x in observations.values())
    retained = any(x["wrong_owner"] for (_, _, arm), x in observations.items() if arm == "bounded")
    clean_lost = sum(paired[relation, "faithful"]["correct_lost"] for relation in ("equal", "distinct"))
    clean = sum(observations[relation, "faithful", "labels"]["correct"] for relation in ("equal", "distinct"))
    missing = any(x["status_unavailable"] for x in observations.values())
    bounded = "failed" if retained or clean_lost else "incomplete" if missing or not clean else "passed"
    decision = dict(agreement_falsified=wrong_agrees, bounded=bounded, clean_correct=clean, clean_lost=clean_lost)
    return dict(study="reader-role-99-v1", receipt=pin, transport=total, by_condition=dict(by_condition),
                pages=len(pages), reference_context=list(contexts[0]), discrepancies=differences,
                comparisons=len(seen)-len(signatures), primary=None if differences else primary,
                decision=None if differences else decision,
                reference_fields={"/".join(k): v for k, v in observations.items()},
                reference_template_changes={"/".join(k): v for k, v in paired.items()},
                reference_changes_from_faithful={"/".join(k): v for k, v in shifts.items()},
                reference_both_by_script={"/".join(k): v for k, v in scripts.items()})
