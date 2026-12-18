"""Score original strings, target roles, line evidence and counterfactual receipt pairs."""
from collections import Counter, defaultdict
import json
import random

from cases import FIELDS
from field_check import parse_source
from score import parse_receipt, reject_constant, span, unique_object


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def parse(mode, text):
    """Keep malformed JSON, schema errors and missing values distinct."""
    if mode != "cited":
        value, reason = parse_receipt(text)
        return value, {}, reason
    try:
        obj = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return None, {}, "invalid_json"
    if not isinstance(obj, dict) or obj.keys() != set(FIELDS):
        return None, {}, "invalid_schema"
    answer, lines = {}, {}
    for k, v in obj.items():
        if v is None:
            answer[k] = None
        elif (isinstance(v, dict) and set(v) == {"মান", "লাইন"} and type(v["লাইন"]) is int
              and v["লাইন"] >= 1 and isinstance(v["মান"], str) and v["মান"].strip()):
            answer[k], lines[k] = v["মান"], v["লাইন"]
        else:
            return None, {}, "invalid_schema"
    return answer, lines, None


def locate(text, value, line=None):
    """Return the unique quote within a cited line, or anywhere on one source line if uncited."""
    if not value or any(c in value for c in "\r\n"):
        return None
    lines = text.split("\n")
    if line is None:
        offset = span(text, value)
        if offset is None:
            return None
        line = text.count("\n", 0, offset[0]) + 1
    if type(line) is not int or not 1 <= line <= len(lines):
        return None
    position = span(lines[line - 1], value)
    return None if position is None else dict(line=line, start=position[0], end=position[1])


def score_doc(doc, ref, mode, output):
    """Never consult expected roles while parsing or locating a quote."""
    text = doc["text"]
    if mode == "parser":
        result, reason = parse_source(text)
        lines, stopped = {}, True
        reason = "referred" if reason else None
    else:
        stopped = output["stopped"]
        result, lines, reason = parse(mode, output["text"])
    valid = stopped and reason is None
    observations = {key: locate(text, value, lines.get(key)) for key, value in (result or {}).items()
                    if value is not None}
    fields = {}
    for key in FIELDS:
        expected = ref["answers"][key]
        value = result[key] if valid else None
        location = observations.get(key)
        literal = valid and value == expected
        evidence = literal and (expected is None or location in ref["evidence"][key])
        present = expected is not None
        filled = valid and value is not None
        multiple = len(ref["evidence"][key]) > 1
        field = dict(fields=1, present=present, absent=not present, literal=literal, evidence=evidence,
                     repeated=multiple, first_repeated=multiple and evidence and location == ref["evidence"][key][0],
                     later_repeated=multiple and evidence and location != ref["evidence"][key][0],
                     unscorable=not valid, null_ok=valid and not present and not filled,
                     false_fill=filled and not present, false_quote=filled and not present and location is not None,
                     omitted=valid and present and not filled,
                     wrong_value=filled and present and value != expected, claimed=filled,
                     located=filled and location is not None,
                     off_target_span=filled and location is not None and location not in ref["evidence"][key],
                     valid_source_wrong_value=filled and location is not None and not literal,
                     literal_unlocated=filled and literal and not evidence)
        fields[key] = {name: int(event) for name, event in field.items()}
    stats = Counter(docs=1, valid=int(valid), capped=int(not stopped))
    if reason:
        stats[reason] += 1
    for events in fields.values():
        stats.update(events)
    stats["exact"] = int(stats["literal"] == len(FIELDS))
    stats["linked"] = int(stats["evidence"] == len(FIELDS))
    stats["all_quotes_located"] = int(valid and stats["located"] == stats["claimed"] > 0)
    stats["located_but_wrong"] = int(stats["all_quotes_located"] and not stats["exact"])
    return stats, fields[ref["target"]]


def pair_score(a, b):
    left, lt = a
    right, rt = b
    return Counter(pairs=1, both_exact=left["exact"] * right["exact"],
                   both_linked=left["linked"] * right["linked"], target_literal=lt["literal"] * rt["literal"],
                   target_evidence=lt["evidence"] * rt["evidence"],
                   b_target_absent=rt["absent"], b_target_false_fill=rt["false_fill"],
                   b_target_invalid=rt["unscorable"], b_target_quote=rt["false_quote"],
                   b_target_null_ok=rt["null_ok"])


def summarize(docs, refs, mode, rows):
    cohorts, pairs = defaultdict(Counter), defaultdict(dict)
    for doc, ref, row in zip(docs, refs, rows, strict=True):
        check(doc["id"] == ref["id"] and ref["member"] not in pairs[ref["pair"]], "Unpaired document")
        result = score_doc(doc, ref, mode, row)
        pairs[ref["pair"]][ref["member"]] = (ref, result)
        for name in ("all", "slice/" + ref["slice"], "kind/" + ref["kind"], "target/" + ref["target"]):
            cohorts[name].update(result[0])
    groups = {}
    for key, members in pairs.items():
        check(set(members) == {"a", "b"}, "Incomplete role pair")
        ref, a = members["a"]
        other, b = members["b"]
        check(all(ref[k] == other[k] for k in ("slice", "kind", "target")), "Misaligned roles")
        counts = pair_score(a, b)
        for name in ("all", "slice/" + ref["slice"], "kind/" + ref["kind"], "target/" + ref["target"]):
            cohorts[name].update(counts)
        if ref["slice"] == "core":
            groups[key] = counts
    return dict(cohorts), groups


def paired(left, right, draws=2000):
    """Resample the complete core pairs. Return signed changes in percentage points."""
    check(left.keys() == right.keys() and len(left) > 0, "Mismatched cohorts")
    result = {}
    for metric in ("both_exact", "both_linked", "target_literal", "target_evidence"):
        delta = [right[k][metric] - left[k][metric] for k in sorted(left)]
        n = len(delta)
        rng = random.Random(1217)
        sample = sorted(sum(rng.choices(delta, k=n))*100/n for _ in range(draws))
        result[metric] = dict(pairs=n, gained=delta.count(1), lost=delta.count(-1), pp=sum(delta)*100/n,
                              paired_95_pp=[sample[(draws-1)*25//1000], sample[(draws*975-1)//1000]])
    return result
