"""Count field evidence, normalization and issue linkage in the frozen receipt review."""
import argparse
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
import os
from pathlib import Path
import re
import sys

if __package__:
    from . import reader_fields92 as audit, reader_fields92_adapter as adapter
else:
    if sys.flags.isolated:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reader_fields92 as audit
    import reader_fields92_adapter as adapter

check, encode, old = audit.check, audit.encode, audit.old
ROLES = {"receipt_number": "নম্বর", "grand_total": "মোট", "issue_date": "তারিখ"}
CONDITIONS = ("disabled", "enabled")
DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def normalized(role, literal):
    """Interpret only known generated source spellings. No proposed correction of OCR."""
    text = literal.translate(DIGITS)
    if role == "receipt_number":
        check(re.fullmatch("[0-9]+", text), "Wrong source identifier")
        return text
    if role == "grand_total":
        number = text.removeprefix("৳").removeprefix("BDT ").removeprefix("Tk ").removesuffix(" টাকা")
        check(re.fullmatch(r"[0-9]+(?:,[0-9]{3})*\.[0-9]{2}", number), "Wrong source price")
        return number.replace(",", "")
    check(role == "issue_date" and re.fullmatch(r"(?:\d{4}-\d{2}-\d{2}|\d{2}[-/.]\d{2}[-/.]\d{4})", text),
          "Wrong source date")
    parts = re.split("[-/.]", text)
    if len(parts[-1]) == 4:
        parts.reverse()
    return date(*map(int, parts)).isoformat()


def references(doc, page):
    """Reference locations are (line, word) pairs, never string lookup keys."""
    check(doc["id"] == page["id"] and doc["reference"].keys() == set(ROLES.values())
          and len(doc["roles"]) == len(page["gold"]), "Misaligned reference")
    refs = {}
    for key, name in ROLES.items():
        literal = doc["reference"][name]
        selected = [(i, r) for i, r in enumerate(doc["roles"]) if r["field"] == name]
        if literal is None:
            check(not selected, "Absent target with a role")
            refs[key] = None
        else:
            (i, role), = selected
            first, stop = role["first"], role["stop"]
            words = page["gold"][i]["words"]
            check(role["role"] == key and 0 < first < stop == len(words) and
                  literal == " ".join(w["text"] for w in words[first:]) ==
                  doc["source"][role["start"]:role["end"]], "Incomplete reference role")
            refs[key] = dict(text=literal, normalized=normalized(key, literal),
                             anchors=[(i, j) for j in range(first)], words=[(i, j) for j in range(first, stop)])
    return refs


def position(lines):
    return [((i, j), w) for i, line in enumerate(lines) for j, w in enumerate(line["words"])]


def assignment(gold, lines):
    source = dict(position(gold))
    predicted = dict(position(lines))
    projection = [dict(text=w["text"], box=w["original_box"]["bounds"]) for w in predicted.values()]
    pairs = old.match(list(source.values()), projection)
    left, right = list(source), list(predicted)
    matched = {right[j]: left[i] for j, i in pairs}
    exact = {p for p, ref in matched.items() if predicted[p]["text"] == source[ref]["text"]}
    return matched, exact


def evidence(nodes, lines):
    keys = []
    for n in nodes:
        i, j = n["line_index"], n["word_index"]
        check(type(i) is type(j) is int and 0 <= i < len(lines) and 0 <= j < len(lines[i]["words"]),
              "Out-of-bounds field evidence")
        word = lines[i]["words"][j]
        expected = dict(line_index=i, word_index=j, box=word["box"], text=word["text"],
                        script=word["script"], confidence=word["confidence"], line_confidence=lines[i]["confidence"])
        check(encode(n) == encode(expected), "Incorrect word or confidence binding")
        keys.append((i, j))
    return keys


def links(field, words, anchors, issues):
    """An explicit field ID suffices, even with a missing box or with only anchor references."""
    result = Counter(linked=int(bool(field["issues"])), inline=int(bool(field["issues"])))
    for issue in issues:
        refs = set(map(tuple, issue["refs"]))
        explicit = issue.get("field_id") == field["id"]
        if explicit or refs.intersection(words):
            result["linked"] = 1
            result["field_id" if explicit else "value_ref_only"] = 1
            result["link_"+issue["code"]] = 1
        elif refs.intersection(anchors):
            result["anchor_only"] = 1
        else:
            result["unrelated"] = 1
    return result


def field_result(role, ref, field, lines, matched, exact, issues):
    present = ref is not None
    status = field["status"]
    check(field["id"] == role and status in ("observed", "missing", "empty", "ambiguous", "invalid")
          and (status == "observed") == (field["normalized"] is not None), "Wrong field status")
    words, anchors = (evidence(field[k], lines) for k in ("words", "anchors"))
    flags = links(field, words, anchors, issues)
    observed = status == "observed"
    located = present and [matched.get(k) for k in words] == ref["words"]
    anchor = present and [matched.get(k) for k in anchors] == ref["anchors"]
    literal = present and field["text"] == ref["text"]
    raw = literal and located and all(k in exact for k in words)
    norm = present and observed and field["normalized"] == ref["normalized"]
    correct = raw and norm
    wrong = observed and not correct
    linked = bool(flags["linked"])
    result = Counter(slots=1, present=int(present), absent=int(not present), observed=int(observed),
                     unobserved_present=int(present and not observed),
                     absent_observed=int(not present and observed),
                     absent_unobserved=int(not present and not observed),
                     words=len(words), anchors=len(anchors), located=int(located), literal=int(literal),
                     anchors_located=int(anchor), anchors_exact=int(anchor and all(k in exact for k in anchors)),
                     raw=int(raw), raw_unobserved=int(raw and not observed),
                     raw_observed=int(raw and observed), normalized=int(norm),
                     correct=int(correct), correct_linked=int(correct and linked),
                     correct_unlinked=int(correct and not linked),
                     wrong=int(wrong), wrong_linked=int(wrong and linked), wrong_unlinked=int(wrong and not linked),
                     wrong_text=int(present and observed and not literal),
                     wrong_position=int(present and observed and not located),
                     wrong_normalized=int(present and observed and not norm),
                     status_missing=int(status == "missing"), status_empty=int(status == "empty"),
                     status_ambiguous=int(status == "ambiguous"), status_invalid=int(status == "invalid"))
    result.update(flags)
    for code in field["issues"]:
        result["inline_"+code] = 1
    return result


def verify_placements(page, row, lookup):
    """Check all original-frame lifts, scores and raw spellings, including words never in a field."""
    check(row.keys() == {"id", "lines", "rejected", "reports"} and row["id"] == page["id"],
          "Different page identity")
    if row["rejected"]:
        check(not row["lines"] and not row["reports"] and 0 < sum(row["rejected"].values()) <= 8,
              "Partial page survived rejection")
        return
    check(row["reports"].keys() == set(CONDITIONS), "Missing review")
    for band, line in zip(page["bands"], row["lines"], strict=True):
        _, obs, scores = lookup[band["id"]]
        top = band["bounds"][1]
        pairs = [(line, " ".join(w["text"] for w in obs["words"]), obs["extent"], scores["line_score"])]
        pairs.extend((w, o["text"], o["box"], score) for w, o, score in
                     zip(line["words"], obs["words"], scores["word_scores"], strict=True))
        for part, text, (x, y, u, v), score in pairs:
            bounds = [x, top+y, u, top+v]
            check(part["text"] == text and part["script"] == old.reader.script(text)
                  and encode(part["confidence"]) == encode(score) and part["box"]["bounds"] == bounds
                  and part["box"]["copy_version"] == page["copy"]["copy_version"]
                  and part["original_box"]["bounds"] == old.turn_box(bounds, page["clockwise"],
                                                               page["copy"]["width"], page["copy"]["height"]),
                  "Placed content differs from source")
    for key in ("extraction", "checks"):
        check(encode(row["reports"]["disabled"][key]) == encode(row["reports"]["enabled"][key]),
              "Changed field extraction or digit checks")


def page_result(refs, row, arm, matched, exact):
    result = Counter(pages=1, rejected=int(bool(row["rejected"])))
    fields = {}
    if row["rejected"]:
        for role, ref in refs.items():
            fields[role] = Counter(slots=1, rejected=1, present=int(ref is not None), absent=int(ref is None),
                                   unobserved_present=int(ref is not None), absent_unobserved=int(ref is None))
        return fields, result
    report = row["reports"][arm]
    for entry in report["issues"]:
        result["issue_"+entry["code"]] += 1
    for name in ("checks", "amount_checks"):
        for item in report.get(name, {}).get("items", []):
            result[name+"_"+item["status"]] += 1
    for role, field in zip(ROLES, report["extraction"]["fields"], strict=True):
        fields[role] = field_result(role, refs[role], field, row["lines"], matched, exact, report["issues"])
    complete = all(f["correct"] == f["present"] and not f["absent_observed"] for f in fields.values())
    result.update(complete=int(complete), complete_unlinked=int(complete and not any(
                  f["correct_linked"] for f in fields.values())),
                  wrong=int(any(f["wrong"] for f in fields.values())),
                  wrong_unlinked=int(any(f["wrong_unlinked"] for f in fields.values())),
                  page_issues=int(bool(report["issues"])), issues=len(report["issues"]))
    return fields, result


def summary(docs, pages, rows, lookup):
    by_arm = {k: defaultdict(Counter) for k in CONDITIONS}
    per_pair = {k: defaultdict(list) for k in CONDITIONS}
    changes, page_changes, placement, refused = Counter(), Counter(), Counter(), Counter()
    for doc, page, row in zip(docs, pages, rows, strict=True):
        verify_placements(page, row, lookup)
        refs = references(doc, page)
        matched, exact = assignment(page["gold"], row["lines"])
        placement.update(pages=1, lines=len(row["lines"]), source=len(position(page["gold"])),
                         placed=len(position(row["lines"])), matched=len(matched), exact=len(exact))
        refused.update(row["rejected"])
        comparison = []
        for condition in CONDITIONS:
            per_field, scores = page_result(refs, row, condition, matched, exact)
            counters = by_arm[condition]
            counters["pages"].update(scores)
            counters["pages/"+doc["kind"]].update(scores)
            per_pair[condition][doc["pair"]].append((doc["kind"], doc["member"], scores))
            for role, values in per_field.items():
                counters["fields"].update(values)
                counters["role/"+role].update(values)
                counters["kind/"+doc["kind"]].update(values)
                if doc["focus"] == ROLES[role]:
                    counters["focal/"+doc["kind"]].update(values)
            comparison.append((per_field, scores))
        (before, a), (after, b) = comparison
        for role in ROLES:
            left, right = before[role], after[role]
            for key in ("correct", "wrong", "observed", "normalized", "literal", "located", "raw"):
                check(left[key] == right[key], "Review changed raw field evidence")
            for key in ("linked", "correct_linked", "wrong_unlinked", "correct_unlinked"):
                changes[key+"_gained"] += int(left[key] < right[key])
                changes[key+"_lost"] += int(left[key] > right[key])
        for key in ("complete_unlinked", "wrong_unlinked", "page_issues"):
            page_changes[key+"_gained"] += int(a[key] < b[key])
            page_changes[key+"_lost"] += int(a[key] > b[key])
    for condition, counts in by_arm.items():
        for pair in per_pair[condition].values():
            (kind, first, a), (other, second, b) = sorted(pair, key=lambda r: r[1])
            check(kind == other and (first, second) == ("A", "B"), "Incomplete pair")
            pair_result = Counter(pairs=1, complete=int(a["complete"] and b["complete"]),
                                  complete_unlinked=int(a["complete_unlinked"] and b["complete_unlinked"]),
                                  wrong_unlinked=int(a["wrong_unlinked"] or b["wrong_unlinked"]))
            counts["pairs"].update(pair_result)
            counts["pairs/"+kind].update(pair_result)
        fields = counts["fields"]
        check(counts["pages"]["pages"] == 96 and counts["pairs"]["pairs"] == 48
              and (fields["present"], fields["absent"], fields["slots"]) == (252, 36, 288)
              and fields["wrong"] + fields["correct"] == fields["observed"]
              and fields["wrong_unlinked"] + fields["wrong_linked"] == fields["wrong"]
              and fields["correct_unlinked"] + fields["correct_linked"] == fields["correct"]
              and fields["absent_unobserved"] + fields["observed"] + fields["unobserved_present"] == 288
              and all(counts["role/"+k]["slots"] == 96 for k in ROLES)
              and all(counts["kind/"+k]["slots"] == 72 and counts["focal/"+k]["slots"] == 24
                      and counts["pairs/"+k]["pairs"] == 12 for k in old.KINDS), "Missing observations")
    check(placement["source"] == 2976, "Wrong reference population")
    if not by_arm["disabled"]["pages"]["rejected"]:
        check(placement == Counter(pages=96, lines=768, source=2976, placed=2980, matched=2976, exact=2930),
              "Changed historical assignment")
    crops = dict(attempted=768, refused=refused.total(), reasons=refused, retained=placement["lines"],
                 discarded=8*by_arm["disabled"]["pages"]["rejected"] - refused.total())
    check(crops["discarded"] >= 0 and crops["retained"] + crops["refused"] + crops["discarded"] == 768,
          "Missing crop attempts")
    return dict(methods=by_arm, field_changes=changes, page_changes=page_changes,
                placement=placement, crops=crops)


def frozen(root, receipt, source):
    audit.private(root)
    check({p.name for p in root.iterdir()} == {"records.jsonl", "summary.json"}, "Unexpected output files")
    raw = old.checked(root/"summary.json", receipt)
    meta = old.reader.parse(raw)
    check(encode(meta) == raw and meta["sources"] == audit.sources()
          and sha256(encode(meta["sources"])).hexdigest() == source and meta["archive"] == audit.PINS
          and meta["adapter"] == audit.inspect(adapter) and meta["n"] == 96, "Changed replay, archive or adapter")
    records = old.checked(root/"records.jsonl", meta["records"])
    rows = [old.reader.parse(raw) for raw in records.splitlines()]
    check(len(rows) == meta["n"] and b"".join(map(encode, rows)) == records, "Invalid record ledger")
    return rows, meta


def score(lab, reader, root, receipt, source, out):
    audit.private(out.parent)
    check(not os.path.lexists(out), "Use a new report path")
    rows, meta = frozen(root, receipt, source)
    pages, lookup = audit.verify(lab, reader)
    _, docs = old.source(lab/"receipt30")
    result = summary(docs, pages, rows, lookup)
    report = encode(dict(replay=receipt, source=source, records=meta["records"],
                         archive=meta["archive"], adapter=meta["adapter"], **result))
    with out.open("xb") as stream:
        stream.write(report)
    return sha256(report).hexdigest()


if __name__ == "__main__":
    os.umask(0o077)
    check(sys.flags.isolated and sys.dont_write_bytecode, "Use isolated mode without bytecode")
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("lab", "reader", "root", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--receipt", required=True)
    cli.add_argument("--source", required=True)
    print(score(**vars(cli.parse_args())))
