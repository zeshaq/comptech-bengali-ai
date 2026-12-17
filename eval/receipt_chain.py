"""CPU-only aggregate comparison on paired receipts. Never modify or repair any reading."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import printed_evidence as geometry
import receipt_pages_text as fixture
from receipt_pages_text import FIELDS, digest, require
import gcer
import field_check
import role_review
import score

PINS = {
    gcer: "f66f744e2987b738f0628bdec4e56ad9d571787872e162253626c025e039933e",
    field_check: "04237262be012ba1332396d8872f3a8672a91010e009dd6c6aa515472bd81b4f",
    role_review: "a747a5d151a9dcf5e5bdc20d5cbaeb2d4568ce57e7fc22d553881563f2ad638a",
    score: "31d171c2a9e205897432f1df11acf1eb2997bc7ae4beeb2686ce0656c9e35723",
    geometry: "75b9d83b40c6702fc10a3a64f2ba2c36299db57574068e8f487c3eadc5a9ffd8",
}
VIEWS = ("source", "ocr")
TARGETS = {role: f for f, (role, _) in zip(FIELDS, fixture.TARGET, strict=True)}
OTHER = {r for r, _ in fixture.OTHER} | {r for group in fixture.DISTRACTORS for r, _ in group}


def ocr_text(document, by_id):
    """Preserve every empty word, empty line and separator in the actual input."""
    return "\n".join(" ".join(w["text"] for w in by_id[key]["words"]) for key in document["lines"])


def sum_counts(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    return total


def read_line(ref, obs):
    width, height = ref["width"], ref["height"]
    gold, words = ref["words"], obs["words"]
    require(obs.keys() == {*geometry.IDENTITY, "words", "gaps", "contrast", "extent"}
            and all(type(obs[k]) is type(ref[k]) and obs[k] == ref[k] for k in geometry.IDENTITY),
            "incorrect or misordered observation")
    require(isinstance(words, list) and len(words) <= 256
            and all(geometry.valid_word(w, width, height) for w in words), "invalid observed words")
    require(1 <= len(gold) <= 6 and all(w["text"] and geometry.valid_word(dict(w, score=1), width, height)
                                        for w in gold)
            and ref["label"] == " ".join(w["text"] for w in gold), "invalid line reference")
    # Reuse the exact text-blind IoU assignment, without NFC-folding the recognition.
    line = geometry.reading(dict(ref, blank=False), "ok", words)
    counts, assigned = line["counts"], line["assigned"]
    a = [w["text"] for w in gold]
    b = [w["text"] for w in words]
    counts["word_edits"] = gcer.levenshtein_ops(a, b)[0]
    counts["position_errors"] = len(a) - counts["localized_exact"]
    counts["digit_ref"] = sum(len(geometry.digits(w)) for w in a)
    counts["digit_emitted"] = sum(len(geometry.digits(w)) for w in b)
    counts["extra_digit_count"] = counts["digit_emitted"] - sum(len(geometry.digits(w)) for w in assigned.values())
    counts["missing_digit_count"] = sum(len(geometry.digits(w)) for i, w in enumerate(a) if i not in assigned)
    # Each missing slot costs all its digits. Spurious digits cannot cancel a deletion at another position.
    counts["digit_edits"] = counts["digit_value_edits"] = counts["extra_digit_count"]
    for i, token in enumerate(a):
        x, y = geometry.digits(token), geometry.digits(assigned.get(i, ""))
        counts["digit_edits"] += gcer.levenshtein_ops(x, y)[0]
        counts["digit_value_edits"] += gcer.levenshtein_ops(geometry.values(x), geometry.values(y))[0]
    return dict(line, gold=a, emitted=b)


@dataclass(frozen=True)
class Slot:
    field: str | None
    role_exact: bool
    value_located: bool
    value_exact: bool
    ordered: bool
    literal: str | None
    unique: bool

    @property
    def supported(self):
        return self.role_exact and self.ordered and self.unique


@dataclass
class View:
    text: str
    fields: dict
    quotes: dict


def inspect_document(doc, lines, raw):
    """Create scoring-only slots. Unmatched and extra regions cannot certify a role."""
    original = doc["source"]
    require(original == "\n".join(" ".join(lines[k]["gold"]) for k in doc["lines"])
            and set(doc["reference"]) == set(FIELDS), "wrong document reconstruction or schema")
    fields, quotes, values = {}, {}, []
    offset = presented = 0
    for key, role in zip(doc["lines"], doc["roles"], strict=True):
        line = lines[key]
        a, b = line["gold"], line["emitted"] if raw is not None else line["gold"]
        field = role["field"]
        if role["role"] == "heading":
            require(all(role[k] is None for k in ("field", "start", "end", "first", "stop")), "invalid heading")
        else:
            first, stop = role["first"], role["stop"]
            require((role["role"] in TARGETS or role["role"] in OTHER)
                    and field == TARGETS.get(role["role"]) and type(first) is type(stop) is int
                    and 0 < first < stop == len(a), "invalid field role")
            start = offset + len(" ".join(a[:first])) + 1
            end = offset + len(" ".join(a))
            target = " ".join(a[first:stop])
            require((start, end) == (role["start"], role["end"]) and original[start:end] == target,
                    "wrong literal span")
            values.append(target)
            hits = line["hits"] if raw is not None else [True] * len(a)
            ordered = raw is None or bool(line["counts"]["line_ordered"])
            located = raw is None or all(i in line["assigned"] for i in range(first, stop))
            # Only a full position-preserving line has a known literal at this role.
            literal = " ".join(b[first:stop]) if ordered and all(b[first:stop]) else None
            location = [presented + len(" ".join(b[:first])) + 1, presented + len(" ".join(b))]
            text = original if raw is None else raw
            unique = literal is not None and score.span(text, literal) == location
            slot = Slot(field, all(hits[:first]), located, all(hits[first:stop]), ordered, literal, unique)
            if unique:
                quotes[literal] = slot
            if field is not None:
                require(field not in fields and doc["reference"][field] == target
                        and score.span(original, target) == [start, end], "wrong or repeated requested value")
                fields[field] = slot
        offset += len(" ".join(a)) + 1
        presented += len(" ".join(b)) + 1
    require(set(fields) == {f for f, v in doc["reference"].items() if v is not None}
            and len(values) - len(set(values)) == int(doc["duplicate"]), "incorrect presence or duplicate flag")
    return View(original if raw is None else raw, fields, quotes)


def check_pairs(docs, lines):
    require(docs and len(docs) % 2 == 0 and len({d["id"] for d in docs}) == len(docs)
            and len({d["pair"] for d in docs}) == len(docs) // 2, "incomplete or repeated pairs")
    for a, b in zip(docs[::2], docs[1::2], strict=True):
        require((a["member"], b["member"]) == ("A", "B") and a["kind"] in fixture.KINDS
                and a["focus"] in FIELDS and type(a["duplicate"]) is bool
                and all(a[k] == b[k] for k in ("pair", "kind", "focus", "duplicate", "style",
                                               "changed_line", "changed_word")), "wrong pair or order")
        i, j = a["changed_line"], a["changed_word"]
        changed = [n for n, (x, y) in enumerate(zip(a["lines"], b["lines"], strict=True)) if x != y]
        require(type(i) is type(j) is int and changed == [i], "changed control crop")
        s, t = (lines[d["lines"][i]]["gold"] for d in (a, b))
        require([n for n, (x, y) in enumerate(zip(s, t, strict=True)) if x != y] == [j], "wrong focal word")
        diff = {f for f in FIELDS if a["reference"][f] != b["reference"][f]}
        require(diff == ({a["focus"]} if a["kind"] in ("role", "value") else set()), "wrong focus effect")
        for d in (a, b):
            absent = a["kind"] == "absent" or a["kind"] == "role" and d is b
            require({f for f, v in d["reference"].items() if v is None} == ({d["focus"]} if absent else set()),
                    "wrong missing field")


def digit_comparison(want, got):
    """Describe emitted values separately from geometry errors and absent answers."""
    if want is None or got is None:
        return Counter(digit_comparable=0, digit_same=0, digit_script_only=0, digit_value_changed=0,
                       dropped_leading_zero=0)
    a, b = geometry.digits(want), geometry.digits(got)
    x, y = geometry.values(a), geometry.values(b)
    return Counter(digit_comparable=1, digit_same=int(a == b), digit_script_only=int(a != b and x == y),
                   digit_value_changed=int(x != y), dropped_leading_zero=int(len(x) > 1 and x[0] == 0 and x[1:] == y))


def ocr_metrics(docs, lines, views):
    fields = defaultdict(Counter)
    receipts = Counter()
    for d, v in zip(docs, views, strict=True):
        rows = [lines[key]["counts"] for key in d["lines"]]
        receipts.update(rows=1, exact=int(v.text == d["source"]),
                        positioned_exact=int(all(r["line_joint"] for r in rows)),
                        surviving=int(all(s.supported and s.value_exact for s in v.fields.values())))
        for field, slot in v.fields.items():
            fields[field].update(digit_comparison(d["reference"][field], slot.literal))
            fields[field].update(present=1, role_positioned=int(slot.role_exact),
                                 value_located=int(slot.value_located), value_positioned=int(slot.value_exact),
                                 unique_original=int(score.span(v.text, d["reference"][field]) is not None),
                                 role_quote=int(slot.supported), surviving=int(slot.supported and slot.value_exact))
    changed = defaultdict(Counter)
    for a, b in zip(docs[::2], docs[1::2], strict=True):
        i, j = a["changed_line"], a["changed_word"]
        x, y = (lines[d["lines"][i]] for d in (a, b))
        values = [z["assigned"].get(j) for z in (x, y)]
        stable = [n for n in range(len(x["gold"])) if n != j]
        changed[a["kind"]].update(pairs=1, both_located=int(None not in values),
                                  both_exact=int(x["hits"][j] and y["hits"][j]),
                                  read_change=int(all(values) and values[0] != values[1]),
                                  unchanged_positions=len(stable),
                                  controls_both_exact=sum(x["hits"][n] and y["hits"][n] for n in stable))
    return dict(distinct=geometry.summary(sum_counts(r["counts"] for r in lines.values())),
                occurrences=geometry.summary(sum_counts(lines[k]["counts"] for d in docs for k in d["lines"])),
                receipts=receipts, by_field=dict(fields), edited_word=dict(changed))


def field_result(field, expected, view, answer):
    present = expected is not None
    position = view.fields.get(field)
    survives = bool(position and position.supported and position.value_exact)
    returned = answer is not None
    value = answer[field] if returned else None
    filled = value is not None
    unique = filled and score.span(view.text, value) is not None
    quoted = view.quotes.get(value)
    actual_role = bool(quoted and quoted.supported)
    role_copy = actual_role and quoted.field == field
    exact = returned and expected == value
    return Counter(
        **digit_comparison(expected, value), fields=1, present=int(present), absent=int(not present), unavailable=int(not returned),
        unavailable_absent=int(not returned and not present), correct_null=int(exact and not present),
        missing_value=int(returned and present and not filled), wrong_value=int(present and filled and not exact),
        false_fill=int(not present and filled), filled=int(filled), unique=int(unique),
        unsupported=int(filled and value not in view.text), ambiguous=int(filled and not unique and value in view.text),
        wrong_role=int(actual_role and not role_copy), unique_unverified=int(unique and not actual_role),
        role_copy=int(role_copy), corrupt_copy=int(role_copy and not exact),
        exact=int(exact), unique_exact=int(exact and (not present or unique)),
        evidence_exact=int(exact and (not present or role_copy)),
        exact_without_role=int(exact and present and not role_copy),
        exact_without_quote=int(exact and present and not unique),
        surviving=int(survives), surviving_exact=int(survives and exact))


@dataclass
class Outcome:
    answer: dict | None
    fields: dict
    receipts: Counter
    reviews: dict


def outcome(doc, view, row):
    if row is None:  # Independent deterministic extractor.
        answer, reason = field_check.parse_source(view.text)
        reviews, stats = {"parser": reason}, Counter()
    else:
        cap = score.limit("receipts")
        require(row.keys() == {"key", "tokens", "text", "stopped"} and row["key"] == doc["id"]
                and isinstance(row["text"], str) and type(row["stopped"]) is bool
                and type(row["tokens"]) is int and 0 < row["tokens"] <= cap
                and (row["stopped"] or row["tokens"] == cap), "invalid or unpaired receipt output")
        raw, stopped = row["text"], row["stopped"]
        parsed, error = score.parse_receipt(raw)
        answer = parsed if stopped else None
        stats = Counter(tokens=row["tokens"], caps=int(not stopped), schema=int(error is None),
                        invalid_json=int(error == "invalid_json"), invalid_schema=int(error == "invalid_schema"))
        reviews = dict(role=role_review.review_reason(view.text, raw, stopped),
                       agreement=field_check.assess(view.text, raw, stopped)[1])

    # The frozen review decisions above have no access to gold annotations.
    fields = {f: field_result(f, doc["reference"][f], view, answer) for f in FIELDS}
    complete = all(r["absent"] or r["surviving"] for r in fields.values())
    stats.update(rows=1, returned=int(answer is not None), surviving=int(complete))
    for key in ("exact", "unique_exact", "evidence_exact"):
        stats[key] = int(all(r[key] for r in fields.values()))
    stats["surviving_exact"] = int(complete and stats["exact"])
    return Outcome(answer, fields, stats, reviews)


def review(results, gate):
    counts, reasons = Counter(), Counter()
    for result in results:
        reason = result.reviews[gate]
        retained = reason is None
        if reason:
            reasons[reason] += 1
        stats = result.receipts
        counts.update(rows=1, retained=int(retained), referred=int(not retained),
                      retained_exact=int(retained and stats["exact"]),
                      retained_error=int(retained and not stats["exact"]),
                      referred_exact=int(not retained and stats["exact"]),
                      referred_error=int(not retained and not stats["exact"]),
                      retained_evidence_exact=int(retained and stats["evidence_exact"]))
    return dict(counts=counts, first_reason=reasons)


def pair_counts(doc, left, right):
    hits = left.receipts["exact"] + right.receipts["exact"]
    f = doc["focus"]
    both = left.answer is not None and right.answer is not None
    change = doc["kind"] in ("value", "role")
    seen = both and left.answer[f] != right.answer[f]
    exact = bool(left.fields[f]["exact"] and right.fields[f]["exact"])
    return Counter(pairs=1, both_returned=int(both), both_exact=int(hits == 2), one_exact=int(hits == 1),
                   focus_absent=left.fields[f]["absent"] + right.fields[f]["absent"],
                   focus_false_fill=left.fields[f]["false_fill"] + right.fields[f]["false_fill"],
                   neither_exact=int(not hits), expected_change=int(change), observed_change=int(seen),
                   both_evidence_exact=int(left.receipts["evidence_exact"] and right.receipts["evidence_exact"]),
                   focus_exact_both=int(exact), change_exact=int(change and exact),
                   missed_change=int(change and both and not seen),
                   spurious_change=int(not change and seen), stable_exact=int(not change and exact),
                   nonfocus_changed=int(both and any(left.answer[k] != right.answer[k] for k in FIELDS if k != f)))


def totals(docs, results):
    groups = defaultdict(Counter)
    for i in range(0, len(docs), 2):
        doc = docs[i]
        counts = pair_counts(doc, results[i], results[i + 1])
        for group in ("all", doc["kind"], "repeated" if doc["duplicate"] else "distinct", doc["focus"]):
            groups[group].update(counts)
    by_field = {f: sum_counts(r.fields[f] for r in results) for f in FIELDS}
    return dict(receipts=sum_counts(r.receipts for r in results), fields=sum_counts(by_field.values()),
                by_field=by_field, pairs=dict(groups),
                reviews={gate: review(results, gate) for gate in results[0].reviews})


def shift(before, after):
    counts = Counter()
    for a, b in zip(before, after, strict=True):
        lost, gained = a["exact"] and not b["exact"], b["exact"] and not a["exact"]
        counts.update(n=1, both_exact=int(a["exact"] and b["exact"]), lost=int(lost), gained=int(gained),
                      neither_exact=int(not a["exact"] and not b["exact"]),
                      lost_despite_survival=int(lost and b["surviving"]),
                      evidence_lost=int(a["evidence_exact"] and not b["evidence_exact"]),
                      evidence_gained=int(b["evidence_exact"] and not a["evidence_exact"]))
    return counts


def joint(results):
    for a, b in zip(results[::2], results[1::2], strict=True):
        yield {k: a.receipts[k] and b.receipts[k] for k in ("exact", "evidence_exact", "surviving")}


def method(docs, views, outputs=None):
    require(outputs is None or outputs.keys() == set(VIEWS), "expected both receipt views")
    results = {}
    for name in VIEWS:
        rows = [None] * len(docs) if outputs is None else outputs[name]
        require(isinstance(rows, list) and (outputs is None or all(isinstance(r, dict) for r in rows)),
                "expected complete model outputs")
        results[name] = [outcome(d, view, row) for d, view, row in zip(docs, views[name], rows, strict=True)]
    left, right = (results[k] for k in VIEWS)
    by_field = {f: shift((a.fields[f] for a in left), (b.fields[f] for b in right)) for f in FIELDS}
    delta = dict(receipts=shift((a.receipts for a in left), (b.receipts for b in right)),
                 pairs=shift(joint(left), joint(right)),
                 fields=sum_counts(by_field.values()), by_field=by_field)
    return dict(source=totals(docs, left), ocr=totals(docs, right), transition=delta)


def compare(refs, documents, observations, outputs):
    """Input binding and hardware provenance are caller responsibilities. Return only aggregates."""
    fixture.contract()
    require(all(digest(Path(module.__file__).read_bytes()) == checksum for module, checksum in PINS.items()),
            "changed parser, review, scorer or geometry")
    require(isinstance(outputs, dict) and outputs
            and all(isinstance(k, str) and k and isinstance(v, dict) for k, v in outputs.items()),
            "missing model comparisons")
    lines = {r["id"]: read_line(r, o) for r, o in zip(refs, observations, strict=True)}
    require(len(lines) == len(refs) and set(lines) == {k for d in documents for k in d["lines"]},
            "repeated or unused crop, or unknown line")
    check_pairs(documents, lines)
    by_id = {o["id"]: o for o in observations}
    views = dict(source=[inspect_document(d, lines, None) for d in documents],
                 ocr=[inspect_document(d, lines, ocr_text(d, by_id)) for d in documents])
    return dict(ocr=ocr_metrics(documents, lines, views["ocr"]), deterministic=method(documents, views),
                models={name: method(documents, views, rows) for name, rows in outputs.items()})
