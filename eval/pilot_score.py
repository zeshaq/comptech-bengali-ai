"""Offline word, complete-page and numeric accounting. Never decides release eligibility.

References define the immutable roster. A missing prediction receives no
credit and no visible failure notice. All other invalid inputs stop scoring.
Use strictly verified caller-visible notice scopes from a separate evidence
check. Do not put document IDs or individual readings in the public output.
"""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import unicodedata

if __package__:
    from . import numeric_safety as numbers, pilot_geometry as geometry
else:
    import numeric_safety as numbers, pilot_geometry as geometry

KINDS = ("printed", "blank", "unsupported")
RATES = {"word_recall": ("automatic_correct", "words"),
         "word_precision": ("automatic_correct", "automatic_predictions"),
         "raw_recall": ("raw_correct", "words"), "raw_precision": ("raw_correct", "predictions"),
         "page_exact": ("exact_pages", "pages"), "silent_page_rate": ("silent_pages", "pages"),
         "referral_rate": ("referred_pages", "pages")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identifier(x):
    return type(x) is str and x and x.strip() == x and all(c.isprintable() for c in x)


def flatten(lines):
    """Keep empty emitted words. Require every declared line to contain a word."""
    require(type(lines) is list, "Invalid line roster")
    boxes, words, regions = [], [], []
    for i, line in enumerate(lines):
        require(type(line) is dict and set(line) == {"words", "poly"}
                and type(line["words"]) is list and line["words"], "Invalid line")
        boxes.append(line["poly"])
        for word in line["words"]:
            require(type(word) is dict and set(word) == {"poly", "text", "before"}, "Invalid word")
            words.append(dict(line=i, text=word["text"], before=word["before"]))
            regions.append(word["poly"])
    return boxes, words, regions


def page(reference, prediction):
    """Return integer accounting and the numeric audit, without page identity."""
    ref = reference
    require(type(ref) is dict and set(ref) == {"id", "document", "width", "height", "kind", "lines", "fields"}
            and identifier(ref["id"]) and identifier(ref["document"]) and ref["kind"] in KINDS
            and type(ref["fields"]) is list, "Invalid reference")
    printed = ref["kind"] == "printed"
    gold_lines, gold, boxes = flatten(ref["lines"])
    require(bool(gold) == printed and (printed or not ref["fields"]), "Unexpected control or empty printed page")
    missing = prediction is None
    if missing:
        prediction = dict(id=ref["id"], lines=[], page_state="auto", field_states={}, output_states={})
    p = prediction
    require(type(p) is dict and set(p) == {"id", "lines", "page_state", "field_states", "output_states"}
            and p["id"] == ref["id"] and type(p["field_states"]) is type(p["output_states"]) is dict,
            "Invalid or unbound prediction")
    out_lines, actual, proposed = flatten(p["lines"])
    dims = ref["width"], ref["height"]
    lines = geometry.match(gold_lines, out_lines, *dims)
    pairs, links = geometry.match_and_links(boxes, proposed, *dims)
    params = dict(line_matches=lines, page_state=p["page_state"], field_states=p["field_states"],
                  output_states=p["output_states"], links=links)
    audit = numbers.audit(gold, ref["fields"], actual, pairs, **params)
    masks = numbers.coverage(gold, ref["fields"], actual, pairs, **params)
    # A partial notice removes accuracy credit for the complete field.
    # It does not cover the other members for numeric safety.
    withheld = {i for g, state in zip(ref["fields"], masks.fields, strict=True) if state for i in g}
    suppressed = {j for j, value in enumerate(masks.predictions) if value}
    suppressed.update(j for j, i in pairs if i in withheld)

    def nfc(word):
        return unicodedata.normalize("NFC", word["text"])

    correct = {j for j, i in pairs if nfc(actual[j]) == nfc(gold[i])}
    in_order = (len(out_lines) == len(lines) == len(gold_lines)
                and all(i == j for j, i in lines) and len(actual) == len(pairs) == len(gold)
                and all(i == j and actual[j]["line"] == gold[i]["line"] for j, i in pairs))
    complete = bool(printed and not missing and in_order and len(correct) == len(gold)
                    and all(actual[j]["before"] == gold[i]["before"] for j, i in pairs)
                    and not audit["raw_error_pages"])
    notice = bool(p["page_state"] != "auto" or p["field_states"] or p["output_states"])
    auto = len(actual)-len(suppressed)
    result = dict(pages=1, missing_pages=int(missing), referred_pages=int(notice),
                  page_review=int(p["page_state"] == "review"), page_failure=int(p["page_state"] == "failure"),
                  lines=len(gold_lines), predicted_lines=len(out_lines), matched_lines=len(lines),
                  extra_lines=len(out_lines)-len(lines), missed_lines=len(gold_lines)-len(lines),
                  words=len(gold), predictions=len(actual), matched=len(pairs), raw_correct=len(correct),
                  automatic_predictions=auto, automatic_correct=len(correct-suppressed),
                  withheld_predictions=len(suppressed), extra_words=len(actual)-len(pairs),
                  missed_words=len(gold)-len(pairs), empty_readings=sum(not x["text"] for x in actual),
                  emitted_pages=int(bool(actual)), automatic_emission_pages=int(bool(auto)),
                  raw_exact_pages=int(complete), exact_pages=int(complete and not notice),
                  silent_pages=audit["silent_pages"])
    if not printed:
        result["clean_blank"] = int(ref["kind"] == "blank" and not missing and not actual and not notice)
        result["withheld_unsupported"] = int(ref["kind"] == "unsupported" and p["page_state"] != "auto")
    return dict(counts=result, numeric=audit)


def rates(counts):
    return {k: 100*counts[a]/counts[b] if counts[b] else None for k, (a, b) in RATES.items()}


def intervals(docs, draws, seed):
    """One draw per sampled document including all source pages. Nearest rank percentiles."""
    require(type(draws) is int and draws > 0 and type(seed) is int, "Expected a positive resample count and seed")
    if not docs:
        return None
    items = [docs[k] for k in sorted(docs)]
    rng = Random(seed)
    n = len(items)
    data = {key: [] for key in RATES}
    columns = {name: [c[name] for c in items] for pair in RATES.values() for name in pair}
    for _ in range(draws):
        selected = [rng.randrange(n) for _ in range(n)]
        totals = {name: sum(x[i] for i in selected) for name, x in columns.items()}
        for key, value in rates(totals).items():
            if value is not None:
                data[key].append(value)
    result = {}
    for key, samples in data.items():
        samples.sort()
        limits = [samples[(len(samples)*q-1)//40] for q in (1,39)] if samples else None
        result[key] = dict(percent_95=limits, undefined=draws-len(samples))
    return dict(documents=n, seed=seed, draws=draws, intervals=result)


def goals(printed, silent):
    """Quality checks only. The external evidence, coverage and operating checks are separate."""
    return dict(minimum_pages=printed["pages"] >= 500,
                word_target=printed["words"] > 0 and 100*printed["automatic_correct"] >= 99*printed["words"],
                page_target=printed["pages"] > 0 and 100*printed["exact_pages"] >= 95*printed["pages"],
                no_silent_numeric_pages=silent == 0)


def score(references, predictions, *, draws=5000, seed=7201):
    """Group uncertainty by printed document. Count all control safety failures separately."""
    observed = {}
    for row in predictions:
        require(type(row) is dict and identifier(row.get("id")) and row["id"] not in observed,
                "Invalid or repeated prediction ID")
        observed[row["id"]] = row
    output = {k: dict(counts=Counter(), numeric=Counter()) for k in KINDS}
    docs, seen = defaultdict(Counter), set()
    for ref in references:
        require(type(ref) is dict and identifier(ref.get("id")) and ref["id"] not in seen,
                "Invalid or repeated reference ID")
        seen.add(ref["id"])
        report = page(ref, observed.pop(ref["id"], None))
        for k, v in report.items():
            output[ref["kind"]][k].update(v)
        if ref["kind"] == "printed":
            docs[ref["document"]].update(report["counts"])
    require(seen and not observed, "Empty reference set or unknown output ID")
    printed = output["printed"]["counts"]
    silent = sum(x["counts"]["silent_pages"] for x in output.values())
    return dict(groups=output, printed_percent=rates(printed), printed_intervals=intervals(docs, draws, seed),
                silent_pages_including_controls=silent, proposed_counts_only=goals(printed, silent))


def unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "Duplicate property")
    return row


def nonfinite(_):
    raise ValueError("Invalid numeric constant")


def records(raw, *, observed):
    """Use canonical decimal notice keys on disk. Reject duplicates and coercible aliases."""
    if not raw:
        return
    for line in raw.removesuffix(b"\n").split(b"\n"):
        require(line.strip(), "Unexpected blank record")
        row = json.loads(line.decode("utf-8"), object_pairs_hook=unique,
                         parse_float=Decimal, parse_constant=nonfinite)
        if observed:
            require(type(row) is dict, "Invalid observation")
            for k in ("field_states", "output_states"):
                table = row.get(k)
                require(type(table) is dict and all(s.isascii() and s.isdecimal()
                        and str(int(s)) == s for s in table), "Noncanonical notice key")
                row[k] = {int(s): value for s, value in table.items()}
        yield row


def read(path, pin):
    require(path.is_file() and not path.is_symlink(), "Expect a regular file")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "Input digest mismatch")
    return raw


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("references", "predictions"):
        cli.add_argument(key, type=Path)
        cli.add_argument("--"+key+"-sha256", required=True)
    args = cli.parse_args()
    expected = read(args.references, args.references_sha256)
    candidates = read(args.predictions, args.predictions_sha256)
    result = score(records(expected, observed=False),
                   records(candidates, observed=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
