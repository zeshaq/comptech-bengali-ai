"""The Pages 104 pages with harder numeric tokens: a change of digit script or letters inside a code.

Only numeric tokens change. Layout, wording, typefaces and both arms follow Pages 104.
See results/PAGES105-PROTOCOL.md.
"""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import re
import secrets

import PIL
from PIL import Image

if __package__:
    from . import pages104 as base
else:
    import pages104 as base

formats, pages, content, confidence, geometry, pilot = (base.formats, base.pages, base.content, base.confidence,
                                                        base.geometry, base.pilot)
checked, digest, encode, require = base.checked, base.digest, base.encode, base.require
PAGES, ARMS, LAYOUTS, BN, EN = base.PAGES, base.ARMS, base.LAYOUTS, base.BN, base.EN
TO_EN = str.maketrans(BN, EN)
FLIP = str.maketrans(BN + EN, EN + BN)
LETTERS = "ACEFHKMNPRTUWXY"
LABELS = ("single", "switch_in_run", "switch_at_mark", "one_letter", "letters")
PINS = {"pages104.py": "71145385038e810e803278b0ad850011b5e2934314e3fc01614ffba0d9f7d86f"}


def role(text):
    """The roster role of an unchanged Pages 104 numeric token."""
    digits = text.translate(TO_EN)
    if re.fullmatch("[0-9]{2}/[0-9]{2}/[0-9]{4}", digits):
        return "date"
    if re.fullmatch("[0-9]{1,2},[0-9]{3}([.][0-9]{2})?", digits):
        return "amount"
    if re.fullmatch("[0-9]{2,3}[-/][0-9]{4}", digits):
        return "punctuated"
    require(re.fullmatch("[0-9]{4,8}", digits), "unknown numeric token")
    return "id" if digits[0] == "0" else "code"


def harder(rng, text, letters):
    """One changed spelling of a token. Controls return unchanged."""
    kind, bengali = role(text), text[0] in BN
    if kind == "code":
        chars = list(text.translate(TO_EN))
        for i in rng.sample(range(len(chars)), letters):
            chars[i] = rng.choice(LETTERS)
        return "".join(chars)
    if kind == "punctuated":
        cut = max(text.find("-"), text.find("/"))
    elif (kind, bengali) in (("id", False), ("amount", True)):
        cut = rng.choice([i for i in range(1, len(text)) if text[i - 1].isdecimal() and text[i].isdecimal()])
    else:
        return text
    head, tail = text[:cut], text[cut:]
    return head.translate(FLIP) + tail if rng.random() < 0.5 else head + tail.translate(FLIP)


def design(index):
    """A Pages 104 design whose numeric tokens follow the harder rules. The pair becomes two lettered codes."""
    spec = base.design(index)
    rng = Random(f"pages105/{index}")
    codes, seen = 0, set()
    for row in spec["rows"]:
        for part in row["cells"]:
            for i, text in enumerate(part["words"]):
                if not base.numeric(text):
                    continue
                coded = role(text) == "code"
                for _ in range(64):
                    count = 0 if not coded else 1 if not codes else rng.randint(2, min(3, len(text) - 2))
                    new = harder(rng, text, count)
                    if new not in seen:
                        break
                require(new not in seen, "repeated numeric token")
                seen.add(new)
                codes += coded
                part["words"][i] = new
    require(codes == 2, "unexpected code pair")
    return spec


def label(text):
    """The token label, from the reference text alone. None for an ordinary word."""
    if not base.numeric(text):
        return None
    letters = sum(c.isascii() and c.isalpha() for c in text)
    if letters:
        return "one_letter" if letters == 1 else "letters"
    scripts = ["bn" if c in BN else "en" if c in EN else None for c in text]
    if any(a and b and a != b for a, b in zip(scripts, scripts[1:])):
        return "switch_in_run"
    return "switch_at_mark" if {"bn", "en"} <= set(scripts) else "single"


def name(index):
    return "pages105-%02d" % index


def reference(spec, gold):
    return dict(base.reference(spec, gold), id=name(spec["index"]), document=name(spec["index"]))


def build(engine, nonces):
    base.preflight()
    for file, pin in PINS.items():
        checked(Path(__file__).with_name(file), pin)
    require(len(nonces) == len(set(nonces)) == PAGES * len(ARMS)
            and all(re.fullmatch("[0-9a-f]{32}", s) for s in nonces), "invalid occurrence versions")
    known = base.lexicon()
    files, ledger, docs, crops, refs = {}, [], [], {}, []
    coverage, errors, census = defaultdict(Counter), defaultdict(Counter), Counter()
    for index in range(PAGES):
        spec = design(index)
        image, gold = base.compose(spec)
        refs.append(reference(spec, gold))
        census.update(label(w["text"]) or base.kind(w["text"], known) for row in gold for w in row["words"])
        control = None
        for arm, data, doc, error in base.encodings(engine, image):
            page, prepared, items = base.prepare(engine, spec, image, gold, nonces[len(ledger)], arm, data, doc, error)
            ledger.append(page)
            docs.append(doc)
            files[f"originals/{page['original_sha256']}.{arm}"] = data
            if prepared is not None:
                files[f"copies/{page['prepared_sha256']}.png"] = prepared
            if page["error"]:
                errors[arm][page["error"]] += 1
            crops.update(items)
            control = control or page
            coverage[arm].update(pages.coverage(page))
            coverage[arm].update(
                words=sum(len(row["words"]) for row in gold), rendered=int(not error),
                changed_pixels=page.get("changed_pixels", 0), absolute_error=page.get("absolute_error", 0),
                same_bands=int(not page["error"] and not control["error"] and
                               [b["bounds"] for b in page["bands"]] == [b["bounds"] for b in control["bands"]]))
    versions = [band["crop_version"] for p in ledger for band in p["bands"]]
    require(len(versions) == len(set(versions)) and all(engine.identifier(v) for v in versions)
            and len(ledger) == PAGES * len(ARMS) and len({p["original_sha256"] for p in ledger}) == len(ledger)
            and crops, "lost a version, document or input population")
    manifest = []
    for key, raw in sorted(crops.items()):
        with Image.open(BytesIO(raw)) as image:
            manifest.append(dict(id=key, image_sha256=key, img=key + ".png", width=image.width, height=image.height))
        files["inputs/" + key + ".png"] = raw
    files["inputs/manifest.jsonl"] = blind = b"".join(map(encode, manifest))
    files["pages.jsonl"] = records = b"".join(map(encode, ledger))
    files["references.jsonl"] = roster = b"".join(map(encode, refs))
    meta = dict(version="pages105-1", reader=formats.READER, scripts={**formats.PINS, **base.PINS, **PINS},
                fonts_sha256=formats.FONTS, lexicon_sha256=base.LEXICON_SHA, pillow=PIL.__version__,
                quality=base.QUALITY, harness_sha256=digest(content.read(Path(__file__))),
                inputs_sha256=digest(blind), pages_sha256=digest(records), references_sha256=digest(roster),
                preparation=coverage, errors=errors, reference_words=census, unique_inputs=len(manifest))
    files["metadata.json"] = encode(meta)
    return files, ledger, docs, refs, meta


def stage(engine, root):
    geometry.private(root.parent)
    require(not root.exists() and not root.is_symlink(), "use a fresh private directory")
    files, *_, meta = build(engine, [secrets.token_hex(16) for _ in range(PAGES * len(ARMS))])
    root.mkdir(mode=0o700)
    for folder in ("inputs", "originals", "copies"):
        (root / folder).mkdir(mode=0o700)
    for file, data in files.items():
        with (root / file).open("xb") as dest:
            dest.write(data)
    pages.check_tree(root, files)
    return dict(meta, lock_sha256=digest(files["metadata.json"]))


def verify(engine, root, lock_sha):
    geometry.private(root)
    locked = content.parse(checked(root / "metadata.json", lock_sha))
    rows = checked(root / "pages.jsonl", locked["pages_sha256"])
    files, ledger, docs, refs, meta = build(engine, [content.parse(row)["nonce"] for row in rows.splitlines()])
    pages.check_tree(root, files)
    return ledger, docs, refs, dict(meta, lock_sha256=lock_sha)


def tokens(ledger, emissions):
    """Each labelled reference word is exact, changed only in digit script, otherwise wrong, or not located."""
    groups = defaultdict(lambda: defaultdict(Counter))
    outcomes, paired = {}, defaultdict(Counter)
    for page, lines in zip(ledger, emissions, strict=True):
        words = formats.flatten(page["gold"])
        assigned = pages.quality(words, formats.flatten(lines), digits=True)[1]
        hits = []
        for i, w in enumerate(words):
            kind, got = label(w["text"]), assigned.get(i)
            if kind is None:
                continue
            state = ("exact" if got == w["text"] else "unlocated" if got is None else
                     "script_only" if got.translate(TO_EN) == w["text"].translate(TO_EN) else "wrong")
            for key in (page["format"], page["format"] + "_" + page["layout"]):
                groups[key][kind].update({"words": 1, state: 1})
            hits.append((kind, state == "exact"))
        outcomes[page["format"], page["index"]] = hits
    for index in range(PAGES):
        for (kind, x), (same, y) in zip(outcomes["png", index], outcomes["jpeg", index], strict=True):
            require(kind == same, "different references between arms")
            paired[kind].update(both=int(x and y), lost=int(x and not y), gained=int(not x and y),
                                neither=int(not x and not y))
    return dict(groups=groups, jpeg_against_png=paired)


def accounting(ledger, emissions, withheld, refs):
    """Pilot ledger counts for each arm. A withheld page has no observation and no notice."""
    out = {}
    for arm in ARMS:
        rows = {page["index"]: base.observation(name(page["index"]), lines)
                for page, lines, held in zip(ledger, emissions, withheld, strict=True)
                if page["format"] == arm and not held}
        for scope in ("all", *LAYOUTS):
            keep = [i for i in range(PAGES) if scope in ("all", LAYOUTS[i % 4])]
            result = pilot.score([refs[i] for i in keep], [rows[i] for i in keep if i in rows])
            printed = result["groups"]["printed"]
            out[arm if scope == "all" else arm + "_" + scope] = dict(
                counts=printed["counts"], numeric=printed["numeric"], percent=result["printed_percent"],
                intervals=result["printed_intervals"] if scope == "all" else None,
                withheld_pages=len(keep) - sum(i in rows for i in keep))
    return out


def report(ledger, emissions, withheld, refs, known):
    return dict(base.recognition(ledger, emissions, withheld, known), tokens=tokens(ledger, emissions),
                ledger=accounting(ledger, emissions, withheld, refs))


def score(engine, root, verified, run, run_sha, calibration_dir=None, model=None):
    ledger, docs, refs, meta = verified
    checked(run / "summary.json", run_sha)
    inputs = root / "inputs"
    proof, rows = confidence.load_run(run, inputs, meta["inputs_sha256"])
    require(proof["summary"] == run_sha and proof["count"] == meta["unique_inputs"], "wrong observer")
    observed = {row["id"]: row for row in rows}
    known = base.lexicon()
    raw = [base.mapped(p, doc, observed) for p, doc in zip(ledger, docs, strict=True)]
    result = dict(study=meta, observer=proof, raw=report(ledger, raw, [bool(p["error"]) for p in ledger], refs, known))
    if calibration_dir is not None:
        scores, receipt = formats.calibration(calibration_dir, model, proof, rows)
        items = map(content.parse, content.read(inputs / "manifest.jsonl").splitlines())
        triples = {t[0]["id"]: t for t in zip(items, rows, scores, strict=True)}
        valid, withheld, checks, failures = [], [], defaultdict(Counter), defaultdict(Counter)
        for p, doc, lines in zip(ledger, docs, raw, strict=True):
            accepted, counts, reasons = formats.validated(engine, p, doc, triples, lines)
            valid.append(accepted)
            withheld.append(bool(p["error"] or counts["rejected"]))
            checks[p["format"]].update(counts)
            failures[p["format"]].update(reasons)
        result.update(calibration_sha256=receipt,
                      content=dict(report(ledger, valid, withheld, refs, known), checks=checks, failures=failures))
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("stage", "verify", "raw", "score"):
        cmd = subs.add_parser(action)
        cmd.add_argument("root", type=Path)
        cmd.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
        if action != "stage":
            cmd.add_argument("--lock-sha", required=True)
        if action in ("raw", "score"):
            cmd.add_argument("--run", type=Path, required=True)
            cmd.add_argument("--summary-sha", required=True)
        if action == "score":
            cmd.add_argument("--calibration", type=Path, required=True)
            cmd.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    with formats.pinned(args.reader) as engine:
        if args.action == "stage":
            output = stage(engine, args.root)
        else:
            verified = verify(engine, args.root, args.lock_sha)
            output = verified[-1]
            if args.action in ("raw", "score"):
                output = score(engine, args.root, verified, args.run, args.summary_sha,
                               getattr(args, "calibration", None), getattr(args, "model", None))
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
