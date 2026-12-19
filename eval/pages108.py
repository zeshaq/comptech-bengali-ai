"""Seven captures of the Pages 104 pages: the original and six strengths of Gaussian blur.

The pages and their references are unchanged. Only the raster given to Reader differs.
See results/PAGES108-PROTOCOL.md.
"""
import argparse
import base64
from collections import Counter, defaultdict
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import time

import PIL
from PIL import Image, ImageChops, ImageFilter

if __package__:
    from . import pages104 as base
else:
    import pages104 as base

formats, pages, content, confidence, geometry, pilot = (base.formats, base.pages, base.content, base.confidence,
                                                        base.geometry, base.pilot)
checked, digest, encode, require = base.checked, base.digest, base.encode, base.require
PAGES, LAYOUTS, W, H = base.PAGES, base.LAYOUTS, base.W, base.H
RADII = dict(blur04=0.4, blur06=0.6, blur08=0.8, blur10=1.0, blur12=1.2, blur16=1.6)
ARMS = ("png", *RADII)
BANDS = ((26, 29), (30, 33), (34, 40))
PINS = {"pages104.py": "71145385038e810e803278b0ad850011b5e2934314e3fc01614ffba0d9f7d86f"}
design, name, reference = base.design, base.name, base.reference


def captures(image, index):
    """Each arm's raster. Every arm is stored without loss."""
    require(image.mode == "L" and image.size == (W, H), "unexpected original")
    yield "png", image, None
    for arm, radius in RADII.items():
        yield arm, image.filter(ImageFilter.GaussianBlur(radius)), None


def styles(ledger, emissions):
    """Exact words for each arm by the size band and by the typeface and weight of the reference word."""
    out = defaultdict(lambda: defaultdict(Counter))
    for page, lines in zip(ledger, emissions, strict=True):
        spec = design(page["index"])
        sizes = [row["size"] for row in spec["rows"] for part in row["cells"] for _ in part["words"]]
        words = formats.flatten(page["gold"])
        require(len(sizes) == len(words), "design and reference disagree")
        assigned = pages.quality(words, formats.flatten(lines), digits=True)[1]
        for i, (w, size) in enumerate(zip(words, sizes, strict=True)):
            band = next(f"size_{a}_{b}" for a, b in BANDS if a <= size <= b)
            for key in (band, f"{spec['face']}_{spec['weight']}", f"{band}_{spec['face']}_{spec['weight']}"):
                out[page["format"]][key].update(words=1, exact=int(assigned.get(i) == w["text"]))
    return out


def encodings(engine, image, index):
    """Stored bytes, the raster Reader must recover from them, and Reader's rendered document for a JPEG."""
    for arm, raster, quality in captures(image, index):
        if quality is None:
            yield arm, raster, "png", base64.b64decode(engine.png.encode(W, H, raster.tobytes())), None, None
            continue
        out = BytesIO()
        raster.save(out, "JPEG", quality=quality, optimize=False, progressive=False)
        data, document, error = out.getvalue(), None, None
        try:
            document, = engine.documents.render_pages(data, base.MEDIA, first_page=1, last_page=1, max_pages=1,
                                                       deadline=time.monotonic() + 9)
        except engine.documents.DocumentError as exc:
            if exc.code.startswith("decoder_"):
                raise
            error = exc.code
        except TimeoutError:
            error = "timeout"
        with Image.open(BytesIO(data)) as photo:
            yield arm, photo.copy(), "jpeg", data, document, error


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
        census.update(base.kind(w["text"], known) for row in gold for w in row["words"])
        control = None
        for arm, seen, kind, data, doc, error in encodings(engine, image, index):
            # The JPEG arms are checked against their own decoded pixels, the lossless arms against their raster.
            page, prepared, items = base.prepare(engine, spec, seen, gold, nonces[len(ledger)], kind, data, doc, error)
            require(page.get("changed_pixels", 0) == 0, "Reader did not recover the stored raster")
            page.update(format=arm, container=kind)
            ledger.append(page)
            docs.append(doc)
            files[f"originals/{page['original_sha256']}.{kind}"] = data
            if prepared is not None:
                files[f"copies/{page['prepared_sha256']}.png"] = prepared
            if page["error"]:
                errors[arm][page["error"]] += 1
            crops.update(items)
            control = control or page
            histogram = ImageChops.difference(image, seen).histogram()
            coverage[arm].update(pages.coverage(page))
            coverage[arm].update(
                words=sum(len(row["words"]) for row in gold), rendered=int(not error),
                changed_from_original=W * H - histogram[0],
                absolute_difference=sum(i * n for i, n in enumerate(histogram)),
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
    meta = dict(version="pages108-1", reader=formats.READER, scripts={**formats.PINS, **base.PINS, **PINS},
                fonts_sha256=formats.FONTS, lexicon_sha256=base.LEXICON_SHA, pillow=PIL.__version__,
                arms=list(ARMS), harness_sha256=digest(content.read(Path(__file__))),
                inputs_sha256=digest(blind), pages_sha256=digest(records), references_sha256=digest(roster),
                preparation=coverage, errors=errors, reference_words=census, unique_inputs=len(manifest))
    files["metadata.json"] = encode(meta)
    return files, ledger, docs, refs, meta


def recognition(ledger, emissions, withheld, known):
    """Unconditional outcomes for each arm, and each arm's paired change from the original on the same page."""
    groups = defaultdict(lambda: defaultdict(Counter))
    outcomes, paired = {}, defaultdict(Counter)
    for page, lines, held in zip(ledger, emissions, withheld, strict=True):
        require(not held or not lines, "reading on a withheld page")
        gold = page["gold"]
        words, predicted = formats.flatten(gold), formats.flatten(lines)
        a, placed = pages.quality(gold, lines)
        b, assigned = pages.quality(words, predicted, digits=True)
        exact = bool(a["ordered_exact"] and b["ordered_exact"])
        kinds = Counter()
        for i, w in enumerate(words):
            label = base.kind(w["text"], known)
            kinds.update({label + "_words": 1, label + "_exact": int(assigned.get(i) == w["text"])})
        for key in (page["format"], page["format"] + "_" + page["layout"]):
            group = groups[key]
            group["lines"].update(a)
            group["words"].update(b)
            group["kinds"].update(kinds)
            group["pages"].update(pages=1, withheld=int(held), positioned_exact=int(exact),
                                  text_exact=int([x["text"] for x in lines] == [x["text"] for x in gold]),
                                  empty_regions=sum(not w["text"] for w in predicted))
        outcomes[page["format"], page["index"]] = dict(
            word=[assigned.get(i) == w["text"] for i, w in enumerate(words)],
            line=[placed.get(i) == row["text"] for i, row in enumerate(gold)], page=[exact],
            digit=[geometry.digits(assigned.get(i, "")) == geometry.digits(w["text"])
                   for i, w in enumerate(words) if geometry.digits(w["text"])])
    for arm in ARMS[1:]:
        for index in range(PAGES):
            control, capture = outcomes[ARMS[0], index], outcomes[arm, index]
            for scope in (arm, arm + "_" + LAYOUTS[index % 4]):
                for key in control:
                    both = list(zip(control[key], capture[key], strict=True))
                    paired[scope].update({key + "_both": sum(x and y for x, y in both),
                                          key + "_lost": sum(x and not y for x, y in both),
                                          key + "_gained": sum(not x and y for x, y in both),
                                          key + "_neither": sum(not x and not y for x, y in both)})
    return dict(groups=groups, against_png=paired)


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


def report(ledger, emissions, withheld, refs, known):
    return dict(recognition(ledger, emissions, withheld, known), styles=styles(ledger, emissions),
                ledger=accounting(ledger, emissions, withheld, refs))


if __name__ == "__main__":
    main()
