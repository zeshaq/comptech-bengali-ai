"""New easy pages under blur near the knee and two scan captures, with a page referral from the steepest step.

The rules see only the line crops that Reader prepares. Their outcomes are locked in the stage before any reading.
See results/PAGES110-PROTOCOL.md.
"""
import argparse
import base64
from collections import Counter, defaultdict
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import re
import secrets
import statistics
import time
import unicodedata

import PIL
from PIL import Image, ImageChops, ImageFilter

if __package__:
    from . import pages104 as base, pages109 as earlier
else:
    import pages104 as base
    import pages109 as earlier

formats, pages, content, confidence, geometry, pilot = (base.formats, base.pages, base.content, base.confidence,
                                                        base.geometry, base.pilot)
checked, digest, encode, require = base.checked, base.digest, base.encode, base.require
PAGES, LAYOUTS, W, H = base.PAGES, base.LAYOUTS, base.W, base.H
percentile, weak, blurred, INK, PAPER = earlier.percentile, earlier.weak, earlier.blurred, earlier.INK, earlier.PAPER
RADII = dict(blur065=0.65, blur075=0.75, blur085=0.85, blur095=0.95, blur105=1.05)
SCANS = dict(scan06=0.6, scan08=0.8)
ARMS = ("png", *RADII, "jpeg48", "noise", *SCANS)
OLD = earlier.THRESHOLD
THRESHOLDS = dict(tight=493, wide=565)
POLICIES = ("none", "old", *THRESHOLDS)
PINS = {"pages104.py": "71145385038e810e803278b0ad850011b5e2934314e3fc01614ffba0d9f7d86f",
        "pages109.py": "ebacb8560540227e979c80a07529d8f2d6ad765f1deb2ff940be8fab0f170752"}


def design(index):
    """A new draw of a Pages 104 layout with its easy single-script numbers."""
    require(type(index) is int and 0 <= index < PAGES, "unknown page")
    layout = LAYOUTS[index % 4]
    face, weight, draw = list(product(base.FACES, base.WEIGHTS, range(base.DRAWS)))[index // 4]
    rows = dict(memo=base.memo, ledger=base.ledger, form=base.form, dense=base.dense)[layout](
        Random(f"pages110/{index}"))
    for row in rows:
        for part in row["cells"]:
            part["words"] = [unicodedata.normalize("NFC", text) for text in part["words"]]
    return dict(index=index, layout=layout, face=face, weight=weight, draw=draw, rows=rows)


def name(index):
    return "pages110-%02d" % index


def reference(spec, gold):
    return dict(base.reference(spec, gold), id=name(spec["index"]), document=name(spec["index"]))


def steepness(raw):
    """The steepest step of one line crop, across or down, relative to its own range from darkest pixel to paper."""
    with Image.open(BytesIO(raw)) as crop:
        require(crop.mode == "L" and crop.width > 1 and crop.height > 1, "unexpected crop")
        width, height = crop.size
        across = ImageChops.difference(crop.crop((1, 0, width, height)), crop.crop((0, 0, width - 1, height)))
        down = ImageChops.difference(crop.crop((0, 1, width, height)), crop.crop((0, 0, width, height - 1)))
        levels = crop.histogram()
    span = percentile(levels, 0.5) - min(level for level, count in enumerate(levels) if count)
    return 1000 * max(percentile(across.histogram(), 0.999), percentile(down.histogram(), 0.999)) // max(span, 1)


def decisions(sharpness, steepness):
    """Each policy's page referral from the two page measures. A page with no crop has none and is not referred."""
    return dict(none=False, old=sharpness is not None and sharpness < OLD,
                **{policy: steepness is not None and steepness < limit for policy, limit in THRESHOLDS.items()})


def captures(image, index):
    """Each arm's raster before storage, with its JPEG quality or None for a lossless file."""
    require(image.mode == "L" and image.size == (W, H), "unexpected original")
    yield "png", image, None
    for arm, radius in RADII.items():
        yield arm, blurred(image, radius), None
    yield "jpeg48", image, 48
    yield "noise", noisy(image, index, 24, "noise"), None
    for arm, radius in SCANS.items():
        yield arm, noisy(blurred(weak(image), radius), index, 16, arm), 60


def noisy(image, index, amplitude, tag):
    """Add independent uniform noise in [-amplitude, amplitude] to every pixel, then clip."""
    raw = Random(f"pages110/{tag}/{index}").randbytes(W * H)
    jitter = Image.frombytes("L", (W, H), raw).point(
        [128 - amplitude + v * (2 * amplitude + 1) // 256 for v in range(256)])
    return ImageChops.add(image, jitter, 1, -128)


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
            crops_of = [items[band["id"]] for band in page["bands"]] if items else []
            page["sharpness"] = [earlier.sharpness(raw) for raw in crops_of]
            page["steepness"] = [steepness(raw) for raw in crops_of]
            page["page_sharpness"] = statistics.median(page["sharpness"]) if crops_of else None
            page["page_steepness"] = statistics.median(page["steepness"]) if crops_of else None
            page["referred"] = decisions(page["page_sharpness"], page["page_steepness"])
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
                **{"referred_" + policy: int(page["referred"][policy]) for policy in POLICIES[1:]},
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
    meta = dict(version="pages110-1", thresholds=dict(THRESHOLDS, old=OLD), reader=formats.READER,
                scripts={**formats.PINS, **base.PINS, **PINS},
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


def ranking(facts, measure):
    """The probability that a page with a numeric error scores lower on a measure than a page without one."""
    bad = [f[measure] for f in facts if f["error"] and f[measure] is not None]
    good = [f[measure] for f in facts if not f["error"] and f[measure] is not None]
    wins = sum((b < g) + (b == g) / 2 for b in bad for g in good)
    return dict(pages=len(bad) + len(good), with_error=len(bad), without_error=len(good),
                error_page_scores_lower=wins / (len(bad) * len(good)) if bad and good else None)


def spread(facts, measure):
    values = sorted(f[measure] for f in facts if f[measure] is not None)
    return dict(low=values[0], median=statistics.median(values), high=values[-1]) if values else None


def accounting(ledger, emissions, withheld, refs):
    """Pilot ledger counts for each arm and policy, page outcomes, type styles and the ranking by each measure."""
    out, pooled = {}, []
    for arm in ARMS:
        rows, facts = {policy: {} for policy in POLICIES}, {}
        for page, lines, held in zip(ledger, emissions, withheld, strict=True):
            if page["format"] != arm:
                continue
            index, plain = page["index"], base.observation(name(page["index"]), lines)
            audit = pilot.page(refs[index], None if held else plain)
            facts[index] = dict(error=bool(audit["numeric"]["raw_error_pages"]),
                                complete=bool(audit["counts"]["raw_exact_pages"]), referred=page["referred"],
                                sharpness=page["page_sharpness"], steepness=page["page_steepness"],
                                style=page["face"] + " " + page["weight"])
            for policy in POLICIES if not held else ():
                rows[policy][index] = dict(plain, page_state="review" if page["referred"][policy] else "auto")
        outcomes, styles = {policy: Counter(pages=len(facts)) for policy in POLICIES}, defaultdict(Counter)
        for fact in facts.values():
            styles[fact["style"]].update(pages=1, error=int(fact["error"]), complete=int(fact["complete"]),
                                         **{"referred_" + q: int(fact["referred"][q]) for q in POLICIES[1:]})
            for policy, table in outcomes.items():
                sent = "referred" if fact["referred"][policy] else "automatic"
                table.update({sent + ("_error" if fact["error"] else "_clean"): 1,
                              sent + "_complete": int(fact["complete"])})
        entry = out[arm] = dict(outcomes=outcomes, styles=styles, page_sharpness=spread(facts.values(), "sharpness"),
                                page_steepness=spread(facts.values(), "steepness"),
                                ranking={m: ranking(facts.values(), m) for m in ("sharpness", "steepness")})
        require(not set(entry) & {q + s for q in POLICIES for s in ("", *("_" + x for x in LAYOUTS))},
                "policy name collides with a summary key")
        pooled += facts.values()
        for policy in POLICIES:
            for scope in ("all", *LAYOUTS):
                keep = [i for i in range(PAGES) if scope in ("all", LAYOUTS[i % 4])]
                result = pilot.score([refs[i] for i in keep], [rows[policy][i] for i in keep if i in rows[policy]])
                printed = result["groups"]["printed"]
                entry[policy if scope == "all" else policy + "_" + scope] = dict(
                    counts=printed["counts"], numeric=printed["numeric"], percent=result["printed_percent"],
                    intervals=result["printed_intervals"] if scope == "all" else None,
                    withheld_pages=len(keep) - sum(i in rows[policy] for i in keep))
    out["ranking"] = {m: ranking(pooled, m) for m in ("sharpness", "steepness")}
    return out


def report(ledger, emissions, withheld, refs, known):
    return dict(recognition(ledger, emissions, withheld, known), ledger=accounting(ledger, emissions, withheld, refs))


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


if __name__ == "__main__":
    main()
