"""New easy pages under blur for the frozen printed reader and six planned refits, three of them on blurred lines.

One locked panel of blind crops is read once by every model. See results/BLUR111-PROTOCOL.md.
"""
import argparse
import base64
from collections import Counter, defaultdict
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path
from random import Random
import re
import secrets
import time
import unicodedata

import PIL
from PIL import Image, ImageChops, ImageFilter

if __package__:
    from . import pages104 as base, pages109 as earlier
else:
    import pages104 as base
    import pages109 as earlier
import line_confidence as lc
import printed_evidence as ev

formats, pages, content, confidence, geometry, pilot = (base.formats, base.pages, base.content, base.confidence,
                                                        base.geometry, base.pilot)
checked, digest, encode, require = base.checked, base.digest, base.encode, base.require
PAGES, LAYOUTS, W, H = base.PAGES, base.LAYOUTS, base.W, base.H
weak, blurred, INK, PAPER = earlier.weak, earlier.blurred, earlier.INK, earlier.PAPER
RADII = dict(blur065=0.65, blur075=0.75, blur085=0.85, blur095=0.95, blur105=1.05, blur125=1.25)
ARMS = ("png", *RADII, "jpeg48", "noise", "scan08")
SHARP, KNEE = ("png", "jpeg48", "noise"), ("blur085", "blur095", "blur105")
SEEDS = (1217, 1218, 1219)
PARENT = "syllable-27"
FITS = tuple(f"{arm}-{seed}" for seed in SEEDS for arm in ("control", "blur"))
WORD_MARGIN, DEV_MARGIN = 6, 10
PINS = {"pages104.py": "71145385038e810e803278b0ad850011b5e2934314e3fc01614ffba0d9f7d86f",
        "pages109.py": "ebacb8560540227e979c80a07529d8f2d6ad765f1deb2ff940be8fab0f170752"}


def design(index):
    """A new draw of a Pages 104 layout with its easy single-script numbers."""
    require(type(index) is int and 0 <= index < PAGES, "unknown page")
    layout = LAYOUTS[index % 4]
    face, weight, draw = list(product(base.FACES, base.WEIGHTS, range(base.DRAWS)))[index // 4]
    rows = dict(memo=base.memo, ledger=base.ledger, form=base.form, dense=base.dense)[layout](
        Random(f"blur111/{index}"))
    for row in rows:
        for part in row["cells"]:
            part["words"] = [unicodedata.normalize("NFC", text) for text in part["words"]]
    return dict(index=index, layout=layout, face=face, weight=weight, draw=draw, rows=rows)


def name(index):
    return "blur111-%02d" % index


def reference(spec, gold):
    return dict(base.reference(spec, gold), id=name(spec["index"]), document=name(spec["index"]))


def captures(image, index):
    """Each arm's raster before storage, with its JPEG quality or None for a lossless file."""
    require(image.mode == "L" and image.size == (W, H), "unexpected original")
    yield "png", image, None
    for arm, radius in RADII.items():
        yield arm, blurred(image, radius), None
    yield "jpeg48", image, 48
    yield "noise", noisy(image, index, 24, "noise"), None
    yield "scan08", noisy(blurred(weak(image), 0.8), index, 16, "scan08"), 60


def noisy(image, index, amplitude, tag):
    """Add independent uniform noise in [-amplitude, amplitude] to every pixel, then clip."""
    raw = Random(f"blur111/{tag}/{index}").randbytes(W * H)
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
    meta = dict(version="blur111-1", models=[PARENT, *FITS], reader=formats.READER,
                scripts={**formats.PINS, **base.PINS, **PINS},
                fonts_sha256=formats.FONTS, lexicon_sha256=base.LEXICON_SHA, pillow=PIL.__version__,
                arms=list(ARMS), harness_sha256=digest(content.read(Path(__file__))),
                inputs_sha256=digest(blind), pages_sha256=digest(records), references_sha256=digest(roster),
                preparation=coverage, errors=errors, reference_words=census, unique_inputs=len(manifest))
    files["metadata.json"] = encode(meta)
    return files, ledger, docs, refs, meta


def recognition(ledger, emissions, withheld, known, refs):
    """One model's counts for each arm, and its outcome on every word, line, number and page."""
    groups, outcomes = defaultdict(lambda: defaultdict(Counter)), {}
    for page, lines, held in zip(ledger, emissions, withheld, strict=True):
        require(not held or not lines, "reading on a withheld page")
        gold = page["gold"]
        words, predicted = formats.flatten(gold), formats.flatten(lines)
        a, placed = pages.quality(gold, lines)
        b, assigned = pages.quality(words, predicted, digits=True)
        exact = bool(a["ordered_exact"] and b["ordered_exact"])
        audit = pilot.page(refs[page["index"]], None if held else base.observation(name(page["index"]), lines))
        wrong = bool(audit["numeric"]["raw_error_pages"])
        kinds = Counter()
        for i, w in enumerate(words):
            label = base.kind(w["text"], known)
            kinds.update({label + "_words": 1, label + "_exact": int(assigned.get(i) == w["text"])})
        for key in (page["format"], page["format"] + "_" + page["layout"],
                    page["format"] + "_" + page["face"] + " " + page["weight"]):
            group = groups[key]
            group["lines"].update(a)
            group["words"].update(b)
            group["kinds"].update(kinds)
            group["numeric"].update({k: v for k, v in audit["numeric"].items() if k.startswith("raw_")})
            group["pages"].update(pages=1, withheld=int(held), positioned_exact=int(exact),
                                  complete=audit["counts"]["raw_exact_pages"], numeric_error=int(wrong),
                                  text_exact=int([x["text"] for x in lines] == [x["text"] for x in gold]),
                                  empty_regions=sum(not w["text"] for w in predicted))
        outcomes[page["format"], page["index"]] = dict(
            word=[assigned.get(i) == w["text"] for i, w in enumerate(words)],
            line=[placed.get(i) == row["text"] for i, row in enumerate(gold)], page=[exact], sound=[not wrong],
            number=[assigned.get(i) == w["text"] for i, w in enumerate(words) if base.numeric(w["text"])])
    return groups, outcomes


def paired(first, second):
    """Counts of what both models got, what the second lost and what it gained, for each arm and arm group."""
    out = defaultdict(Counter)
    for (arm, index), before in first.items():
        after = second[arm, index]
        scopes = [arm] + [group for group, arms in (("sharp", SHARP), ("knee", KNEE)) if arm in arms]
        for key, values in before.items():
            both = list(zip(values, after[key], strict=True))
            for scope in scopes:
                out[scope].update({key + "_both": sum(x and y for x, y in both),
                                   key + "_lost": sum(x and not y for x, y in both),
                                   key + "_gained": sum(not x and y for x, y in both),
                                   key + "_neither": sum(not x and not y for x, y in both)})
    return out


def totals(groups, arms):
    """Pooled counts over some arms: words exact, numeric words exact, complete pages, pages with a numeric error."""
    return dict(words=sum(groups[a]["words"]["reference"] for a in arms),
                words_exact=sum(groups[a]["words"]["exact"] for a in arms),
                numeric_words=sum(groups[a]["kinds"]["numeric_words"] for a in arms),
                numeric_exact=sum(groups[a]["kinds"]["numeric_exact"] for a in arms),
                pages=sum(groups[a]["pages"]["pages"] for a in arms),
                complete=sum(groups[a]["pages"]["complete"] for a in arms),
                numeric_error_pages=sum(groups[a]["pages"]["numeric_error"] for a in arms))


def verdict(models, development):
    """The three lines fixed in the protocol, for each seed, and whether every seed met every line."""
    seeds = {}
    for seed in SEEDS:
        control, blur = models[f"control-{seed}"], models[f"blur-{seed}"]
        knee = control["knee"]["numeric_error_pages"], blur["knee"]["numeric_error_pages"]
        sharp = (control["sharp"]["words_exact"], blur["sharp"]["words_exact"],
                 control["sharp"]["numeric_exact"], blur["sharp"]["numeric_exact"])
        dev = development[f"control-{seed}"], development[f"blur-{seed}"]
        seeds[str(seed)] = dict(
            knee_error_pages=dict(control=knee[0], blur=knee[1], met=2 * knee[1] <= knee[0]),
            sharp=dict(control_words=sharp[0], blur_words=sharp[1], control_numeric=sharp[2], blur_numeric=sharp[3],
                       met=sharp[1] >= sharp[0] - WORD_MARGIN and sharp[3] >= sharp[2]),
            development=dict(control=dev[0], blur=dev[1], met=dev[1] >= dev[0] - DEV_MARGIN))
    return dict(seeds=seeds, met=all(line["met"] for seed in seeds.values() for line in seed.values()))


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


def lock(path, pin):
    """The planned fits and their files, fixed after training and before any page is read."""
    info = content.parse(checked(path, pin))
    require(set(info) == {"version", "models"} and info["version"] == "blur111-models-1"
            and type(info["models"]) is dict and set(info["models"]) == set(FITS)
            and all(set(m) == {"model_sha256", "config_sha256", "training_sha256", "development_exact",
                               "development_words", "stage", "seed"}
                    and all(re.fullmatch("[0-9a-f]{64}", m[k]) for k in ("model_sha256", "config_sha256",
                                                                         "training_sha256", "stage"))
                    for m in info["models"].values())
            and len({m["model_sha256"] for m in info["models"].values()}) == len(FITS)
            and all(m["seed"] == int(tag.split("-")[1]) and m["development_words"] == 4736
                    for tag, m in info["models"].items())
            and all(len({info["models"][f"{arm}-{seed}"]["stage"] for seed in SEEDS}) == 1 for arm in ("control", "blur"))
            and info["models"]["control-1217"]["stage"] != info["models"]["blur-1217"]["stage"], "invalid model lock")
    return {tag: info["models"][tag] for tag in FITS}


def reproduced(models):
    """Whether the control fit with the frozen reader's own seed came out with the frozen reader's weights."""
    return models["control-1217"]["model_sha256"] == confidence.CHECKPOINT


def load_fit(run, inputs, expected, tag, model):
    """The checks of printed_confidence.load_run, for one planned fit in place of the frozen reader."""
    ev.private(run)
    ev.private(inputs)
    meta = ev.read(run / "summary.json")
    info = confidence.parse(meta)
    require(confidence.pack(info) == meta, "Expected canonical collector summary")
    blind = ev.read(inputs / "manifest.jsonl")
    require(digest(blind) == expected == info["input_sha256"], "Changed or unexpected blind manifest")
    raw = ev.read(run / "observations.jsonl")
    records = [confidence.parse(r) for r in raw.splitlines()]
    require(b"".join(confidence.pack(r) for r in records) == raw, "Lossy or noncanonical observation")
    settings = dict(cudnn_benchmark=False, cudnn_tf32=True, cut_threshold=0, gap_batch=1024,
                    matmul_tf32=False, seed=1217, word_batch=192)
    require(records and info["model_sha256"] == model["model_sha256"] and info["batch"] == 32
            and info["script_sha256"] == confidence.INPUT_SCRIPTS["observe_confidence.py"]
            and info["config_sha256"] == model["config_sha256"] and info["training_sha256"] == model["training_sha256"]
            and info["score_kind"] == "ctc" and info["tag"] == tag and info["stage"] == model["stage"]
            and info["settings"] == settings and info["scripts"] == confidence.INPUT_SCRIPTS
            and info["gpu_name"] == "NVIDIA L40S" and info["torch"] == "2.8.0+cu128"
            and info["cuda"] == "12.8" and len(info["batch_seconds"]) == math.ceil(len(records) / 32)
            and info["observations_sha256"] == digest(raw), "Unverified observations")
    require(len(records) == len({r["id"] for r in records}) == info["n"]
            and sum(len(r["words"]) for r in records) == info["regions"]
            and sum(len(r["gaps"]) for r in records) == info["gaps"], "Unaccounted observations")
    projected = []
    for item, row in zip(blind.splitlines(), records, strict=True):
        lc.partition(row)
        identity = {k: row[k] for k in ev.IDENTITY}
        require(confidence.parse(item) == identity, "Changed order or identity")
        content.measured(ev.read(inputs / identity["img"]), identity, row)
        projected.append(confidence.pack(dict(identity, words=row["words"])))
    require(digest(b"".join(projected)) == info["predictions_sha256"], "Changed predictor projection")
    proof = dict(inputs=expected, summary=digest(meta), observations=digest(raw),
                 predictions=info["predictions_sha256"], timestamp=info["timestamp"],
                 gpu=digest(info["gpu"].encode()), count=len(records))
    return proof, records


def score(engine, root, verified, runs, sums, models):
    """Every model's raw reading of the same locked crops, each refit against the frozen reader and its pair."""
    ledger, docs, refs, meta = verified
    require(list(sums) == [PARENT, *FITS] and list(models) == list(FITS), "score every planned model once")
    inputs, known = root / "inputs", base.lexicon()
    held = [bool(p["error"]) for p in ledger]
    result, outcomes = dict(study=meta, models={}, against_parent={}, against_control={}), {}
    for tag, summary in sums.items():
        run = runs / tag
        checked(run / "summary.json", summary)
        proof, rows = (confidence.load_run(run, inputs, meta["inputs_sha256"]) if tag == PARENT else
                       load_fit(run, inputs, meta["inputs_sha256"], tag, models[tag]))
        require(proof["summary"] == summary and proof["count"] == meta["unique_inputs"], "wrong observer")
        observed = {row["id"]: row for row in rows}
        raw = [base.mapped(p, doc, observed) for p, doc in zip(ledger, docs, strict=True)]
        groups, outcomes[tag] = recognition(ledger, raw, held, known, refs)
        result["models"][tag] = dict(observer=proof, groups=groups, sharp=totals(groups, SHARP),
                                     knee=totals(groups, KNEE), **{arm: totals(groups, (arm,)) for arm in ARMS})
    for tag in FITS:
        result["against_parent"][tag] = paired(outcomes[PARENT], outcomes[tag])
    for seed in SEEDS:
        result["against_control"][str(seed)] = paired(outcomes[f"control-{seed}"], outcomes[f"blur-{seed}"])
    development = {tag: m["development_exact"] for tag, m in models.items()}
    result.update(development=development, verdict=verdict(result["models"], development),
                  control_1217_reproduced_the_frozen_weights=reproduced(models))
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("stage", "verify", "score"):
        cmd = subs.add_parser(action)
        cmd.add_argument("root", type=Path)
        cmd.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
        if action != "stage":
            cmd.add_argument("--lock-sha", required=True)
        if action == "score":
            cmd.add_argument("--runs", type=Path, required=True, help="one folder per model tag")
            cmd.add_argument("--summaries", type=Path, required=True, help="JSON object of tag to summary SHA-256")
            cmd.add_argument("--models", type=Path, required=True)
            cmd.add_argument("--models-sha", required=True)
    args = parser.parse_args()
    with formats.pinned(args.reader) as engine:
        if args.action == "stage":
            output = stage(engine, args.root)
        else:
            verified = verify(engine, args.root, args.lock_sha)
            output = verified[-1]
            if args.action == "score":
                output = score(engine, args.root, verified, args.runs, content.parse(content.read(args.summaries)),
                               lock(args.models, args.models_sha))
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
