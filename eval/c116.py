"""New printed pages with same-shape capitals and small letters for the frozen printed reader and six C116 refits.

The pages follow the Pages 104 layout family and typeface grid from a new seed. Ordinary words are drawn from the
reader's training word lists as in Sharp 113, with the same-shape words over-represented and the augmented case mix
of C116 training applied, so same-shape capitals and small letters are both well represented and the panel can
measure case on those letters. One locked panel of blind crops is read once by every model. See
results/C116-PROTOCOL.md.
"""
import argparse
import base64
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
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
LAYOUTS, W, H = base.LAYOUTS, base.W, base.H
blurred = earlier.blurred
DRAWS, ATTEMPTS = 6, 400
PAGES = 4 * len(base.FACES) * len(base.WEIGHTS) * DRAWS
SHARP, BLUR = ("png", "jpeg48", "noise"), "blur095"
ARMS = (*SHARP, BLUR)
SEEDS = (1223, 1224, 1225)
PARENT = "syllable-27"
FITS = tuple(f"{arm}-{seed}" for seed in SEEDS for arm in ("control", "blur"))
GROUPS = ("held", "seen")
# The augmented training case mix: small, title, upper. The panel draws words the way the augmented training does.
MIX = (4, 3, 3)
# The fewest case-only errors any Sharp 113 blur fit showed on its sharp arms (3 to 19 each).
SHARP113_BLUR_CASE_MIN = 3
# The rebuilt C116 stages, listed by SHA-256 in the model lock so a fit traces to the data that made it.
STAGES = {"control_words": "17016eaa668b7e9df903dbe3279573a0283aba472454eef041234e762c7169cc",
          "control_syllables": "9c469a6d82cf938019f365e9f7ef7cce5ae8a3b2a300af9c642180b0455438c8",
          "blur_words": "7dee5ef24b12beb48db38bddd409993a39ca3a797f0e242755da0161518270e3",
          "blur_syllables": "05d3abc69d21e6352abd71c9f7e6066aaf2de3bdc05ed106038abbec7393e9fa"}
PINS = {"pages104.py": "71145385038e810e803278b0ad850011b5e2934314e3fc01614ffba0d9f7d86f",
        "pages109.py": "ebacb8560540227e979c80a07529d8f2d6ad765f1deb2ff940be8fab0f170752"}
# The augmented vocabulary the word lists and the same-shape letter set are read from.
LEXICON_SHA = "b3d5f88683a6f53c41997ca3b419bd947ecfc29fd08c5c5d3f77db95bc748800"


@lru_cache(maxsize=None)
def _lexicon():
    """The pinned augmented vocabulary module: the training word lists and the same-shape letter set."""
    checked(base.LEXICON, LEXICON_SHA)
    spec = spec_from_file_location("_c116_vocabulary", base.LEXICON)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=None)
def pools():
    """Ordinary word forms of the reader's training lists by script: those its training held out and those it saw."""
    module = _lexicon()
    out = {}
    for group, dev in (("held", True), ("seen", False)):
        for script, lang in (("bengali", "bn"), ("latin", "en")):
            words = {unicodedata.normalize("NFC", w) for (key, _), forms in module.pools(dev).items() if key == lang
                     for w in forms}
            out[group, script] = tuple(sorted(w for w in words if not base.numeric(w) and ":" not in w
                                              and w.isascii() == (script == "latin")))
    require(all(out.values()) and not set(out["held", "bengali"]) & set(out["seen", "bengali"])
            and not set(out["held", "latin"]) & set(out["seen", "latin"]), "unexpected word lists")
    return out


@lru_cache(maxsize=None)
def decks():
    """The decks the panel draws from: latin decks with each same-shape word present twice, as in the augmented
    training decks; the Bengali decks unchanged."""
    module = _lexicon()
    out = {}
    for (group, script), words in pools().items():
        if script == "latin":
            words += tuple(w for w in words if module.same_shape(w))
        out[group, script] = words
    return out


@lru_cache(maxsize=None)
def _folded():
    """Pool forms by casefold, so a case-mixed gold word is still classified by its form's own group."""
    out = {}
    for (group, script), words in pools().items():
        for word in words:
            found = out.setdefault(word.casefold(), (group, script))
            require(found == (group, script), "a casefold collision across groups")
    return out


@lru_cache(maxsize=None)
def _same_shape_letters():
    """The lowercase same-shape letters, read from the pinned vocabulary so training and panel cannot drift."""
    return frozenset(letter.lower() for letter in _lexicon().SAME_SHAPE)


def drawn(rng, text):
    """A numeric token stays. An ordinary word gives way to a held-out or seen form of its own script; English
    words carry the augmented case mix, so same-shape capitals and small letters are both well represented."""
    if base.numeric(text):
        return text
    core, tail = (text[:-1], ":") if text.endswith(":") else (text, "")
    script = "latin" if core.isascii() else "bengali"
    word = rng.choice(decks()["held" if rng.random() < 0.5 else "seen", script])
    if script == "latin":
        word = rng.choices((word, word.title(), word.upper()), MIX)[0]
    return word + tail


def kind(text):
    """Numeric, or which word list an ordinary reference word came from, matched through case."""
    if base.numeric(text):
        return "numeric"
    core = text[:-1] if text.endswith(":") else text
    found = _folded().get(core.casefold())
    require(found, "a word from neither list")
    return found[0]


def case_split(gold, got):
    """For a word read wrong only in letter case: whether every flipped letter is same-shape, none is, or they mix."""
    if len(gold) != len(got):
        return "other"
    flipped = [a for a, b in zip(gold, got) if a != b]
    if not flipped:
        return None
    shapes = {a.lower() in _same_shape_letters() for a in flipped}
    if shapes == {True}:
        return "same_shape"
    if shapes == {False}:
        return "other"
    return "mixed"


@lru_cache(maxsize=None)
def _design(index):
    require(type(index) is int and 0 <= index < PAGES, "unknown page")
    layout = LAYOUTS[index % 4]
    face, weight, draw = list(product(base.FACES, base.WEIGHTS, range(DRAWS)))[index // 4]
    for attempt in range(ATTEMPTS):
        rng = Random(f"c116/{index}/{attempt}")
        rows = dict(memo=base.memo, ledger=base.ledger, form=base.form, dense=base.dense)[layout](rng)
        for row in rows:
            for part in row["cells"]:
                part["words"] = [unicodedata.normalize("NFC", drawn(rng, text)) for text in part["words"]]
        spec = dict(index=index, layout=layout, face=face, weight=weight, draw=draw, rows=rows)
        try:
            base.compose(spec)
        except ValueError:
            continue  # the drawn words do not fit this layout; draw the page again
        return spec, attempt
    raise ValueError("no draw fits the layout")


def design(index):
    """A Pages 104 layout with easy single-script numbers and ordinary words drawn from the training word lists."""
    return deepcopy(_design(index)[0])


def name(index):
    return "c116-%02d" % index


def reference(spec, gold):
    return dict(base.reference(spec, gold), id=name(spec["index"]), document=name(spec["index"]))


def captures(image, index):
    """Each arm's raster before storage, with its JPEG quality or None for a lossless file."""
    require(image.mode == "L" and image.size == (W, H), "unexpected original")
    yield "png", image, None
    yield "jpeg48", image, 48
    yield "noise", noisy(image, index, 24, "noise"), None
    yield BLUR, blurred(image, 0.95), None


def noisy(image, index, amplitude, tag):
    """Add independent uniform noise in [-amplitude, amplitude] to every pixel, then clip."""
    raw = Random(f"c116/{tag}/{index}").randbytes(W * H)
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
    files, ledger, docs, crops, refs = {}, [], [], {}, []
    coverage, errors, census, forms = defaultdict(Counter), defaultdict(Counter), Counter(), defaultdict(set)
    for index in range(PAGES):
        spec = design(index)
        image, gold = base.compose(spec)
        refs.append(reference(spec, gold))
        census.update(redrawn_pages=int(_design(index)[1] > 0))
        for row in gold:
            for w in row["words"]:
                text = w["text"]
                census[kind(text)] += 1
                if not base.numeric(text):
                    core = text.rstrip(":")
                    latin = core.isascii()
                    forms[kind(text), "latin" if latin else "bengali"].add(core.casefold())
                    if latin:
                        capital = any(letter.isupper() for letter in core)
                        census["latin_capital_words" if capital else "latin_small_words"] += 1
                        if _lexicon().same_shape(core):
                            census["same_shape_capital_words" if capital else "same_shape_small_words"] += 1
        control = None
        for arm, seen, container, data, doc, error in encodings(engine, image, index):
            # The JPEG arms are checked against their own decoded pixels, the lossless arms against their raster.
            page, prepared, items = base.prepare(engine, spec, seen, gold, nonces[len(ledger)], container, data, doc, error)
            require(page.get("changed_pixels", 0) == 0, "Reader did not recover the stored raster")
            page.update(format=arm, container=container)
            ledger.append(page)
            docs.append(doc)
            files[f"originals/{page['original_sha256']}.{container}"] = data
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
    census.update({f"{group}_{script}_forms": len(found) for (group, script), found in forms.items()})
    meta = dict(version="c116-1", models=[PARENT, *FITS], reader=formats.READER,
                scripts={**formats.PINS, **base.PINS, **PINS},
                fonts_sha256=formats.FONTS, lexicon_sha256=LEXICON_SHA, pillow=PIL.__version__,
                case_mix=list(MIX), arms=list(ARMS), harness_sha256=digest(content.read(Path(__file__))),
                inputs_sha256=digest(blind), pages_sha256=digest(records), references_sha256=digest(roster),
                preparation=coverage, errors=errors, reference_words=census, unique_inputs=len(manifest))
    files["metadata.json"] = encode(meta)
    return files, ledger, docs, refs, meta


def recognition(ledger, emissions, withheld, refs):
    """One model's counts for each arm, its outcome on every word and page, and its sharp readings of each form."""
    groups, outcomes, forms = defaultdict(lambda: defaultdict(Counter)), {}, defaultdict(lambda: [0, 0])
    for page, lines, held in zip(ledger, emissions, withheld, strict=True):
        require(not held or not lines, "reading on a withheld page")
        gold = page["gold"]
        words, predicted = formats.flatten(gold), formats.flatten(lines)
        a, placed = pages.quality(gold, lines)
        b, assigned = pages.quality(words, predicted, digits=True)
        exact = bool(a["ordered_exact"] and b["ordered_exact"])
        audit = pilot.page(refs[page["index"]], None if held else base.observation(name(page["index"]), lines))
        wrong = bool(audit["numeric"]["raw_error_pages"])
        kinds, hits, case_hits = Counter(), [], []
        for i, w in enumerate(words):
            label, got = kind(w["text"]), assigned.get(i)
            right = got == w["text"]
            hits.append((label, right))
            split = None
            if not right and got is not None and got.casefold() == w["text"].casefold():
                split = case_split(w["text"], got)
            case_hits.append(split is not None)
            kinds.update({label + "_words": 1, label + "_exact": int(right),
                          "case_only": int(split is not None),
                          "case_same_shape": int(split in ("same_shape", "mixed")),
                          "case_other": int(split in ("other", "mixed")),
                          "case_mixed": int(split == "mixed")})
            if label != "numeric" and page["format"] in SHARP:
                tally = forms[label, w["text"].rstrip(":").casefold()]
                tally[0] += 1
                tally[1] += int(right)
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
            held=[hit for label, hit in hits if label == "held"], seen=[hit for label, hit in hits if label == "seen"],
            number=[hit for label, hit in hits if label == "numeric"], case=case_hits, page=[exact], sound=[not wrong])
    return groups, outcomes, forms


def stability(forms):
    """How many word forms a model read wrongly on the sharp arms: at least once, mostly, and every time."""
    out = defaultdict(Counter)
    for (label, _), (shown, right) in forms.items():
        out[label].update(forms=1, occurrences=shown, missed_once=int(right < shown),
                          missed_mostly=int(2 * right < shown), missed_always=int(right == 0))
    return out


def paired(first, second):
    """Counts of what both models got, what the second lost and what it gained, for each arm and the sharp arms."""
    out = defaultdict(Counter)
    for (arm, index), before in first.items():
        after = second[arm, index]
        for key, values in before.items():
            both = list(zip(values, after[key], strict=True))
            for scope in [arm] + ["sharp"] * (arm in SHARP):
                out[scope].update({key + "_both": sum(x and y for x, y in both),
                                   key + "_lost": sum(x and not y for x, y in both),
                                   key + "_gained": sum(not x and y for x, y in both),
                                   key + "_neither": sum(not x and not y for x, y in both)})
    return out


def totals(groups, arms):
    """Pooled counts over some arms."""
    def kinds(key):
        return sum(groups[a]["kinds"][key] for a in arms)

    return dict(ordinary_words=kinds("held_words") + kinds("seen_words"),
                ordinary_exact=kinds("held_exact") + kinds("seen_exact"),
                held_words=kinds("held_words"), held_exact=kinds("held_exact"),
                seen_words=kinds("seen_words"), seen_exact=kinds("seen_exact"),
                numeric_words=kinds("numeric_words"), numeric_exact=kinds("numeric_exact"),
                case_only=kinds("case_only"), case_same_shape=kinds("case_same_shape"),
                case_other=kinds("case_other"), case_mixed=kinds("case_mixed"),
                pages=sum(groups[a]["pages"]["pages"] for a in arms),
                complete=sum(groups[a]["pages"]["complete"] for a in arms),
                numeric_error_pages=sum(groups[a]["pages"]["numeric_error"] for a in arms))


def verdict(models):
    """The three lines fixed in the protocol, over the three seeds, each blur fit against its own control.

    Line 1 counts case-only errors whose flipped letters are same-shape or mixed, on the sharp arms. It is met
    when the summed blur count is no more than the summed control count and every blur fit shows fewer than the
    fewest case-only errors any Sharp 113 blur fit showed. Line 2 is Sharp 113's blur line: at most half the
    control's blur095 pages with a numeric error in at least two of the three seeds. Line 3 keeps Sharp 113's
    sharp-reading margins: no net loss of sharp numbers and at most 0.25% fewer sharp ordinary words.
    """
    pairs = [(models[f"control-{seed}"], models[f"blur-{seed}"]) for seed in SEEDS]
    control_case = [c["sharp"]["case_same_shape"] for c, _ in pairs]
    blur_case = [b["sharp"]["case_same_shape"] for _, b in pairs]
    case = dict(control_by_seed=control_case, blur_by_seed=blur_case, control_sum=sum(control_case),
                blur_sum=sum(blur_case), control_other=sum(c["sharp"]["case_other"] for c, _ in pairs),
                blur_other=sum(b["sharp"]["case_other"] for _, b in pairs),
                met=sum(blur_case) <= sum(control_case) and max(blur_case) < SHARP113_BLUR_CASE_MIN)
    knee = [(c[BLUR]["numeric_error_pages"], b[BLUR]["numeric_error_pages"]) for c, b in pairs]
    blur = dict(pages_by_seed=knee, seeds_halved=sum(2 * b <= c for c, b in knee),
                met=sum(2 * b <= c for c, b in knee) >= 2)
    words = models[f"control-{SEEDS[0]}"]["sharp"]["ordinary_words"]
    lost = [c["sharp"]["ordinary_exact"] - b["sharp"]["ordinary_exact"] for c, b in pairs]
    numbers = [b["sharp"]["numeric_exact"] - c["sharp"]["numeric_exact"] for c, b in pairs]
    sharp = dict(words_per_fit=words, lost_by_seed=lost, lost=sum(lost), change_by_seed=numbers, change=sum(numbers),
                 met=sum(numbers) >= 0 and 400 * sum(lost) <= len(SEEDS) * words)
    lines = dict(case=case, blur=blur, sharp=sharp)
    return dict(lines=lines, met=all(line["met"] for line in lines.values()))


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
    """The planned fits and the rebuilt stages, fixed after training and before any page is read."""
    info = content.parse(checked(path, pin))
    require(set(info) == {"version", "models", "stages"} and info["version"] == "c116-models-1"
            and info["stages"] == STAGES and type(info["models"]) is dict and set(info["models"]) == set(FITS)
            and all(set(m) == {"model_sha256", "config_sha256", "training_sha256", "development_exact",
                               "development_words", "stage", "seed"}
                    and all(re.fullmatch("[0-9a-f]{64}", m[k]) for k in ("model_sha256", "config_sha256",
                                                                         "training_sha256", "stage"))
                    for m in info["models"].values())
            and len({m["model_sha256"] for m in info["models"].values()}) == len(FITS)
            and all(m["seed"] == int(tag.split("-")[1]) and m["development_words"] == 4736
                    and m["stage"] == STAGES[tag.split("-")[0] + "_words"] for tag, m in info["models"].items())
            and all(len({info["models"][f"{arm}-{seed}"]["stage"] for seed in SEEDS}) == 1
                    for arm in ("control", "blur"))
            and info["models"]["control-1223"]["stage"] != info["models"]["blur-1223"]["stage"], "invalid model lock")
    return {tag: info["models"][tag] for tag in FITS}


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
    inputs = root / "inputs"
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
        groups, outcomes[tag], forms = recognition(ledger, raw, held, refs)
        result["models"][tag] = dict(observer=proof, groups=groups, sharp=totals(groups, SHARP),
                                     forms=stability(forms), **{arm: totals(groups, (arm,)) for arm in ARMS})
    for tag in FITS:
        result["against_parent"][tag] = paired(outcomes[PARENT], outcomes[tag])
    for seed in SEEDS:
        result["against_control"][str(seed)] = paired(outcomes[f"control-{seed}"], outcomes[f"blur-{seed}"])
    result.update(development={tag: m["development_exact"] for tag, m in models.items()},
                  verdict=verdict(result["models"]))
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