"""Invented printed pages on four unfamiliar one-column layouts, read from the original and one JPEG copy.

The design, typesetting and ledger rows use no Reader or model. The stage freezes every
byte before inference. See results/PAGES104-PROTOCOL.md.
"""
import argparse
import base64
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import re
import secrets
import time
import unicodedata

import PIL
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

if __package__:
    from . import pilot_score as pilot, reader_formats as formats
else:
    import pilot_score as pilot
    import reader_formats as formats

confidence, content, pages = formats.confidence, formats.content, formats.pages
checked, digest, encode, geometry = formats.checked, formats.digest, formats.encode, formats.geometry
require = formats.require
W, H = 1024, 1280
MARGIN = 40
LAYOUTS = ("memo", "ledger", "form", "dense")
FACES = ("Sans", "Serif")
WEIGHTS = ("Regular", "Bold")
DRAWS = 3
PAGES = 48
QUALITY = 78
ARMS = ("png", "jpeg")
MEDIA = "image/jpeg"
PINS = {"reader_formats.py": "7d3a3f19d80852c44263a1074d73572fe1b32f501798317f14f69c640b1f8d0b",
        "pilot_score.py": "9388c9b421605c96aadf7288ace313d1370d0c8f9ef9a74d1e9640463d9585c0",
        "numeric_safety.py": "e19c4757900f290d025ef02e0e45b34f41c392f3a283483836a9fb9a36e12306",
        "pilot_geometry.py": "2f530b22612e14827e2dcf9435b94c6de451188d42c1677ed01ea37a90a47de5"}
LEXICON = Path(__file__).resolve().parents[1] / "finetune/printed_words/vocabulary.py"
LEXICON_SHA = "77b4ca434f8db8695b5c5a4ed1bc182227f8f1f684a54b9ac39bc11ea7e8b419"
BN, EN = "০১২৩৪৫৬৭৮৯", "0123456789"
TO_BN = str.maketrans(EN, BN)
BN_WORDS = unicodedata.normalize("NFC", (
    "অফিস বিভাগ শাখা তালিকা বিবরণ পরিমাণ হিসাব জমা খরচ বাকি তারিখ নম্বর ক্রমিক গ্রাহক সরবরাহ অনুমোদন "
    "প্রাপ্তি স্মারক বিষয় সূত্র প্রেরক প্রাপক ঠিকানা মন্তব্য সংযুক্তি পরিদর্শন মজুদ চালান কিস্তি মেয়াদ")).split()
EN_WORDS = ("Office Branch Section Register Details Quantity Balance Deposit Expense Pending Supplier Customer "
            "Approval Received Subject Sender Address Remarks Attached Inspection Stock Invoice Instalment Expiry "
            "Serial Batch Counter Voucher").split()


def number(rng, kind, bengali):
    """One token in a single digit script. Only identifiers are guaranteed a leading zero."""
    def run(n, pool=EN):
        return "".join(rng.choice(pool) for _ in range(n))

    if kind == "id":
        text = "0" + run(rng.randint(4, 7))
    elif kind == "amount":
        text = f"{rng.randint(1000, 99999):,}" + (".%02d" % rng.randrange(100) if rng.random() < 0.5 else "")
    elif kind == "code":
        text = run(1, EN[1:]) + run(rng.randint(3, 5))
    elif kind == "date":
        text = "%02d/%02d/%d" % (rng.randint(1, 28), rng.randint(1, 12), rng.randint(2019, 2026))
    else:
        require(kind == "punctuated", "unknown numeric kind")
        text = run(rng.randint(2, 3)) + rng.choice("-/") + run(4)
    return text.translate(TO_BN) if bengali else text


def roster(rng, extra=0):
    """The required numeric tokens of one page, all distinct."""
    flip = lambda: rng.random() < 0.5
    plan = [("id", False), ("id", True), ("amount", False), ("amount", True), ("code", flip()), ("code", flip()),
            ("date", flip()), ("punctuated", flip())]
    plan += [(rng.choice(("id", "amount")), flip()) for _ in range(extra)]
    tokens = []
    for kind, bengali in plan:
        text = number(rng, kind, bengali)
        while text in tokens:
            text = number(rng, kind, bengali)
        tokens.append(text)
    return dict(ids=tokens[:2], amounts=tokens[2:4], pair=tokens[4:6], date=tokens[6], punctuated=tokens[7],
                extra=tokens[8:])


def word(rng):
    return rng.choice(BN_WORDS if rng.random() < 0.6 else EN_WORDS)


def cell(x, align, words):
    return dict(x=x, align=align, words=list(words))


def line(size, baseline, gap, *cells):
    return dict(size=size, baseline=baseline, gap=gap, cells=list(cells))


def memo(rng):
    n = roster(rng)
    body = [[word(rng) for _ in range(rng.randint(2, 4))] for _ in range(7)]
    for i, token in zip(rng.sample(range(7), 4), n["ids"] + n["amounts"], strict=True):
        body[i].insert(rng.randint(0, len(body[i])), token)
    y = 150
    rows = [line(39, y, 18, cell(W // 2, "center", [word(rng) for _ in range(3)]))]
    y += 96
    rows.append(line(30, y, 16, cell(W - 72, "right", [n["punctuated"], n["date"]])))
    for i, words in enumerate(body):
        y += (84, 104)[i % 2]
        rows.append(line(rng.randint(29, 32), y, rng.randint(13, 18), cell(72 + 48 * (not i), "left", words)))
    rows.append(line(32, y + 110, 16, cell(72, "left", [word(rng), *n["pair"]])))
    return rows


def ledger(rng):
    n = roster(rng, extra=2)
    total, *values = rng.sample(n["amounts"], 2) + n["ids"] + [n["date"], n["punctuated"]] + n["extra"]
    rng.shuffle(values)
    y = 150
    rows = [line(36, y, 18, cell(80, "left", [word(rng), word(rng)]), cell(W - 88, "right", n["pair"]))]
    for token in values:
        y += 112
        names = [word(rng) for _ in range(rng.randint(2, 3))]
        rows.append(line(rng.randint(30, 32), y, rng.randint(14, 18), cell(80, "left", names),
                         cell(W - 88, "right", [token])))
    rows.append(line(34, y + 140, 16, cell(80, "left", [word(rng) + ":"]), cell(W - 88, "right", [total])))
    return rows


def form(rng):
    n = roster(rng)
    values = [[t] for t in n["ids"] + n["amounts"] + [n["date"], n["punctuated"]]] + [n["pair"]]
    values += [[word(rng) for _ in range(rng.randint(1, 3))] for _ in range(5)]
    rng.shuffle(values)
    rows = []
    for i, value in enumerate(values):
        label = [word(rng) for _ in range(rng.randint(1, 2))]
        label[-1] += ":"
        rows.append(line(rng.randint(29, 31), 120 + 90 * i, rng.randint(13, 16), cell(64, "left", label),
                         cell(470, "left", value)))
    return rows


def dense(rng):
    n = roster(rng)
    groups = [[t] for t in n["ids"] + n["amounts"] + [n["date"], n["punctuated"]]] + [n["pair"]]
    body = [[word(rng) for _ in range(rng.randint(3, 5))] for _ in range(14)]
    for i, group in zip(rng.sample(range(14), 7), groups, strict=True):
        del body[i][6 - len(group) - 1:]
        at = rng.randint(0, len(body[i]))
        body[i][at:at] = group
    return [line(rng.randint(26, 29), 110 + 76 * i, rng.randint(12, 15), cell(56, "left", words))
            for i, words in enumerate(body)]


def design(index):
    require(type(index) is int and 0 <= index < PAGES, "unknown page")
    layout = LAYOUTS[index % 4]
    face, weight, draw = list(product(FACES, WEIGHTS, range(DRAWS)))[index // 4]
    rows = dict(memo=memo, ledger=ledger, form=form, dense=dense)[layout](Random(f"pages104/{index}"))
    for row in rows:
        for part in row["cells"]:
            part["words"] = [unicodedata.normalize("NFC", text) for text in part["words"]]
    return dict(index=index, layout=layout, face=face, weight=weight, draw=draw, rows=rows)


def typeface(spec, text, size):
    suffix = "Bengali" if text.isdecimal() or any("\u0980" <= c <= "\u09ff" for c in text) else ""
    path = formats.FONT_ROOT / f"Noto{spec['face']}{suffix}-{spec['weight']}.ttf"
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)


def compose(spec):
    """Typeset isolated words on shared baselines and retain every nonpaper pixel."""
    image = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(image)
    gold = []
    for row in spec["rows"]:
        baseline, words, edge = row["baseline"], [], MARGIN
        for part in row["cells"]:
            fonts = [typeface(spec, text, row["size"]) for text in part["words"]]
            inks = [draw.textbbox((0, 0), text, font=font, anchor="ls")
                    for text, font in zip(part["words"], fonts, strict=True)]
            width = sum(r - l for l, _, r, _ in inks) + row["gap"] * (len(inks) - 1)
            x = part["x"] - dict(left=0, center=width // 2, right=width)[part["align"]]
            for text, font, (left, top, right, bottom) in zip(part["words"], fonts, inks, strict=True):
                y, end = baseline + top, x + right - left
                require(edge <= x < end <= W - MARGIN and MARGIN <= y < baseline + bottom <= H - MARGIN,
                        "text overflow")
                draw.text((x - left, baseline), text, font=font, anchor="ls", fill=0)
                a, b, c, d = ImageOps.invert(image.crop((x, y, end, baseline + bottom))).getbbox()
                words.append(dict(text=text, box=[x + a, y + b, x + c, y + d]))
                x, edge = end + row["gap"], end + 8
        boxes = [w["box"] for w in words]
        box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        require(not gold or gold[-1]["box"][3] + 24 <= box[1], "crowded lines")
        gold.append(dict(text=" ".join(w["text"] for w in words), box=box, words=words))
    remaining = ImageOps.invert(image)
    for row in gold:
        for w in row["words"]:
            remaining.paste(0, tuple(w["box"]))
    require(not remaining.getbbox(), "unaccounted source ink")
    return image, gold


def jpeg(image):
    """One upright baseline copy of the same raster, without metadata."""
    require(image.mode == "L" and image.size == (W, H), "unexpected original")
    out = BytesIO()
    image.save(out, "JPEG", quality=QUALITY, optimize=False, progressive=False)
    return out.getvalue()


def numeric(text):
    return any(c.isdecimal() for c in text)


def poly(box):
    a, b, c, d = box
    return [[a, b], [c, b], [c, d], [a, d]]


def record(row):
    return dict(poly=poly(row["box"]), words=[dict(poly=poly(w["box"]), text=w["text"], before=" " if i else "")
                                              for i, w in enumerate(row["words"])])


def name(index):
    return "pages104-%02d" % index


def reference(spec, gold):
    """Every numeric word is its own field. Words on one line are separated by one space."""
    words = [w["text"] for row in gold for w in row["words"]]
    return dict(id=name(spec["index"]), document=name(spec["index"]), width=W, height=H, kind="printed",
                lines=list(map(record, gold)), fields=[[i] for i, text in enumerate(words) if numeric(text)])


def observation(page, lines):
    """The offline harness has no caller-visible notice. Every observed page is automatic."""
    return dict(id=page, lines=[record(row) for row in lines if row["words"]], page_state="auto",
                field_states={}, output_states={})


def preflight():
    formats.preflight()
    for file, pin in PINS.items():
        checked(Path(__file__).with_name(file), pin)


def lexicon():
    """Surface forms in the reader's original training word lists. They only label reference words."""
    checked(LEXICON, LEXICON_SHA)
    spec = spec_from_file_location("_pages104_lexicon", LEXICON)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return {unicodedata.normalize("NFC", w) for table in (module.BN, module.EN)
            for text in table.values() for w in text.split()}


def kind(text, known):
    return "numeric" if numeric(text) else "lexicon" if text.rstrip(":") in known else "new"


def encodings(engine, image):
    """Each arm's stored bytes with Reader's rendered document. The original needs no conversion."""
    yield "png", base64.b64decode(engine.png.encode(W, H, image.tobytes())), None, None
    data, document, error = jpeg(image), None, None
    try:
        document, = engine.documents.render_pages(data, MEDIA, first_page=1, last_page=1, max_pages=1,
                                                   deadline=time.monotonic() + 9)
    except engine.documents.DocumentError as exc:
        if exc.code.startswith("decoder_"):
            raise
        error = exc.code
    except TimeoutError:
        error = "timeout"
    yield "jpeg", data, document, error


def rendered(engine, page, source, data, document):
    """The composed raster is the fixed truth for both arms."""
    if document is not None:
        require((document.page, document.page_count, document.orientation, document.media_type) == (1, 1, 1, MEDIA)
                and (document.source_width, document.source_height) == (W, H), "source frame mismatch")
        encoded = document.image_base64
    else:
        require(page["format"] == "png", "missing rendered page")
        encoded = base64.b64encode(data).decode()
    width, height, pixels = engine.png.decode(encoded)
    require((width, height) == (W, H), "unexpected rescaling")
    if page["format"] == "jpeg":
        with Image.open(BytesIO(data)) as photo:
            require(photo.mode == "L" and photo.size == (W, H) and not photo.getexif()
                    and photo.tobytes() == pixels, "changed JPEG decoding")
    else:
        require(source.tobytes() == pixels, "lossless source changed")
    histogram = ImageChops.difference(source, Image.frombytes("L", (W, H), pixels)).histogram()
    page.update(raster_sha256=digest(base64.b64decode(encoded)), changed_pixels=W * H - histogram[0],
                absolute_error=sum(i * n for i, n in enumerate(histogram)))
    return encoded


def source_box(document, box):
    expected = pages.turn_box(box, 0, W, H)
    require(document is None or document.source_bounds(box) == expected, "wrong source mapping")
    return expected


def prepare(engine, spec, source, gold, nonce, arm, data, document, error):
    page = dict(index=spec["index"], layout=spec["layout"], face=spec["face"], weight=spec["weight"],
                draw=spec["draw"], format=arm, original_sha256=digest(data), number=1, total=1, gold=gold)
    if error:
        return dict(page, nonce=nonce, error=error, copy=None, bands=[]), None, {}
    encoded = rendered(engine, page, source, data, document)
    info, copy, items = pages.prepare(engine, encoded, 0, nonce)
    page.update(info)
    if document and page["copy"]:
        page["copy"]["copy_version"] += "-" + nonce
        for i, band in enumerate(page["bands"]):
            band["crop_version"] = f"doc-line-v1-{nonce}-{i}"
    for row in gold:
        for node in (row, *row["words"]):
            source_box(document, node["box"])
    for band in page["bands"]:
        band["source"] = source_box(document, band["original"])
    return page, copy, items


def build(engine, nonces):
    preflight()
    require(len(nonces) == len(set(nonces)) == PAGES * len(ARMS)
            and all(re.fullmatch("[0-9a-f]{32}", s) for s in nonces), "invalid occurrence versions")
    known = lexicon()
    files, ledger, docs, crops, refs = {}, [], [], {}, []
    coverage, errors, census = defaultdict(Counter), defaultdict(Counter), Counter()
    for index in range(PAGES):
        spec = design(index)
        image, gold = compose(spec)
        refs.append(reference(spec, gold))
        census.update(kind(w["text"], known) for row in gold for w in row["words"])
        control = None
        for arm, data, doc, error in encodings(engine, image):
            page, prepared, items = prepare(engine, spec, image, gold, nonces[len(ledger)], arm, data, doc, error)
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
    files["references.jsonl"] = roster_rows = b"".join(map(encode, refs))
    meta = dict(version="pages104-1", reader=formats.READER, scripts={**formats.PINS, **PINS},
                fonts_sha256=formats.FONTS, lexicon_sha256=LEXICON_SHA, pillow=PIL.__version__, quality=QUALITY,
                harness_sha256=digest(content.read(Path(__file__))), inputs_sha256=digest(blind),
                pages_sha256=digest(records), references_sha256=digest(roster_rows), preparation=coverage,
                errors=errors, reference_words=census, unique_inputs=len(manifest))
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


def mapped(page, doc, observations):
    """Retain all raw emissions in document order, including empty words."""
    out = []
    for band in page["bands"] if not page["error"] else ():
        obs = observations[band["id"]]
        top, end = band["bounds"][1::2]
        require((obs["width"], obs["height"]) == (W, end - top), "wrong crop size")
        if not obs["words"]:
            continue

        def lift(box):
            l, t, r, b = box
            return source_box(doc, [l, t + top, r, b + top])

        words = [dict(text=w["text"], box=lift(w["box"]), score=w["score"]) for w in obs["words"]]
        out.append(dict(id=band["id"], text=" ".join(w["text"] for w in words), box=lift(obs["extent"]), words=words))
    return out


def recognition(ledger, emissions, withheld, known):
    """Unconditional line, word, digit and page outcomes. A withheld page keeps its references."""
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
            label = kind(w["text"], known)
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
    for index in range(PAGES):
        base, copy = outcomes["png", index], outcomes["jpeg", index]
        for scope in ("all", LAYOUTS[index % 4]):
            for key in base:
                both = list(zip(base[key], copy[key], strict=True))
                paired[scope].update({key + "_both": sum(x and y for x, y in both),
                                      key + "_lost": sum(x and not y for x, y in both),
                                      key + "_gained": sum(not x and y for x, y in both),
                                      key + "_neither": sum(not x and not y for x, y in both)})
    return dict(groups=groups, jpeg_against_png=paired)


def accounting(ledger, emissions, withheld, refs):
    """Pilot ledger counts for each arm. A withheld page has no observation and no notice."""
    out = {}
    for arm in ARMS:
        rows = {page["index"]: observation(name(page["index"]), lines)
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
    return dict(recognition(ledger, emissions, withheld, known), ledger=accounting(ledger, emissions, withheld, refs))


def score(engine, root, verified, run, run_sha, calibration_dir=None, model=None):
    ledger, docs, refs, meta = verified
    checked(run / "summary.json", run_sha)
    inputs = root / "inputs"
    proof, rows = confidence.load_run(run, inputs, meta["inputs_sha256"])
    require(proof["summary"] == run_sha and proof["count"] == meta["unique_inputs"], "wrong observer")
    observed = {row["id"]: row for row in rows}
    known = lexicon()
    raw = [mapped(p, doc, observed) for p, doc in zip(ledger, docs, strict=True)]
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
