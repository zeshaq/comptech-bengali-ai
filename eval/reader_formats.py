"""One frozen OCR observer across four encodings of newly invented printed pages."""
import argparse
import base64
from collections import Counter, defaultdict
from contextlib import contextmanager
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import sys
from tempfile import TemporaryDirectory
import time
import unicodedata
import zlib

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

import printed_confidence as confidence
import reader_line_content as content
import reader_receipt_pages as pages
from reader_receipt_pages import checked, digest, encode, geometry, require

READER = "0912773fb9b05cad75ceda32fc39e7e1b21575dd"
MODULES = (*content.MODULES, "documents", "document_lab", "_native", "_worker", "_raster", "_pdf")
MODEL = "e3c2ee9a15fab3e56ed5069ce9210aec49faa99189798b4c6d651838336e1d61"
PINS = {**pages.PINS,
        "reader_receipt_pages.py": "4d5513879f722066d454c2041c8f4105763abac48f5963ccef2586c6931b21ff",
        "printed_confidence.py": "4eeabbe5bb19dbe806328e0dc5c7101cd82813b9c877e0d7fc5aa7771538c313",
        "line_confidence.py": "d3d2f9d79d31e1be972e9fafa37ec77be991b5acec3a92c4cbf8c2095ba50455"}
FONT_ROOT = Path("/usr/share/fonts/truetype/noto")
FONTS = "816d21bd2eec915e9f03412f8e6379075aae97019d872135334b50b5c1ce0a87"
W, H = 880, 624
FORMATS = ("png", "pdf", "jpeg", "tiff")
MEDIA = dict(pdf="application/pdf", jpeg="image/jpeg", tiff="image/tiff")
BN = "০১২৩৪৫৬৭৮৯"
EN = "0123456789"
# Title, subtitle, two instructions, two field names and a fresh base number.
TOPICS = (
    ("শিশুদের ছায়ানাট্য", "Shadow theatre workshop", "নিজের পুতুল সঙ্গে আনুন",
     "Meet behind the stage", "আসন সংকেত", "Puppet tag", "04371"),
    ("ছাদ বাগানের চারা", "Rooftop garden exchange", "চারা নেওয়ার আগে টব ধুয়ে নিন",
     "Return spare pots here", "চারার তালিকা", "Plant tray", "00725"),
    ("মাটির বাঁশির আসর", "Clay flute circle", "শুকনো বাঁশি আলাদা রাখুন",
     "Store cracked flutes separately", "সুরের দল", "Clay sample", "06294"),
    ("রাতের আকাশ পাঠ", "Evening sky survey", "দূরবিনে আলো ফেলবেন না",
     "Use the north staircase", "পর্যবেক্ষণ দল", "Lens case", "00516"),
    ("পুরোনো ছবি সংরক্ষণ", "Photo archive clinic", "খামের গায়ে সাল লিখুন",
     "Keep the negatives dry", "সংগ্রহ সূচি", "Film sleeve", "03842"),
    ("নকশিকাঁথার প্রদর্শনী", "Quilt exhibition", "কাঁথা ভাঁজ করবেন না",
     "Hang the blue quilt first", "শিল্পী পরিচিতি", "Display rail", "00183"),
    ("পাখির ডাক গণনা", "Bird call census", "প্রতিটি ডাক একবার গুনুন",
     "Record the first sound", "বনের পথ", "Sound recorder", "05628"),
    ("নৌকার পাল মেরামত", "Sail repair register", "সেলাইয়ের পর পাল খুলুন",
     "Check the corner seams", "নৌকার সংকেত", "Canvas roll", "00954"),
)


def preflight():
    for name, pin in PINS.items():
        checked(Path(__file__).with_name(name), pin)
    fonts = sorted(FONT_ROOT / f"Noto{face}{lang}-{weight}.ttf"
                   for face in ("Sans", "Serif") for lang in ("", "Bengali") for weight in ("Regular", "Bold"))
    require(digest(b"".join(p.read_bytes() for p in fonts)) == FONTS, "unexpected typefaces")


@contextmanager
def pinned(repository):
    """Only a local immutable archive. Reader starts its own isolated document workers."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        content.export(repository, READER, root, *(f"reader/{n}.py" for n in MODULES))
        name = "_formats_" + secrets.token_hex(12)
        spec = spec_from_file_location(name, root / "reader/__init__.py")
        package = sys.modules[name] = module_from_spec(spec)
        try:
            spec.loader.exec_module(package)
            yield import_module(name + ".engine")
        finally:
            for key in tuple(sys.modules):
                if key == name or key.startswith(name + "."):
                    del sys.modules[key]


def design(pair, member):
    topic, script = divmod(pair, 2)
    title, sub, note, instruction, bn, en, base = TOPICS[topic]
    face = ("Sans", "Serif")[(topic + script) % 2]
    weight = ("Regular", "Bold")[(topic // 2 + script) % 2]
    alphabet = BN if (topic // 4 + topic // 2 + script) % 2 else EN
    digits = base.translate(str.maketrans(EN, alphabet))
    if member:
        index = 2 + topic % 3
        other = EN if alphabet == BN else BN
        char = other[int(base[index])] if script else alphabet[(int(base[index]) + 4) % 10]
        digits = digits[:index] + char + digits[index+1:]
    field = (en if script else bn) + " " + digits
    anchor = f"কক্ষ {BN[topic + 1]} Desk 0{8 - topic}"
    rows = [title, sub, note, instruction, anchor]
    changed = 2 + (topic + script) % 3
    rows.insert(changed, field)
    return dict(pair=pair, member=member, edit="script" if script else "value", face=face, weight=weight,
                changed=changed, rows=[unicodedata.normalize("NFC", x) for x in rows],
                exif=8 if (topic // 4 + topic) % 2 else 6, white=(topic // 4 + script) % 2 == 1)


def compose(spec):
    """Typeset isolated words on shared baselines and retain every nonpaper pixel."""
    image = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(image)
    gold = []
    for i, label in enumerate(spec["rows"]):
        x = 50 + 14 * ((i + spec["pair"]) % 3)
        baseline = 83 + 94 * i
        gap = (16, 13, 17, 14, 16, 18)[i]
        size = (39, 30, 32, 29, 31, 28)[i]
        words = []
        for text in label.split():
            suffix = "Bengali" if text.isdecimal() or any("\u0980" <= c <= "\u09ff" for c in text) else ""
            path = FONT_ROOT / f"Noto{spec['face']}{suffix}-{spec['weight']}.ttf"
            font = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font, anchor="ls")
            y = baseline + top
            require(0 < y < baseline + bottom < H and x + right - left < W - 24, "text overflow")
            draw.text((x-left, baseline), text, font=font, anchor="ls", fill=0)
            area = (x, y, x + right-left, baseline + bottom)
            a, b, c, d = ImageOps.invert(image.crop(area)).getbbox()
            words.append(dict(text=text, box=[x+a, y+b, x+c, y+d]))
            x += right - left + gap
        box = confidence.lc.rectangle([w["box"] for w in words])
        require(not gold or gold[-1]["box"][3] + 20 < box[1], "crowded lines")
        gold.append(dict(text=label, box=box, words=words))
    remaining = ImageOps.invert(image)
    for row in gold:
        for w in row["words"]:
            remaining.paste(0, w["box"])
    require(not remaining.getbbox(), "unaccounted source ink")
    return image, gold


def scan_pdf(image):
    """Static, lossless image XObject occupying the full page at 144 dpi."""
    width, height = image.size
    require(image.mode == "L" and width % 2 == height % 2 == 0, "unexpected scan")
    a, b = width // 2, height // 2
    pixels = zlib.compress(image.tobytes(), 9)
    command = f"q {a} 0 0 {b} 0 0 cm /Scan Do Q".encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {a} {b}] ".encode()
               + b"/Resources << /XObject << /Scan 4 0 R >> >> /Contents 5 0 R >>",
               f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} ".encode()
               + b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
               + f"/Length {len(pixels)} >>\nstream\n".encode() + pixels + b"\nendstream",
               f"<< /Length {len(command)} >>\nstream\n".encode() + command + b"\nendstream"]
    pdf = bytearray(b"%PDF-1.4\n%\xff\xff\xff\xff\n")
    table = bytearray(b"xref\n0 6\n0000000000 65535 f \n")
    for i, obj in enumerate(objects, 1):
        table.extend(f"{len(pdf):010} 00000 n \n".encode())
        pdf.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    return bytes(pdf + table + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{len(pdf)}\n%%EOF\n".encode())


def jpeg(image, orientation):
    require(orientation in (6, 8), "unexpected orientation")
    exif = Image.Exif()
    exif[274] = orientation
    out = BytesIO()
    pages.rotate(image, 90 if orientation == 6 else 270).save(out, "JPEG", quality=85, exif=exif)
    return out.getvalue()


def tiff(images, white):
    require(len(images) == 2, "expected a pair")
    out = BytesIO()
    images[0].save(out, "TIFF", save_all=True, append_images=images[1:],
                   compression="raw", tiffinfo={262: int(not white)})
    data = out.getvalue()
    with Image.open(BytesIO(data)) as tif:
        require(tif.n_frames == 2, "wrong page count")
        for i, source in enumerate(images):
            tif.seek(i)
            tags = tif.tag_v2
            stored = b"".join(data[x:x+n] for x, n in zip(tags[273], tags[279], strict=True))
            expected = ImageOps.invert(source) if white else source
            require(tags[262] == int(not white) and stored == expected.tobytes(), "wrong TIFF polarity or order")
    return data


def stored(box, orientation):
    """Independently rotate upright coordinates back onto stored JPEG pixels."""
    turn = {1: 0, 6: 90, 8: 270}[orientation]
    return pages.turn_box(box, turn, W, H)


def documents(engine, specs, images, kind):
    if kind == "tiff":
        groups = [(tiff(images, specs[0]["white"]), range(2))]
    else:
        make = dict(png=lambda i: base64.b64decode(engine.png.encode(W, H, images[i].tobytes())),
                    jpeg=lambda i: jpeg(images[i], specs[i]["exif"]), pdf=lambda i: scan_pdf(images[i]))
        groups = [(make[kind](i), [i]) for i in range(2)]
    for data, indices in groups:
        error = None
        rendered = [None] * len(indices)
        if kind in MEDIA:
            try:
                rendered = engine.documents.render_pages(data, MEDIA[kind], first_page=1, last_page=len(indices),
                                                          max_pages=len(indices), deadline=time.monotonic()+9)
            except engine.documents.DocumentError as exc:
                if exc.code.startswith("decoder_"):
                    raise
                error = exc.code
            except TimeoutError:
                error = "timeout"
        for i, document in zip(indices, rendered, strict=True):
            yield i, data, document, error


def render_check(engine, page, source, data, document):
    """The original scan raster is the fixed truth for every encoding."""
    kind, orientation = page["format"], page["orientation"]
    if document is not None:
        size = (H, W) if orientation != 1 else (W, H)
        require((document.page, document.page_count, document.orientation) ==
                (page["number"], page["total"], orientation) and document.media_type == MEDIA[kind]
                and size == (document.source_width, document.source_height), "source frame mismatch")
        if kind == "pdf":
            require((document.dpi, document.rotation, document.crop_box) == (144, 0, (0, 0, W/2, H/2)),
                    "changed PDF raster")
        encoded = document.image_base64
    else:
        require(kind == "png", "missing rendered page")
        encoded = base64.b64encode(data).decode()
    width, height, pixels = engine.png.decode(encoded)
    require((width, height) == (W, H), "unexpected rescaling")
    if kind == "jpeg":
        with Image.open(BytesIO(data)) as photo:
            require(photo.getexif()[274] == orientation and photo.size == (H, W)
                    and ImageOps.exif_transpose(photo).tobytes() == pixels, "changed JPEG transform")
    if kind in ("png", "tiff"):
        require(source.tobytes() == pixels, "lossless source changed")
    histogram = ImageChops.difference(source, Image.frombytes("L", (W, H), pixels)).histogram()
    page.update(raster_sha256=digest(base64.b64decode(encoded)), changed_pixels=W*H-histogram[0],
                absolute_error=sum(i*n for i, n in enumerate(histogram)))
    return encoded


def check_mapping(page, document, box):
    expected = stored(box, page["orientation"])
    if document is not None:
        require(document.source_bounds(box) == expected, "wrong source mapping")
    return expected


def prepare(engine, spec, source, gold, nonce, kind, data, document, error):
    tiff_page = kind == "tiff"
    page = dict(pair=spec["pair"], member=spec["member"], edit=spec["edit"], changed=spec["changed"],
                format=kind, orientation=spec["exif"] if kind == "jpeg" else 1,
                white_is_zero=spec["white"] if tiff_page else None, original_sha256=digest(data),
                number=spec["member"]+1 if tiff_page else 1, total=2 if tiff_page else 1, gold=gold)
    if error:
        return dict(page, nonce=nonce, error=error, copy=None, bands=[]), None, {}
    encoded = render_check(engine, page, source, data, document)
    info, copy, items = pages.prepare(engine, encoded, 0, nonce)
    page.update(info)
    if document and page["copy"]:
        page["copy"]["copy_version"] += "-" + nonce
        for i, band in enumerate(page["bands"]):
            band["crop_version"] = f"doc-line-v1-{nonce}-{i}"
    for line in gold:
        for node in (line, *line["words"]):
            check_mapping(page, document, node["box"])
    for band in page["bands"]:
        band["source"] = check_mapping(page, document, band["original"])
    return page, copy, items


def build(engine, nonces):
    preflight()
    require(len(nonces) == len(set(nonces)) == 128 and all(re.fullmatch("[0-9a-f]{32}", s) for s in nonces),
            "invalid occurrence versions")
    files, ledger, docs, crops = {}, [], [], {}
    coverage, errors = defaultdict(Counter), defaultdict(Counter)
    for pair in range(16):
        specs = [design(pair, i) for i in (0, 1)]
        images, gold = zip(*(compose(s) for s in specs), strict=True)
        for kind in FORMATS:
            for i, data, doc, error in documents(engine, specs, images, kind):
                page, prepared, items = prepare(engine, specs[i], images[i], gold[i], nonces[len(ledger)],
                                                 kind, data, doc, error)
                ledger.append(page)
                docs.append(doc)
                files[f"originals/{page['original_sha256']}.{kind}"] = data
                if prepared is not None:
                    files[f"copies/{page['prepared_sha256']}.png"] = prepared
                if page["error"]:
                    errors[kind][page["error"]] += 1
                crops.update(items)
                stats = coverage[kind]
                stats.update(pages.coverage(page))
                stats.update(words=sum(len(x["words"]) for x in gold[i]), rendered=int(not error),
                             changed_pixels=page.get("changed_pixels", 0), absolute_error=page.get("absolute_error", 0))
                if kind == "png":
                    specs[i]["control"] = page
                ref = specs[i]["control"]
                stats.update(same_raster=int(not error and page["raster_sha256"] == ref["raster_sha256"]),
                             same_copy=int(prepared is not None and page["prepared_sha256"] == ref["prepared_sha256"]),
                             same_bands=int(not page["error"] and [b["bounds"] for b in page["bands"]] ==
                                            [b["bounds"] for b in ref["bands"]]))
    versions = [band["crop_version"] for p in ledger for band in p["bands"]]
    require(len(versions) == len(set(versions)) and all(engine.identifier(v) for v in versions)
            and len(ledger) == 128 and len([k for k in files if k.startswith("originals/")]) == 112
            and crops, "lost a version, document or input population")
    manifest = []
    for key, raw in sorted(crops.items()):
        with Image.open(BytesIO(raw)) as image:
            manifest.append(dict(id=key, image_sha256=key, img=key+".png", width=image.width, height=image.height))
        files["inputs/"+key+".png"] = raw
    files["inputs/manifest.jsonl"] = blind = b"".join(map(encode, manifest))
    files["pages.jsonl"] = records = b"".join(map(encode, ledger))
    meta = dict(version="reader-formats-1", reader=READER, scripts=PINS, fonts_sha256=FONTS,
                harness_sha256=digest(content.read(Path(__file__))), inputs_sha256=digest(blind),
                pages_sha256=digest(records), preparation=coverage, errors=errors, unique_inputs=len(manifest))
    files["metadata.json"] = encode(meta)
    return files, ledger, docs, meta


def stage(engine, root):
    geometry.private(root.parent)
    require(not root.exists() and not root.is_symlink(), "use a fresh private directory")
    files, _, _, meta = build(engine, [secrets.token_hex(16) for _ in range(128)])
    root.mkdir(mode=0o700)
    for name in ("inputs", "originals", "copies"):
        (root/name).mkdir(mode=0o700)
    for name, data in files.items():
        with (root/name).open("xb") as dest:
            dest.write(data)
    pages.check_tree(root, files)
    return dict(meta, lock_sha256=digest(files["metadata.json"]))


def verify(engine, root, lock_sha):
    geometry.private(root)
    locked = content.parse(checked(root/"metadata.json", lock_sha))
    rows = checked(root/"pages.jsonl", locked["pages_sha256"])
    files, ledger, docs, meta = build(engine, [content.parse(row)["nonce"] for row in rows.splitlines()])
    pages.check_tree(root, files)
    return ledger, docs, dict(meta, lock_sha256=lock_sha)


def mapped(page, doc, observations):
    """Retain all raw emissions in document order, including empty words."""
    out = []
    for band in page["bands"] if not page["error"] else ():
        obs = observations[band["id"]]
        top, end = band["bounds"][1::2]
        require((obs["width"], obs["height"]) == (W, end-top), "wrong crop size")
        if not obs["words"]:
            continue

        def lift(box):
            l, t, r, b = box
            return check_mapping(page, doc, [l, t+top, r, b+top])

        words = [dict(text=w["text"], box=lift(w["box"]), score=w["score"]) for w in obs["words"]]
        out.append(dict(id=band["id"], text=" ".join(w["text"] for w in words), box=lift(obs["extent"]), words=words))
    return out


def validated(engine, page, doc, triples, raw):
    """Exercise a separate local content copy. A rejected crop discards the page."""
    lines, rejected = [], Counter()
    for band in page["bands"] if not page["error"] else ():
        try:
            lines.append(content.exercise(engine, *triples[band["id"]], band["crop_version"],
                                          top=band["bounds"][1], copy=page["copy"]))
        except content.Rejected as exc:
            rejected[str(exc)] += 1
    stats = Counter(accepted=int(bool(lines) and not rejected), rejected=int(bool(rejected)),
                    rejected_crops=rejected.total(), discarded_lines=len(lines) if rejected else 0)
    if rejected or page["error"]:
        return [], stats, rejected
    require(len(lines) == len(page["bands"]), "wrong line population")
    if doc:
        require(digest(base64.b64decode(doc.image_base64, validate=True)) == page["raster_sha256"],
                "wrong document raster")
        raster_version = f"{doc.conversion}-{page['nonce']}"
        version = "local-" + page["original_sha256"]
        copy = page["copy"].copy()
        output = dict(lines=lines)
        engine.document_lab.bind(output, doc, version, raster_version, copy, lambda: None)
        require(output["page_count"] == page["total"] and output["page"] == copy["page"] == page["number"]
                and output["raster"]["image_base64"] == doc.image_base64
                and (output["source"]["width"], output["source"]["height"]) == (doc.source_width, doc.source_height),
                "wrong page binding")
    for line, expected in zip(lines, raw, strict=True):
        for item, obs in zip([line, *line["words"]], [expected, *expected["words"]], strict=True):
            box, original = item["box"], item["original_box"]
            require(item["text"] == obs["text"] and box["page"] == original["page"] == page["number"]
                    and box["bounds"] == original["bounds"], "changed content or location")
            if doc:
                source = item["source_box"]
                require(source["page"] == page["number"] and source["document_version"] == version
                        and source["copy_version"] == output["source"]["copy_version"]
                        and original["copy_version"] == raster_version, "wrong stored page")
            else:
                source = original
            require(source["bounds"] == obs["box"], "different raw and content positions")
    return raw, stats, rejected


def source_truth(page):
    def node(item):
        return dict(text=item["text"], box=stored(item["box"], page["orientation"]))
    return [dict(node(line), words=[node(w) for w in line["words"]]) for line in page["gold"]]


def flatten(lines):
    return [word for line in lines for word in line["words"]]


def recognition(ledger, emissions):
    """All-or-nothing page accuracy plus unconditional line, word and digit outcomes."""
    groups = defaultdict(lambda: defaultdict(Counter))
    outcomes, edits = {}, defaultdict(lambda: defaultdict(Counter))
    for page, lines in zip(ledger, emissions, strict=True):
        fmt, pair, member = page["format"], page["pair"], page["member"]
        gold = source_truth(page)
        words, predicted = flatten(gold), flatten(lines)
        a, placed = pages.quality(gold, lines)
        b, assigned = pages.quality(words, predicted, digits=True)
        exact = bool(a["ordered_exact"] and b["ordered_exact"])
        keys = [fmt]
        if fmt == "jpeg":
            keys.append("jpeg_exif_" + str(page["orientation"]))
        if fmt == "tiff":
            keys.extend(["tiff_white_zero" if page["white_is_zero"] else "tiff_black_zero",
                         "tiff_page_" + str(page["number"])])
        for key in keys:
            group = groups[key]
            group["lines"].update(a)
            group["words"].update(b)
            group["pages"].update(pages=1, preprocessing_failed=int(bool(page["error"])),
                                  text_exact=int([x["text"] for x in lines] == [x["text"] for x in gold]),
                                  empty_regions=sum(not w["text"] for w in predicted), positioned_exact=int(exact))
        field = len(flatten(gold[:page["changed"]+1])) - 1
        hits = dict(word=[assigned.get(i) == w["text"] for i, w in enumerate(words)],
                    line=[placed.get(i) == l["text"] for i, l in enumerate(gold)], page=[exact],
                    digit=[geometry.digits(assigned.get(i, "")) == geometry.digits(w["text"])
                           for i, w in enumerate(words) if geometry.digits(w["text"])])
        outcomes[fmt, pair, member] = (hits, assigned.get(field), words[field]["text"])
    paired = defaultdict(Counter)
    for page in ledger:
        fmt, pair, member = page["format"], page["pair"], page["member"]
        hits, answer, label = outcomes[fmt, pair, member]
        if member:
            first, before, initial = outcomes[fmt, pair, 0]
            require(initial != label, "missing edit")
            edits[fmt][page["edit"]].update(pairs=1, both_pages_exact=int(first["page"][0] and hits["page"][0]),
                                             both_edits_located=int(None not in (before, answer)),
                                             both_edits_exact=int(before == initial and answer == label),
                                             observed_change=int(bool(before and answer and before != answer)))
        if fmt != "png":
            baseline = outcomes["png", pair, member][0]
            for key, values in hits.items():
                matched = list(zip(baseline[key], values, strict=True))
                paired[fmt][key+"_gained"] += sum(not x and y for x, y in matched)
                paired[fmt][key+"_lost"] += sum(x and not y for x, y in matched)
    return dict(groups=groups, paired_with_png=paired, edits=edits)


def reliability(ledger, emissions, scores):
    """Score only emitted items, including extras. Keep reference counts and missing items separate."""
    samples, gold = defaultdict(lambda: defaultdict(list)), defaultdict(Counter)
    for page, lines in zip(ledger, emissions, strict=True):
        fmt = page["format"]
        truth = source_truth(page)
        refs, words = flatten(truth), flatten(lines)
        gold[fmt].update(word=len(refs), line=len(truth))
        word_matches = dict(pages.match(refs, words))
        line_matches = dict(pages.match(truth, lines))
        index = 0
        for i, line in enumerate(lines):
            probs = scores[line["id"]]
            for word, p in zip(line["words"], probs["word_scores"], strict=True):
                ok = index in word_matches and word["text"] == refs[word_matches[index]]["text"]
                samples[fmt]["word_ctc"].append((word["score"], ok))
                samples[fmt]["word_estimate"].append((p, ok))
                index += 1
            ok = i in line_matches and bool(pages.quality(truth[line_matches[i]]["words"], line["words"])[0]["ordered_exact"])
            samples[fmt]["line_estimate"].append((probs["line_score"], ok))
    return {fmt: {key: confidence.reliability(samples[fmt][key], gold[fmt][key.split("_")[0]])
                  for key in ("word_ctc", "word_estimate", "line_estimate")} for fmt in FORMATS}


def calibration(root, model_path, proof, rows):
    """Recompute the frozen estimates, then check both private score files byte for byte."""
    geometry.private(root)
    model = confidence.load_model(model_path, MODEL)
    scores = [confidence.lc.apply(model["heads"], row) for row in rows]
    data = b"".join(map(confidence.pack, scores))
    receipt = dict(model_sha256=MODEL, input=proof, scores_sha256=digest(data), n=len(scores),
                   no_line=sum(s["line_score"] is None for s in scores), code=confidence.scripts())
    require(content.read(root / "scored.jsonl") == data
            and content.read(root / "receipt.json") == confidence.pack(receipt), "changed calibrated evidence")
    return scores, digest(confidence.pack(receipt))


def score(engine, root, verified, run, run_sha, calibration_dir=None, model=None):
    ledger, docs, meta = verified
    checked(run/"summary.json", run_sha)
    inputs = root / "inputs"
    proof, rows = confidence.load_run(run, inputs, meta["inputs_sha256"])
    require(proof["summary"] == run_sha and proof["count"] == meta["unique_inputs"], "wrong observer")
    observed = {row["id"]: row for row in rows}
    raw = [mapped(p, doc, observed) for p, doc in zip(ledger, docs, strict=True)]
    result = dict(study=meta, observer=proof, raw=recognition(ledger, raw))
    if calibration_dir is not None:
        scores, receipt = calibration(calibration_dir, model, proof, rows)
        result.update(calibration_sha256=receipt, reliability=reliability(ledger, raw, {s["id"]: s for s in scores}))
        items = map(content.parse, content.read(inputs / "manifest.jsonl").splitlines())
        triples = {t[0]["id"]: t for t in zip(items, rows, scores, strict=True)}
        valid, checks, failures = [], defaultdict(Counter), defaultdict(Counter)
        for p, doc, lines in zip(ledger, docs, raw, strict=True):
            accepted, counts, reasons = validated(engine, p, doc, triples, lines)
            valid.append(accepted)
            checks[p["format"]].update(counts)
            failures[p["format"]].update(reasons)
        result["content"] = dict(recognition(ledger, valid), checks=checks, failures=failures)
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
    with pinned(args.reader) as engine:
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

