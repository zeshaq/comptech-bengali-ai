"""New study 83 development panel. Render locally, with no recognizer or earlier examples.

stage(lab, out, verify=False) creates a private tree or reproduces every
byte. load(root, pin) checks that tree against the external summary SHA
and returns {group: [(manifest_index, ref, blind_item), ...]} in CAPTURES
order. Only inputs/ is blind. Pair factors refer to the first amount.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import groupby, product
import json
import os
from pathlib import Path
from random import Random
import sys

import numpy as np
from PIL import Image, ImageChops, features

if __package__:
    from . import print_panel78 as panel
else:
    import print_panel78 as panel

check, key, ink, t = panel.check, panel.k.key, panel.ink, panel.t
cr = panel.old.previous.cr
VERSION = "amount-captures83.1"
PANEL = "24f9c73c60e0dfa7c62a1fe62e000f1828ac65195433eb45bed9801a283e324b"
GUARD = "acd06eb38075c7f467cce1baf9711ead7ce1021357b0c9384a608927d3e361e0"
PLAN = "e7f0717ef698ae730b8babd8d80cd480c3cb67cecd7b16ed5fbce09e58b7c4c2"
CAPTURES = ("original", "jpeg78", "jpeg48")
FACES, SIZES, CONTRASTS = t.cw.FACES, (17, 21, 27, 33), (104, 200)
SCRIPTS, FORMATS, LENGTHS = ("ascii", "bengali", "alternating"), ("bare", "grouped"), (7, 8, 9, 10)
DIMENSIONS = (512, 80)
FACTORS = ("face", "size", "contrast", "script", "format", "leading", "length", "first")
INVENTORY = (*panel.k.inventories(), "ink", "compact_ink")


def history(lab):
    """Read the 98 pinned lists and the nine lists authenticated by panel 78's summary."""
    pool, _, pins = panel.history(lab)
    root = lab/"panel78-dev"
    path = root/"summary.json"
    panel.private(root, True)
    panel.private(path)
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == PANEL, "Wrong historical receipt")
    files = json.loads(raw)["files"]
    for name in INVENTORY:
        path = root/(name+".sha256")
        panel.private(path)
        digest = pins["panel78-dev/"+path.name] = files[path.name]
        pool[name].update(t.sy.exclusions([path], digest)[0])
    check(len(pins) == 107 and key(t.render.encode(pins)) == GUARD, "Wrong historical guards")
    return pool, pins


def design():
    """Each single cell drops one (leading, mixed first) pair per length, all four once."""
    rows = []
    for f, s, c, script in product(range(4), range(4), range(2), SCRIPTS):
        base = dict(face=FACES[f], size=SIZES[s], contrast=CONTRASTS[c], script=script)

        def add(kind, form, n, leading, bn):
            first = ("bengali" if bn else "ascii") if script == "alternating" else script
            rows.append(dict(base, kind=kind, format=form, length=n, leading=bool(leading), first=first))

        for fmt, length in product(range(2), range(4)):
            omitted = ((f ^ s ^ c ^ fmt ^ length) & 1, ((f//2) ^ (s//2) ^ fmt ^ (length//2)) & 1)
            for bits in product(range(2), repeat=2):
                if bits != omitted:
                    add("single", FORMATS[fmt], LENGTHS[length], *bits)
        for j in range(2):
            add("pair", "bare", LENGTHS[(f+s+2*c+j) % 4], j ^ c, ((f//2) ^ s ^ j) & 1)
    rows.extend(dict(kind="blank", **dict.fromkeys(FACTORS)) for _ in range(64))
    Random(VERSION+"/shuffle").shuffle(rows)
    return [dict(row, group=key(f"{VERSION}/group/{j}")) for j, row in enumerate(rows)]


def specs(row):
    if row["kind"] != "blank":
        yield row["length"], row["leading"], row["first"]
    if row["kind"] == "pair":
        other = "bengali" if row["first"] == "ascii" else "ascii"
        yield 17-row["length"], not row["leading"], other if row["script"] == "alternating" else row["script"]


def amount(raw, form, first, alternating):
    """Digit positions ignore separators and the prefix. Keep zeroes during grouping."""
    check(raw.isascii() and raw.isdecimal() and len(raw) in LENGTHS and form in FORMATS
          and first in SCRIPTS[:2], "Invalid decimal plan")
    text = "".join(c.translate(t.cw.TO_BN) if ((first == "bengali") ^ (alternating and i % 2)) else c
                   for i, c in enumerate(raw))
    integer = text[:-2]
    if form == "grouped":
        prefix, tail = integer[:-3], integer[-3:]
        while prefix:
            prefix, tail = prefix[:-2], prefix[-2:]+","+tail
        integer = "৳"+tail
    return integer+"."+text[-2:]


def propose(row, rng):
    for length, leading, first in specs(row):
        n = length-int(leading)
        digits = str(rng.randrange(10**(n-1), 10**n)).zfill(length)
        yield amount(digits, row["format"], first, row["script"] == "alternating")


def reserve(words, pool, used):
    """Commit a whole fresh source, including both controls and their digit union, or nothing."""
    fresh = defaultdict(set)
    tokens = [*words, " ".join(words)] if len(words) > 1 else words
    for token in tokens:
        digits = "".join(c for c in token if c.isdecimal())
        if not panel.fields.admissible(digits, pool, "dev"):
            return False
        keys = panel.fields.keys(digits)
        if keys["values"] & used["values"] or keys["values"] & fresh["values"]:
            return False
        forms = {v for literal in (token, token.replace(" ", "")) for v in t.cw.variants(literal)}
        forms.update(v.translate(table) for v in tuple(forms) for table in (t.cw.TO_ASCII, t.cw.TO_BN))
        spellings = {key(v) for v in forms}
        if spellings & pool["words"] or spellings & pool["labels"]:
            return False
        for name in ("words", "families", "values", "aliases"):
            fresh[name].update(keys[name])
        fresh["words"].update(spellings)
    if words:
        fresh["labels"].add(key(" ".join(words)))
    for name, values in fresh.items():
        used[name].update(values)
    return True


def plan(pool):
    used = {k: set() for k in INVENTORY}
    sources = []
    for row in design():
        check(row["group"] not in pool["groups"], "Repeated source group")
        rng = Random(row["group"]+"/amount")
        for attempt in range(1, 100001):
            words = list(propose(row, rng))
            if reserve(words, pool, used):
                sources.append(dict(row, texts=words, attempts=attempt))
                break
        else:
            raise ValueError("Amount sampling exhausted")
    check(len({r["group"] for r in sources}) == 2560 and len(used["labels"]) == 2496
          and len(used["families"]) == 2880 and len(used["values"]) == 4320 and len(used["aliases"]) == 47328,
          "Duplicate or unbalanced amount inventory")
    return sources, used


def fonts():
    """Verify both scripts and the currency sign in all eight pinned faces."""
    check(features.check("raqm") and len(cr.FONTS) == 8
          and all(ink.digest(path) == pin for path, pin in cr.FONTS.values()), "Changed fonts or shaping")
    hb = panel.old.shaper(FACES[0]).hb
    for (lang, style), (path, _) in cr.FONTS.items():
        face = hb.face_create(hb.blob_create_from_file_or_fail(str(path)), 0)
        font = hb.font_create(face)
        hb.ot_font_set_funcs(font)
        alphabet = "০১২৩৪৫৬৭৮৯৳" if lang == "bn" else "0123456789.,"
        check(all(hb.font_get_nominal_glyph(font, ord(c))[1] for c in alphabet), "Missing required glyph")
        for size in SIZES:
            f = cr.font(lang, style, size)
            check(all(f.getmask(c, mode="L", language=lang).getbbox() for c in alphabet), "Missing glyph ink")
    return {p.name: pin for p, pin in cr.FONTS.values()}


def paper(group):
    """Small luminance variation independent of style, characters and capture."""
    rng = Random(group+"/paper")
    low = Image.frombytes("L", (12, 5), bytes(rng.randint(230, 247) for _ in range(60)))
    jitter = rng.randbytes(DIMENSIONS[0]*DIMENSIONS[1]).translate(bytes(126+i*5//256 for i in range(256)))
    noise = Image.frombytes("L", DIMENSIONS, jitter)
    return ImageChops.add(low.resize(DIMENSIONS, Image.Resampling.BILINEAR), noise, offset=-128)


def stamp(text, face, size, contrast):
    """Shape maximal font runs on one baseline. Round only when placing each run."""
    pieces, cursor = [], 0.
    for latin, chars in groupby(text, str.isascii):
        run, lang = "".join(chars), "en" if latin else "bn"
        f = cr.font(lang, face, size)
        data, (x, y) = f.getmask2(run, mode="L", anchor="ls", language=lang)
        mask = Image.frombytes("L", data.size, bytes(data))
        rect = mask.getbbox()
        check(rect is not None, "Invisible font run")
        pieces.append((mask.crop(rect), round(cursor)+x+rect[0], y+rect[1]))
        cursor += f.getlength(run, language=lang)
    left, top = min(x for _, x, _ in pieces), min(y for _, _, y in pieces)
    right, bottom = max(x+m.width for m, x, _ in pieces), max(y+m.height for m, _, y in pieces)
    mask = Image.new("L", (right-left, bottom-top))
    for piece, x, y in pieces:
        box = x-left, y-top, x-left+piece.width, y-top+piece.height
        mask.paste(ImageChops.lighter(mask.crop(box), piece), box)
    peak = mask.getextrema()[1]
    check(peak >= 128, "Missing source ink")
    scaled = mask.point([min(contrast, round(i*contrast/peak)) for i in range(256)])
    box = scaled.getbbox()
    return scaled.crop(box), top+box[1]


def render(row):
    """Measure literal half-open word ink boxes before any encoder sees the image."""
    bg = paper(row["group"])
    image, words = bg.copy(), []
    texts = row["texts"]
    if texts:
        check(all(text == t.vocab.nfc(text) and set(text) <= set(t.vocab.ALPHABET) for text in texts),
              "Unknown symbol or non-NFC source")
        pieces = [stamp(text, row["face"], row["size"], row["contrast"]) for text in texts]
        rng = Random(row["group"]+"/placement")
        gap = rng.randrange(26, 39)
        width = sum(m.width for m, _ in pieces)+gap*(len(pieces)-1)
        top, bottom = min(y for _, y in pieces), max(y+m.height for m, y in pieces)
        x = (image.width-width)//2+rng.randrange(-4, 4)
        baseline = (image.height-bottom+top)//2-top+rng.randrange(-4, 4)
        for text, (mask, dy) in zip(texts, pieces, strict=True):
            y = baseline+dy
            box = [x, y, x+mask.width, y+mask.height]
            check(min(x, y, image.width-box[2], image.height-box[3]) >= 10, "Clipped source")
            patch = bg.crop(box)
            value = ImageChops.subtract(patch, mask)
            check(mask.getextrema()[1] == row["contrast"]
                  and ImageChops.difference(value, patch).tobytes() == mask.tobytes(), "Clipped contrast")
            image.paste(value, box)
            words.append(dict(text=text, box=box))
            x = box[2]+gap
    t.boundary.verify(image, words, bg)
    return bg, image, words


def captures(original):
    """Both quality settings start from the exact same uncompressed L pixels."""
    yield CAPTURES[0], original, None
    for capture, quality in zip(CAPTURES[1:], (78, 48), strict=True):
        buf = BytesIO()
        original.save(buf, format="JPEG", quality=quality, optimize=False, progressive=False)
        raw = buf.getvalue()
        with Image.open(BytesIO(raw)) as image:
            check(image.format == "JPEG" and image.mode == "L" and image.size == original.size, "Changed geometry")
            yield capture, Image.frombytes("L", image.size, image.tobytes()), sha256(raw).hexdigest()


def remember(name, digest, pool, used):
    check(digest not in pool[name] and digest not in used[name], "Repeated raster or source ink")
    used[name].add(digest)


def draw(store, sources, pool, used):
    refs, evidence = [], []
    for row in sources:
        bg, original, words = render(row)
        fingerprints = panel.ink_keys(np.asarray(bg), np.asarray(original))
        check(bool(fingerprints) == bool(words), "Missing or spurious source ink")
        if fingerprints:
            for name, digest in zip(("ink", "compact_ink"), fingerprints, strict=True):
                remember(name, digest, pool, used)
        labels = {k: row[k] for k in ("kind", "group", *FACTORS)}
        records = {}
        for capture, image, jpeg in captures(original):
            info, raw = panel.old.previous.png(image)
            pixel = panel.digest_pixels(np.asarray(image))
            remember("images", info["id"], pool, used)
            remember("pixels", pixel, pool, used)
            check(store.save("inputs/"+info["img"], raw) == info["image_sha256"], "Changed PNG")
            refs.append(dict(info, **labels, words=words, capture=capture))
            records[capture] = dict(png=info["id"], pixels=pixel, jpeg=jpeg)
        evidence.append(dict(group=row["group"], captures=records, ink=fingerprints))
    refs.sort(key=lambda r: r["id"])
    return refs, evidence


def coverage(sources):
    """Verify the exposure grid, spelling, controls and leading/mixed balance."""
    cells, counts = Counter(), Counter()
    lengths, mixed, pairs = Counter(), Counter(), Counter()
    for row in sources:
        kind = row["kind"]
        counts[kind] += 1
        counts["proposals"] += row["attempts"]
        for text, (n, leading, first) in zip(row["texts"], specs(row), strict=True):
            raw = panel.k.digits(text)
            check(len(raw) == n and raw.startswith("0") == leading and raw[int(leading)] != "0"
                  and amount(raw, row["format"], first, row["script"] == "alternating") == text,
                  "Wrong spelling, length or script")
            counts["values"] += 1
        if kind == "single":
            cells[tuple(row[k] for k in FACTORS[:5])] += 1
            lengths[row["script"], row["length"], row["leading"]] += 1
            counts["leading"] += int(row["leading"])
        elif kind == "pair":
            pairs[row["script"], row["length"], row["leading"]] += 1
            check(row["format"] == "bare", "Unexpected pair format")
        else:
            check(kind == "blank" and all(row[k] is None for k in FACTORS), "Unexpected control")
        if row["script"] == "alternating":
            mixed[kind, row["length"], row["leading"], row["first"]] += 1
    for s, n, leading in product(SCRIPTS, LENGTHS, (True, False)):
        check(lengths[s, n, leading] == 96 and pairs[s, n, leading] == 8, "Unbalanced length or leading zero")
    for n, leading, first in product(LENGTHS, (True, False), SCRIPTS[:2]):
        check(mixed["single", n, leading, first] == 48 and mixed["pair", n, leading, first] == 4,
              "Unbalanced mixed script")
    check(cells == {k: 12 for k in product(FACES, SIZES, CONTRASTS, SCRIPTS, FORMATS)}
          and (counts["single"], counts["pair"], counts["blank"], counts["values"]) == (2304, 192, 64, 2688),
          "Missing exposure cells")
    return dict(counts, groups=len(sources), cells=len(cells), per_cell=12, captures=len(sources)*3)


def scripts():
    return {**panel.scripts(), Path(__file__).name: ink.digest(Path(__file__))}


def runtime():
    return dict(python=sys.version.split()[0], numpy=np.__version__, pillow=t.render.pillow_version,
                jpeg=features.version_codec("jpg"), turbo=features.version_feature("libjpeg_turbo"),
                zlib=features.version_codec("zlib"), raqm=features.version("raqm"),
                freetype=features.version("freetype2"), harfbuzz=panel.old.shaper(FACES[0]).hb.VERSION_STRING)


def check_tree(root, names):
    expected = {"inputs", "summary.json", *(n for n in names if "/" not in n)}
    check({p.name for p in root.iterdir()} == expected, "Unexpected artifact")


def stage(lab, out, verify=False):
    """Require a fresh private destination or compare against every existing byte."""
    lab, out = Path(lab), Path(out)
    font_pins = fonts()
    pool, pins = history(lab)
    sources, used = plan(pool)
    counts = coverage(sources)
    encoded = t.encoded(sources)
    check(sha256(encoded).hexdigest() == PLAN, "Changed source roster")
    store = panel.old.Storage(out, "inputs", verify)
    files = {"sources.jsonl": store.save("sources.jsonl", encoded)}
    refs, hashes = draw(store, sources, pool, used)
    check(len(used["images"]) == len(used["pixels"]) == len(refs) == 7680
          and len(used["ink"]) == len(used["compact_ink"]) == 2496
          and all(not values & pool[k] for k, values in used.items()), "Missing images or historical overlap")
    blind = [{k: r[k] for k in ink.KEYS} for r in refs]
    for name, data in (("manifest.jsonl", refs), ("hashes.jsonl", hashes), ("inputs/manifest.jsonl", blind)):
        files[name] = store.save(name, t.encoded(data))
    for name, values in used.items():
        file = name+".sha256"
        files[file] = store.save(file, "".join(v+"\n" for v in sorted(values)).encode())
    receipt = dict(version=VERSION, plan=PLAN, guard=GUARD, previous=PANEL, exclusions=pins,
                   files=files, fonts=font_pins, scripts=scripts(), runtime=runtime(),
                   inputs_sha256=files["inputs/manifest.jsonl"], manifest_sha256=files["manifest.jsonl"],
                   counts=counts, keys={name: len(values) for name, values in used.items()})
    pin = store.save("summary.json", t.encoded([receipt]))
    store.finish()
    check_tree(out, files)
    check(ink.manifest(out/"inputs", receipt["inputs_sha256"]) == blind, "Invalid blind inventory")
    return dict(summary_sha256=pin, inputs_sha256=receipt["inputs_sha256"],
                manifest_sha256=receipt["manifest_sha256"], counts=counts, keys=receipt["keys"])


def load(root, pin):
    """Verify the frozen receipt and all private files. Preserve the original blind indices."""
    root = Path(root)
    panel.private(root, True)
    panel.private(root/"inputs", True)
    panel.private(root/"summary.json")
    raw = (root/"summary.json").read_bytes()
    check(sha256(raw).hexdigest() == pin, "Wrong capture receipt")
    doc = json.loads(raw)
    files = doc["files"]
    names = {"sources.jsonl", "manifest.jsonl", "hashes.jsonl", "inputs/manifest.jsonl",
             *(k+".sha256" for k in INVENTORY)}
    check(doc["version"] == VERSION and doc["plan"] == PLAN == files["sources.jsonl"]
          and doc["previous"] == PANEL and doc["guard"] == GUARD == key(t.render.encode(doc["exclusions"]))
          and doc["scripts"] == scripts() and files.keys() == names
          and doc["inputs_sha256"] == files["inputs/manifest.jsonl"]
          and doc["manifest_sha256"] == files["manifest.jsonl"], "Changed capture protocol")
    check_tree(root, names)
    for name, digest in files.items():
        panel.private(root/name)
        check(ink.digest(root/name) == digest, "Changed private metadata")
    sources = list(map(json.loads, (root/"sources.jsonl").read_bytes().splitlines()))
    check(coverage(sources) == doc["counts"], "Wrong population")
    ledger = list(map(json.loads, (root/"hashes.jsonl").read_bytes().splitlines()))
    check([r["group"] for r in ledger] == [s["group"] for s in sources], "Changed source ledger")
    evidence = {r["group"]: r["captures"] for r in ledger}
    blind = ink.manifest(root/"inputs", doc["inputs_sha256"])
    keys = [r["id"] for r in blind]
    check(len(keys) == 7680 and keys == sorted(keys), "Changed digest order")
    rows = (root/"manifest.jsonl").read_bytes().splitlines()
    by_group = defaultdict(dict)
    for j, (item, raw) in enumerate(zip(blind, rows, strict=True)):
        panel.private(root/"inputs"/item["img"])
        array = ink.load_image(root/"inputs", item)
        ref = json.loads(raw)
        check({k: ref[k] for k in ink.KEYS} == item and array.shape[::-1] == DIMENSIONS
              and ref.keys() == {*ink.KEYS, *FACTORS, "kind", "capture", "group", "words"}, "Misaligned capture")
        proof = evidence[ref["group"]][ref["capture"]]
        check(proof["png"] == item["id"] and proof["pixels"] == panel.digest_pixels(array),
              "Changed capture bytes")
        slots = by_group[ref["group"]]
        check(ref["capture"] not in slots, "Duplicate capture")
        slots[ref["capture"]] = j, ref, item
        if ref["capture"] == CAPTURES[0]:
            t.boundary.verify(Image.fromarray(array), ref["words"], paper(ref["group"]))
    check(len(by_group) == 2560 and by_group.keys() == {s["group"] for s in sources}, "Missing source group")
    groups = {}
    for source in sorted(sources, key=lambda r: r["group"]):
        g = source["group"]
        check(by_group[g].keys() == set(CAPTURES), "Missing capture")
        group = groups[g] = [by_group[g][k] for k in CAPTURES]
        words = group[0][1]["words"]
        check(all(w.keys() == {"box", "text"} for w in words) and [w["text"] for w in words] == source["texts"]
              and all(ref["words"] == words and all(ref[k] == source[k] for k in ("kind", *FACTORS))
                      for _, ref, _ in group), "Changed source or coordinates")
    return groups


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify", action="store_true")
    print(t.render.encode(stage(**vars(cli.parse_args()))))
