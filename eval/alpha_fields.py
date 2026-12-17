"""Independent development-only printed fields and paired aggregate scoring. No inference."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import groupby, product
import json
import os
from pathlib import Path
from random import Random
from string import ascii_letters, ascii_lowercase, digits
import sys

import numpy as np
from PIL import Image, ImageChops, ImageFont, __version__ as pillow, features

if __package__:
    from . import print_tracking_keys as tracking
else:
    import print_tracking_keys as tracking
import ink
import vocabulary

VERSION = "alpha-fields-1"
CHECK = ink.require
VIEWS = {"code": ("number", "one", "two", "four"), "latin": ("a", "b")}
ROLES = ("start", "middle", "end")
SCRIPTS = ("ascii", "bengali", "alternating", "block")
STYLES = tuple(product((23, 39), (24, 120)))
FACES = tuple(f"{f}-{w}" for f, w in product(("NotoSans", "NotoSerif", "Lato", "LiberationSerif"),
                                           ("Regular", "Bold")))
ASCII = str.maketrans(vocabulary.BN_DIGITS, digits)
BENGALI = str.maketrans(digits, vocabulary.BN_DIGITS)
HISTORY = "f6dce511eb44b690318cd3f79e93593e9c66f0f82c0a2b5d1986976374724f19"
EXTRA = {
    "alpha54-train": {
        "values": "fae7a552dc13ce02da090080e89fa788bd1ea728258a837f56a05fc59c01c1c5",
        "labels": "fd314c9048bc30177a7263f0c5e4af4b89bb8b9d3e5f78287716ab8f2b0cf8bb",
        "families": "28a8f02dd8a8977891eb118128b26c5796553934e0ca602c1f5331c4ef5e82c1",
        "images": "db5d7d1cc3311bccf72d19fe756c3fcd4fc3762f9825894a94039b8f3874d782",
    },
    "track52-dev": {
        "values": "75565754ec7dd733e535124b873fa63e6ae8641a67023297518260d3061a441b",
        "labels": "753b5cb21ce9f07130a3a2f2adaf1863cfed66056e6468e7d3dc80b76b22a0ee",
        "families": "43a1f70b0aa348717f79e6043d3de234273a998a350d8abba74688eb25dd0680",
        "images": "0d1c3199e031558359c27b18602a89e5f1151c6406e5762a83a308b81acdedcc",
    },
}
FONTS = {
    "noto/NotoSans-Regular": "89c3c497f618fdaa0b2d1e98fef93582f28c71debd2c4a8cdf41f190ced2909d",
    "noto/NotoSans-Bold": "e83493c945848ecd4a9ad0f6d19164541a0d3e23a9c952304a00a46e00272ac5",
    "noto/NotoSerif-Regular": "9d7583b7dc9e812afd32a14280c5cac3160012efe50c8d08938f4fea266ff67f",
    "noto/NotoSerif-Bold": "0af0ff2be8f84910fb21ec5fe1b6b7395e3073250502a334baf6ca2f860c88fe",
    "noto/NotoSansBengali-Regular": "9bb35b3547829ecc42041b6017e87fd4c5f1da1edcd00f59171777050f346018",
    "noto/NotoSansBengali-Bold": "22c9ff99baca4d31c531ce450a1369beed889467e1ad964f4b8a6f810aa46955",
    "noto/NotoSerifBengali-Regular": "32b4aeb731e3819d7a31216c885208a96e402ceeebb30fc39723b99220708fef",
    "noto/NotoSerifBengali-Bold": "96cc17640329810e2ac1b53d61ec4f429ba9bf729d4f37623a296581d79a5133",
    "lato/Lato-Regular": "6f6940be0835c3ddec9199e5fc42be4cbc61ebcfd58c623fdf719366253f1780",
    "lato/Lato-Bold": "bf1b8130069b44b9148eeece35e5423bedac49777ba746615b826b8276574a7b",
    "liberation/LiberationSerif-Regular": "705903ae1382f0150f115d6f10a30f5b2f3d6ade649c474afe6366c39174fb65",
    "liberation/LiberationSerif-Bold": "9e66c25e20868756bf12eb24a520a4552727c9cd108f577f7ae33e3c0110e39c",
}
NOTICES = {"noto-core": "075f91382875da1c4b491f1facf2586f55448705133264d98ce15cab6211b125",
           "lato": "1e6ccc54aa0b0aa4188cda121174f17cf1c28bac9734749bbe1128bb6dd89a97",
           "liberation": "f32df582a2aab128c07b2f7e36e7b928dc5f6bd82657b905c04f91459f9e5cf9"}


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def key(s):
    return sha256(s.encode()).hexdigest()


def guards(lab):
    CHECK(key(encode(tracking.PINS)) == HISTORY, "Changed historical pin set")
    pool = tracking.guards(lab)
    for source, group in EXTRA.items():
        for k, h in group.items():
            pool[k].update(tracking.sy.exclusions([lab/source/(k+".sha256")], h)[0])
    return pool


def numeric(s):
    return "".join(c for c in s.translate(ASCII) if c in digits)


def values(text):
    raw = numeric(text)
    return {key(raw), key(raw.lstrip("0") or "0")} if raw else set()


def family(text):
    raw = numeric(text)
    return key("#"+(raw.lstrip("0") or "0") if raw else text.casefold())


def in_band(h):
    return 128 <= int(h[:2], 16) <= 159


def allowed(label, used):
    raw = "".join(c for c in label if c.isdecimal())
    forms = {s for x in (label, raw) if x for s in (x, x.upper(), x.lower(), x.title(),
                                                     x.translate(ASCII), x.translate(BENGALI))}
    return (family(label) not in used["families"] and not (values(label) & used["values"])
            and all(key(v) not in used["labels"] and key(v) not in used["words"] for v in forms))


def accept(labels, used):
    """Exclude every family, spelling and numeric key without exposing any old content."""
    vs = [values(s) for s in labels]
    if (len({family(s) for s in labels}) != len(labels) or not all(allowed(s, used) for s in labels)
            or not all(in_band(h) for keys in vs for h in keys)
            or len(set.union(*vs)) != sum(map(len, vs))):
        return False
    used["labels"].update(map(key, labels))
    used["families"].update(map(family, labels))
    used["values"].update(*vs)
    return True


def scripts(pattern, n, reverse):
    def bn(i):
        if pattern in SCRIPTS[:2]:
            return pattern == "bengali"
        changed = i % 2 == 1 if pattern == "alternating" else i >= n//2
        return reverse != changed
    return [bn(i) for i in range(n)]


def slots_for(rng, n, role, script, leading):
    first = {"start": 0, "middle": n//2, "end": n-1}[role]
    choices = [j for j in range(int(leading), n) if j != first]
    for _ in range(200):
        slots = (first, *rng.sample(choices, 3))
        rest = [i for i in range(n) if i not in slots]
        adjacent = [i for i in rest if i > 0 and i+1 in rest]
        if (abs(slots[1]-first) >= 2 and adjacent
                and len({script[i] for i in rest}) == len(set(script))):
            return slots, rng.choice(adjacent)
    raise ValueError("Infeasible edit design")


def codes(rng, used, script, slots, letters, leading, repeat):
    """Sample the shortest numeric subsequence, then restore omitted digits in reverse edit order."""
    n = len(script)
    def eligible(s):
        return (s.startswith("0") == leading and s[int(leading)] != "0"
                and in_band(key(s)) and (not leading or in_band(key(s[1:]))))

    def restore(chars, levels):
        if not levels:
            number = "".join(c.translate(BENGALI) if bn else c for c, bn in zip(chars, script, strict=True))
            other = list(number)
            labels = [number]
            for i, (j, letter) in enumerate(zip(slots, letters, strict=True)):
                other[j] = letter
                if i in (0, 1, 3):
                    labels.append("".join(other))
            return labels if accept(labels, used) else None
        group = levels[0]
        for digits_to_insert in rng.sample(list(product(digits, repeat=len(group))), 10**len(group)):
            trial = chars.copy()
            for j, c in zip(group, digits_to_insert, strict=True):
                trial[j] = c
            if eligible("".join(trial)):
                result = restore(trial, levels[1:])
                if result:
                    return result
        return None

    for _ in range(100000):
        raw = list(str(rng.randrange(10**(n-1), 10**n)))
        if leading:
            raw[0] = "0"
        if repeat is not None:
            raw[repeat+1] = raw[repeat]
        for j in slots:
            raw[j] = ""
        if eligible("".join(raw)):
            labels = restore(raw, (slots[2:], slots[1:2], slots[:1]))
            if labels:
                return labels
    raise ValueError("No eligible development group")


def letter_grid(rng, repeat):
    """Each slot has one complete shuffled alphabet per cycle."""
    chars = rng.sample(ascii_letters, 52)
    offsets = rng.sample(range(1, 52), 3)
    if repeat:
        offsets[2] = 0
    return [tuple(chars[(i+j) % 52] for j in (0, *offsets)) for i in range(52)]


def code_groups(rng, used):
    for script, role in product(SCRIPTS, ROLES):
        deck = letter_grid(rng, True) + letter_grid(rng, False)
        rng.shuffle(deck)
        for f, face in enumerate(FACES):
            lengths = [9, 10, 11, 12, 13]*2 + [11, 12, 13]
            rng.shuffle(lengths)
            lead = rng.sample([i for i, n in enumerate(lengths) if n >= 12], 0 if role == "start" else 3)
            repeat = rng.sample([i for i in range(13) if i not in lead], 3)
            for i, n in enumerate(lengths):
                size, tone = STYLES[(f+i) % 4]
                choices = scripts(script, n, bool((i+f//2) % 2))
                slots, adjacent = slots_for(rng, n, role, choices, i in lead)
                labels = codes(rng, used, choices, slots, deck.pop(), i in lead, adjacent if i in repeat else None)
                yield dict(kind="code", role=role, script=script, face=face, size=size, ink=tone), labels, slots


def latin_groups(rng, used):
    vowels = "aeiou"
    consonants = "".join(c for c in ascii_lowercase if c not in vowels)
    styles = [(f, *STYLES[(i+j) % 4]) for j, f in enumerate(FACES) for i in range(39)]
    rng.shuffle(styles)
    for role in ROLES:
        for _ in range(2):
            offset = rng.choice([i for i in range(1, 52) if i != 26])
            for i in rng.sample(range(52), 52):
                first, second = ascii_letters[i], ascii_letters[(i+offset) % 52]
                face, size, tone = styles.pop()
                n = rng.randrange(6, 11)
                j = {"start": 0, "middle": n//2, "end": n-1}[role]
                for _ in range(128):
                    text = "".join(rng.choice((consonants, vowels)[i % 2]) for i in range(n))
                    if rng.randrange(2):
                        text = text.upper()
                    labels = [text[:j]+c+text[j+1:] for c in (first, second)]
                    if accept(labels, used):
                        yield dict(kind="latin", role=role, script="letters", face=face, size=size, ink=tone), labels, (j,)
                        break
                else:
                    raise ValueError("No eligible letter pair")


def plan(pool):
    used = {k: set(v) for k, v in pool.items()}
    groups = [*code_groups(Random(VERSION + "/codes"), used),
              *latin_groups(Random(VERSION + "/latin"), used)]
    Random(VERSION + "/shuffle").shuffle(groups)
    for i, (meta, labels, slots) in enumerate(groups):
        meta["group"] = key(f"{VERSION}/{i}")
    return groups


def font_path(name):
    return Path("/usr/share/fonts/truetype") / (name+".ttf")


def preflight():
    import gi
    gi.require_version("HarfBuzz", "0.0")
    from gi.repository import HarfBuzz as hb
    CHECK(features.check("raqm"), "Missing RAQM")
    for package, h in NOTICES.items():
        CHECK(ink.digest(Path(f"/usr/share/doc/fonts-{package}/copyright")) == h, "Changed notice")
    for name, h in FONTS.items():
        path = font_path(name)
        CHECK(ink.digest(path) == h, "Changed typeface")
        font = hb.font_create(hb.face_create(hb.blob_create_from_file_or_fail(str(path)), 0))
        hb.ot_font_set_funcs(font)
        symbols = vocabulary.BN_DIGITS if "Bengali" in name else ascii_letters+digits
        ids = {hb.font_get_nominal_glyph(font, ord(c))[1] for c in symbols}
        CHECK(0 not in ids and len(ids) == len(symbols), "Absent or indistinct glyph")
    return hb.VERSION_STRING


@lru_cache(maxsize=32)
def font(face, size, bengali):
    family, weight = face.split("-")
    if bengali:
        family = "NotoSerifBengali" if "Serif" in family else "NotoSansBengali"
    folder = "noto" if family.startswith("Noto") else "liberation" if "Serif" in family else "lato"
    path = font_path(f"{folder}/{family}-{weight}")
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM)


def shaped(label, face, size):
    """Preserve native spacing and kerning inside each maximal same-font run."""
    cursor = 0.
    for bengali, chars in groupby(label, lambda c: c in vocabulary.BN_DIGITS):
        run = "".join(chars)
        f = font(face, size, bengali)
        language = "bn" if bengali else "en"
        data, (x, y) = f.getmask2(run, mode="L", anchor="ls", language=language)
        mask = Image.frombytes("L", data.size, bytes(data))
        box = mask.getbbox()
        CHECK(box and mask.getextrema()[1] >= 128, "Invisible run")
        yield mask.crop(box), round(cursor)+x+box[0], y+box[1]
        cursor += f.getlength(run, language=language)


def render_group(meta, labels, slots):
    rng = Random(meta["group"])
    runs = [list(shaped(s, meta["face"], meta["size"])) for s in labels]
    pieces = [r for row in runs for r in row]
    x0 = rng.randint(8, 17) - min(x for _, x, _ in pieces)
    y0 = rng.randint(8, 17) - min(y for _, _, y in pieces)
    w = x0 + max(x+m.width for m, x, _ in pieces) + rng.randint(8, 17)
    h = y0 + max(y+m.height for m, _, y in pieces) + rng.randint(8, 17)
    bg = Image.new("L", (w, h), rng.randint(231, 253))
    counts = (0, 1, 2, 4) if meta["kind"] == "code" else (1, 1)
    for label, view, shapes, count in zip(labels, VIEWS[meta["kind"]], runs, counts, strict=True):
        image = bg.copy()
        for mask, x, y in shapes:
            image.paste(meta["ink"], (x0+x, y0+y, x0+x+mask.width, y0+y+mask.height), mask)
        delta = ImageChops.difference(image, bg)
        box = delta.getbbox()
        CHECK(box and min(box[:2]) >= 8 and w-box[2] >= 8 and h-box[3] >= 8
              and delta.getextrema()[1] >= 90, "Faint or clipped field")
        word = dict(text=label, box=list(box))
        line = ink.Line.observe(np.asarray(image))
        CHECK(line.extent and not any(line.targets([word])), "Missing field ink")
        binary = BytesIO()
        image.save(binary, format="PNG")
        raw = binary.getvalue()
        pin = sha256(raw).hexdigest()
        blind = dict(id=pin, img=pin+".png", image_sha256=pin, width=w, height=h)
        row = dict(**blind, **meta, view=view, slots=list(slots[:count]), label=label, blank=False, words=[word])
        yield row, blind, raw


def records(pool):
    """Fixed, independently shuffled target order. Names and blind rows are content addressed."""
    result = [p for group in plan(pool) for p in render_group(*group)]
    Random(VERSION+"/rows").shuffle(result)
    return result


def groups(refs, kind):
    CHECK(kind in VIEWS, "Unexpected group kind")
    return sorted({r["group"] for r in refs if r["kind"] == kind})


def ledger(refs, pool):
    """Reconstruct edits, balance and numeric eligibility from the finished ledger."""
    inventories = {k: set() for k in ("values", "labels", "images", "families")}
    grouped = defaultdict(dict)
    CHECK(len(refs) == 5616, "Unexpected development count")
    for r in refs:
        label, kind, view = r["label"], r["kind"], r["view"]
        CHECK(kind in VIEWS and view in VIEWS[kind] and view not in grouped[r["group"]]
              and r["blank"] is False and r["words"][0]["text"] == label and len(r["words"]) == 1
              and r["role"] in ROLES and r["face"] in FACES and (r["size"], r["ink"]) in STYLES
              and set(label) <= set(ascii_letters + digits + vocabulary.BN_DIGITS)
              and allowed(label, pool), "Invalid or excluded record")
        grouped[r["group"]][view] = r
        hashes = dict(values=values(label), labels={key(label)}, images={r["image_sha256"]},
                      families={family(label)})
        CHECK(all(in_band(h) for h in hashes["values"]), "Wrong development band")
        for k, entries in hashes.items():
            CHECK(entries.isdisjoint(inventories[k]) and entries.isdisjoint(pool[k]), "Inventory overlap")
            inventories[k].update(entries)
    cells = Counter()
    letters = defaultdict(Counter)
    counts = Counter()
    for rows in grouped.values():
        first = next(iter(rows.values()))
        kind, role, script = first["kind"], first["role"], first["script"]
        CHECK(rows.keys() == set(VIEWS[kind]) and all(
            all(r[k] == first[k] for k in ("kind", "role", "script", "face", "size", "ink", "width", "height"))
            for r in rows.values()), "Incomplete or mismatched group")
        n = len(first["label"])
        j = {"start": 0, "middle": n//2, "end": n-1}[role]
        counts[kind] += 1
        if kind == "latin":
            left, right = (rows[v]["label"] for v in VIEWS[kind])
            CHECK(6 <= len(left) == len(right) <= 10 and set(left+right) <= set(ascii_letters)
                  and script == "letters" and left[j].lower() != right[j].lower()
                  and [i for i in range(n) if left[i] != right[i]] == [j], "Changed Latin pair")
            for view, r in rows.items():
                CHECK(r["slots"] == [j], "Wrong letter slot")
                letters[view][r["label"][j]] += 1
            continue
        base, final = rows["number"]["label"], rows["four"]["label"]
        order = rows["four"]["slots"]
        CHECK(len(base) == len(final) == n and 9 <= n <= 13 and base.isdecimal()
              and len(set(order)) == len(order) == 4 and order[0] == j
              and all(type(i) is int and 0 <= i < n for i in order)
              and abs(order[0]-order[1]) >= 2, "Wrong code edits")
        flags = [c in vocabulary.BN_DIGITS for c in base]
        transitions = [i for i in range(1, n) if flags[i] != flags[i-1]]
        CHECK((script == "ascii" and not any(flags)) or (script == "bengali" and all(flags))
              or (script == "alternating" and len(transitions) == n-1)
              or (script == "block" and transitions == [n//2]), "Wrong digit script")
        cells[script, role, first["face"]] += 1
        edited = [final[i] for i in order]
        CHECK(set(edited) <= set(ascii_letters) and len(set(edited[:3])) == 3
              and edited[3] not in edited[1:3], "Unexpected letter assignment")
        counts.update(repeated_letter=edited[0] == edited[3], leading=numeric(base).startswith("0"))
        for k, c in enumerate(edited):
            letters[k][c] += 1
        for v, k in zip(VIEWS[kind], (0, 1, 2, 4), strict=True):
            label = rows[v]["label"]
            CHECK(rows[v]["slots"] == order[:k] and len(label) == n
                  and label == "".join(final[i] if i in order[:k] else base[i] for i in range(n))
                  and len({c.isascii() for c in label if c.isdecimal()}) == len(set(flags))
                  and numeric(label).startswith("0") == numeric(base).startswith("0"), "Changed nested edit")
    CHECK(len(cells) == 96 and set(cells.values()) == {13}
          and counts == dict(code=1248, latin=312, repeated_letter=624, leading=192)
          and len(letters) == 6 and all(len(c) == 52 and set(c.values()) == ({6} if k in ("a", "b") else {24})
                                        for k, c in letters.items()), "Changed development balance")
    return dict(counts), inventories


def write(path, raw):
    tracking.sy.write(path, raw)
    return sha256(raw).hexdigest()


def lines(items):
    return "".join(s+"\n" for s in items).encode()


def private(root):
    CHECK(root.is_dir() and not root.is_symlink() and root.stat().st_uid == os.getuid()
          and not (root.stat().st_mode & 0o077)
          and not any((p/".git").exists() for p in (root.resolve(), *root.resolve().parents)),
          "Use owner-only directories outside Git")


def prepare(root, lab):
    private(root.parent)
    CHECK(not root.exists() and not root.is_symlink(), "Expected a new stage")
    hb = preflight()
    pool = guards(lab)
    items = records(pool)
    counts, lists = ledger([r for r, _, _ in items], pool)
    root.mkdir(mode=0o700)
    inputs = root/"inputs"
    inputs.mkdir(mode=0o700)
    for _, item, data in items:
        write(inputs/item["img"], data)
    sources = [Path(__file__), Path(ink.__file__), Path(vocabulary.__file__), Path(tracking.__file__)]
    result = dict(version=VERSION, count=len(items), groups=counts, fonts=FONTS, notices=NOTICES,
                  python=sys.version.split()[0], pillow=pillow, numpy=np.__version__, harfbuzz=hb,
                  raqm=features.version("raqm"), freetype=features.version("freetype2"),
                  scripts={p.name: ink.digest(p) for p in sources}, guards=HISTORY, extra=EXTRA,
                  manifest_sha256=write(root/"manifest.jsonl", lines(encode(r) for r, _, _ in items)),
                  inputs_sha256=write(inputs/"manifest.jsonl", lines(encode(i) for _, i, _ in items)),
                  lists={k: write(root/(k+".sha256"), lines(sorted(v))) for k, v in lists.items()})
    return write(root/"summary.json", lines([encode(result)]))


def read(path):
    CHECK(path.is_file() and not path.is_symlink(), "Expected a regular file")
    return path.read_bytes()


def parse(raw):
    def unique(pairs):
        data = dict(pairs)
        CHECK(len(data) == len(pairs), "Repeated JSON key")
        return data
    def invalid(_):
        raise ValueError("Nonfinite JSON number")
    return json.loads(raw, object_pairs_hook=unique, parse_float=Decimal, parse_constant=invalid)


def verify(root, pin, lab):
    """Recompute inventories, ink rectangles and normalized crop identity from private files."""
    private(root)
    private(root/"inputs")
    for p in (root/"summary.json", root/"manifest.jsonl", root/"inputs/manifest.jsonl"):
        CHECK(not p.is_symlink(), "Linked manifest")
    cfg = parse(read(root/"summary.json"))
    CHECK(ink.digest(root/"summary.json") == pin and cfg["version"] == VERSION and cfg["count"] == 5616
          and cfg["guards"] == HISTORY and cfg["extra"] == EXTRA and cfg["fonts"] == FONTS
          and cfg["notices"] == NOTICES, "Wrong stage")
    allowed_files = {"summary.json", "manifest.jsonl", "inputs", "families.sha256", "images.sha256",
                     "labels.sha256", "values.sha256"}
    CHECK({p.name for p in root.iterdir()} == allowed_files and
          ink.digest(root/"manifest.jsonl") == cfg["manifest_sha256"], "Changed local stage")
    refs = list(map(parse, read(root/"manifest.jsonl").splitlines()))
    counts, inventories = ledger(refs, guards(lab))
    CHECK(counts == cfg["groups"], "Wrong group counts")
    for k, entries in inventories.items():
        given = read(root/(k+".sha256"))
        CHECK(given == lines(sorted(entries)) and sha256(given).hexdigest() == cfg["lists"][k],
              "Changed inventory")
    rasters, crops = set(), set()
    items = ink.manifest(root/"inputs", cfg["inputs_sha256"])
    for r, item in zip(refs, items, strict=True):
        CHECK({k: r[k] for k in ink.KEYS} == item, "Changed blind order")
        pixels = ink.load_image(root/"inputs", item)
        yy, xx = np.where(pixels < pixels.max())
        CHECK(len(xx) and [xx.min(), yy.min(), xx.max()+1, yy.max()+1] == r["words"][0]["box"]
              and pixels.min() == r["ink"] and 231 <= pixels.max() <= 253, "Bad measured ink")
        line = ink.Line.observe(pixels)
        box, = line.regions(line.targets(r["words"]))
        crop, _ = line.word(box)
        rasters.add(sha256(pixels.tobytes()).digest())
        crops.add(sha256(crop.tobytes()).digest())
    CHECK(len(rasters) == len(crops) == len(items), "Repeated raster or normalized crop")
    return refs


def located(first, second):
    a, b, c, d = first
    p, q, u, v = second
    common = max(0, min(c, u)-max(a, p)) * max(0, min(d, v)-max(b, q))
    return 3*common >= (c-a)*(d-b) + (u-p)*(v-q)


def events(ref, words):
    CHECK(type(words) is list and len(words) <= 1, "Expected an unsplit field")
    hit, actual = False, ""
    if words:
        word = words[0]
        CHECK(type(word) is dict and word.keys() == {"text", "box", "score"}, "Invalid word")
        actual, box, score = word["text"], word["box"], word["score"]
        CHECK(type(actual) is str and len(actual) <= 256 and set(actual) <= set(vocabulary.ALPHABET)-{" "}
              and type(score) in (int, Decimal) and 0 <= score <= 1, "Invalid reading or CTC score")
        CHECK(type(box) is list and len(box) == 4 and all(type(v) is int for v in box)
              and 0 <= box[0] < box[2] <= ref["width"] and 0 <= box[1] < box[3] <= ref["height"],
              "Invalid region")
        hit = located(ref["words"][0]["box"], box)
    want = ref["label"]
    text = actual if hit else ""
    aligned = len(want) == len(text)
    value = text.translate(ASCII) == want.translate(ASCII)
    return dict(exact=text == want, value=value, script_only=value and text != want,
                located=hit, no_box=not words, misplaced=bool(words) and not hit,
                empty=bool(words) and not actual, missing=not text, wrong_length=not aligned,
                position=aligned and all(text[i] == want[i] for i in ref["slots"]),
                letter_to_digit=aligned and any(a.isalpha() and b.isdecimal() for a, b in zip(want, text)),
                digit_to_letter=aligned and any(a.isdecimal() and b.isalpha() for a, b in zip(want, text)),
                digit_intrusion=ref["kind"] == "latin" and any(c.isdecimal() for c in actual),
                all_numeric=text.isdecimal())


def observations(refs, predictions_path):
    data, signatures = defaultdict(dict), defaultdict(dict)
    for ref, raw in zip(refs, read(Path(predictions_path)).splitlines(), strict=True):
        row = parse(raw)
        CHECK(type(row) is dict and row.keys() == ink.KEYS | {"words"}
              and all(type(row[k]) is type(ref[k]) and row[k] == ref[k] for k in ink.KEYS),
              "Changed identity or order")
        view, group = ref["view"], ref["group"]
        CHECK(group not in data[view], "Repeated view")
        data[view][group] = events(ref, row["words"])
        signatures[view][group] = tuple((tuple(w["box"]), w["text"]) for w in row["words"])
    result = {}
    for kind, views in VIEWS.items():
        ids = groups(refs, kind)
        if not ids:
            continue
        for view in views:
            CHECK(data[view].keys() == set(ids), "Missing view")
            result[view] = {k: np.array([data[view][i][k] for i in ids], dtype=bool)
                            for k in data[view][ids[0]] if k != "position" or view != "number"}
        for scope, selected in ((kind, views), ("multi", ("two", "four"))):
            if scope == "multi" and kind != "code":
                continue
            result[scope] = {k: np.logical_and.reduce([result[v][k] for v in selected])
                             for k in ("exact", "value", "located")}
    return result, signatures


def vectors(refs, predictions_path):
    """Boolean arrays in sorted group order. Combined scopes require every contributing view."""
    return observations(refs, predictions_path)[0]


def differences(new, old):
    results, signatures = new
    before, prior = old
    out = {}
    for scope, flags in results.items():
        views = ("two", "four") if scope == "multi" else VIEWS.get(scope, (scope,))
        ids = sorted(signatures[views[0]])
        changed = np.array([any(signatures[v][i] != prior[v][i] for v in views) for i in ids])
        diffs = {k: x.astype(np.int8)-before[scope][k].astype(np.int8) for k, x in flags.items()}
        out[scope] = dict(**diffs, changed=changed, changed_wrong=changed & ~flags["exact"] & ~before[scope]["exact"])
    return out


def paired_vectors(refs, predictions_path, baseline_path):
    """Signed per-group changes plus changed/changed_wrong flags. Positive on errors means worse."""
    return differences(observations(refs, predictions_path), observations(refs, baseline_path))


def score(refs, predictions_path, *, baseline=None):
    observed = observations(refs, predictions_path)
    result = dict(counts={scope: dict(n=len(items["exact"]), **{k: int(x.sum()) for k, x in items.items()})
                          for scope, items in observed[0].items()})
    if baseline is not None:
        paired = differences(observed, observations(refs, baseline))
        result["paired"] = {scope: {k: dict(added=int((x > 0).sum()), lost=int((x < 0).sum()),
                                             mean_pp=float(100*x.mean()))
                                    for k, x in items.items() if x.dtype == np.int8}
                            for scope, items in paired.items()}
        result["changes"] = {scope: {k: int(x.sum()) for k, x in items.items() if x.dtype == bool}
                             for scope, items in paired.items()}
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--lab", type=Path, required=True)
    p.add_argument("--verify")
    p.add_argument("--predictions", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    if args.baseline and not args.predictions or args.predictions and not args.verify:
        p.error("Predictions require --verify and a baseline requires predictions")
    if args.verify:
        checked = verify(args.root, args.verify, args.lab)
        print(encode(score(checked, args.predictions, baseline=args.baseline) if args.predictions
                     else dict(verified=args.verify, n=len(checked))))
    else:
        print(prepare(args.root, args.lab))
