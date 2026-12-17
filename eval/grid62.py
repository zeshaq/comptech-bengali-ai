"""Generate and verify a development-only paired geometry panel without running OCR."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import groupby, product
import math
import os
from pathlib import Path
from random import Random
import sys

from PIL import Image, ImageChops, ImageDraw

if __package__:
    from . import alpha2_guards as guards
else:
    import alpha2_guards as guards

f = guards.fields
require, key = guards.check, guards.key
VERSION = "grid62-v1"
VIEWS = ("grid", "tilt", "surround", "both", "control", "control_tilt")
SHAPES = ((2, 3), (3, 3), (3, 4), (4, 3))
CONTROLS = ("ruled", "columns", "detached", "blank")
HISTORY = "940d4c69f84ce997c4fb22a1636edc09bb18ccbc1268204124fdac5a5551798e"
EXTRA = {
    "alpha54b-train": {
        "values": "451aed8a43d9f538931d502365b71861eaaf226f0ea23af8779a29c6c8f63b7a",
        "families": "4bfb8ff7690e12e511d3a5348a1e5673bbd762d25d4e260db50665185bdba684",
        "images": "c039f8d94aa833a06d5479fad6cd17d9430cde351a937360091b0ee241c91949",
        "labels": "7440defd03f32bdbe302e4629d2bafcb611da35744a4e33f7702ba6038fbbb5b"},
    "alpha54b-dev": {
        "values": "8fa4f84c80b9da7378ae1f58c436a1f37c1a4beea37dbf872de2a71ec3284961",
        "families": "7c5401a1ee73a5df0501c87fed1a002954183ccd69e13ec92cd6c63adab56d1a",
        "images": "6cc09af3c1fb8e42a317b4e6740f5308bf92c970af52ae55a1399e3529fff65a",
        "labels": "e4716e7739b7ec7f1f323c92ce158bfaa7b3f5ed85907f748ccbc566e2c26861"},
}

# Invented compound map labels. No source words come from earlier manifests.
PARTS = {
    "bn": (
        """শাপলা তেঁতুল কদম বকুল পলাশ শিমুল হিজল জারুল মেঘ বক ধান শ্যামল আকাশ নীল
        পদ্ম কাশ বালু শঙ্খ শিরীষ ছায়া কুসুম পারুল ময়ূর তাল আম বেল কাঁঠাল ফলসা চাঁদ
        দোয়েল ফড়িং বাঁশ জুঁই শাল রোদ শিউলি শিশির সাগর নিঝুম দীপ সরসী কাঞ্চন শীতল
        সোনাঝুরি লতা কলমি কেতকী মুকুল ভোর ফাগুন জবা টগর গোধূলি কুয়াশা জাম কপোত
        রূপা তুলসী নিশি তারা খেজুর বসন্ত বনানী মধু আঁখি ঝিলিক তামা সবুজ রাখাল সজল
        চন্দ্র কেয়া নদী আয়না হাসি তিতাস ঝাউ পাখি কুঁড়ি কোকিল নলখাগড়া বাদল""",
        """তলা পাড়া মোড় বাগ বাঁধ চর বিল বাটি ডাঙা পুকুর নগর গড় ঘাট পুর দিঘি মাঠ
        হাট বন কুঞ্জ সাঁকো ঘর দীপ দ্বীপ বন্দর বাজার কানন তীর দালান ঢাল পথ সরণি আবাস
        বীথি পল্লি বনানী টিলা বিলাস বাগান সেতু বালু নীড় পাড়া ঘের বাড়ি ধারা চত্বর
        লেক খাল ছড়া চূড়া কূল নদী শিখর গলি পার্ক চাতাল তট পাটন খোলা চরা নালা"""),
    "en": (
        """Alder Thorn Gull Ash Rose Hazel Brook Lime Fox Kite Moss Gem Pine Bay Ashen Tan
        Amber Ivy Mint Blue Snow Laurel Finch Bell Wind Glen Reed Hill Bluebell Teak Otter
        Swan Flame Grey Gold Slate Juniper Pearl Flax Lake Birch Fir Fog Cloud Quill Row Oak
        Sand Dove Sage Silver Wild Apple Mint Dusk Flame Flint Glow Haze Robin Cinder Mist
        Crest Stone Fern Leaf Wren Heather Star Maple Beam Crane Bloom Clear River Red Willow
        Almond Dove Dawn Raven Plum White Maris King Clover North Isle Rush Silk Bright Elm""",
        """mere shore wick vale bury arch ness dale field loft vista gate hill mill end way
        ridge quay walk ley view ham ford glen row wood hall lot lea glade head bend hollow
        bank side yard rock run key fen heath pass port well burn point pool ward bay haven
        bridge peak den watch lane ton court creek moor park lake down pond grove bayou"""),
}


def encoded(x):
    return (f.encode(x) + "\n").encode()


def exclusions(lab):
    """Only sorted lists of opaque hashes. No lookup through prior summaries or ledgers."""
    require(guards.GUARDS == HISTORY and len(guards.PINS) == 46, "Unexpected historical inventory")
    pool = guards.guard(lab)
    for directory, pins in EXTRA.items():
        for name, pin in pins.items():
            hashes, _ = f.tracking.sy.exclusions([lab/directory/(name+".sha256")], pin)
            pool[name].update(hashes)
    return pool


def design(i):
    # Distinct nonzero binary contrasts keep the primary factors pairwise balanced.
    def index(*masks):
        return sum(((i & m).bit_count() % 2) << k for k, m in enumerate(masks))
    return dict(group=key(f"{VERSION}/{i}"), shape=list(SHAPES[index(8, 16)]),
                tilt=(-4., -1.5, 1.5, 4.)[index(22, 13)], control=CONTROLS[index(19, 29)],
                face=f.FACES[index(10, 21)], size=(25, 30)[index(7)], rule_width=(2, 3)[index(9)],
                shade=(60, 137)[index(11)], leading=bool(index(30)), head_en=bool(index(18)), ruled=bool(index(12)),
                span=([1, 2] if index(25) else [2, 1]) if index(4) else [1, 1],
                hole=bool(index(2)), wrap=bool(index(1)))


def owners(meta):
    rows, cols = meta["shape"]
    used = set()
    for r, c in product(range(rows), range(cols)):
        if (r, c) in used:
            continue
        h, w = meta["span"] if (r, c) == (0, 0) else (1, 1)
        used.update(product(range(r, r+h), range(c, c+w)))
        count = 0 if meta["hole"] and (r, c) == (1, 1) else 1+int(meta["wrap"] and (r, c) == (0, 2))
        yield [r, c], [h, w], count


def names(pool):
    decks = {}
    for lang, (prefix, suffix) in PARTS.items():
        deck = {f.vocabulary.nfc(a+b) for a, b in product(prefix.split(), suffix.split())}
        deck = sorted(w for w in deck if f.in_band(f.family(w)) and guards.admissible(w, pool))
        Random(VERSION+"/"+lang).shuffle(deck)
        decks[lang] = deck
    return decks


def number(rng, script, leading, pool, used):
    for _ in range(20000):
        s = "0"+str(rng.randint(10000, 99999)) if leading else str(rng.randint(100000, 999999))
        variants = f.values(s)
        if not all(map(f.in_band, variants)) or variants & used:
            continue
        text = f.tracking.spell(s, script)
        if guards.admissible(text, pool):
            used.update(variants)
            return text
    raise ValueError("Unable to draw an unused code")


@lru_cache(maxsize=4)
def shaper(face):
    return f.tracking.sy.Shaper(face.removeprefix("Noto").removesuffix("-Regular"))


@lru_cache(maxsize=2048)
def mask(word, face, size):
    """Shape complete script runs and retain the common baseline across words."""
    pieces = []
    cursor = 0.
    for bn, chars in groupby(word, lambda c: "\u0980" <= c <= "\u09ff"):
        run = "".join(chars)
        if bn:
            shaper(face).glyphs(run)
        font = f.font(face, size, bn)
        pixels, (x, y) = font.getmask2(run, anchor="ls", mode="L", language="bn" if bn else "en")
        layer = Image.frombytes("L", pixels.size, bytes(pixels))
        require(layer.getbbox() and layer.getextrema()[1] >= 128, "Invisible word")
        pieces.append((round(cursor)+x, y, layer))
        cursor += font.getlength(run, language="bn" if bn else "en")
    left, top = min(x for x, _, _ in pieces), min(y for _, y, _ in pieces)
    right = max(x+p.width for x, _, p in pieces)
    bottom = max(y+p.height for _, y, p in pieces)
    ink = Image.new("L", (right-left, bottom-top))
    for x, y, p in pieces:
        rect = (x-left, y-top, x-left+p.width, y-top+p.height)
        ink.paste(ImageChops.lighter(ink.crop(rect), p), rect)
    box = ink.getbbox()
    return ink.crop(box), top+box[1]


def content(meta, decks, pool, used):
    rng = Random(meta["group"])
    def label(lang):
        while decks[lang]:
            word = decks[lang].pop()
            if mask(word, meta["face"], meta["size"])[0].width <= 147:
                return word
        raise ValueError("No short labels left")
    def pair():
        words = [label("bn"), label("en")]
        rng.shuffle(words)
        return " ".join(words)
    count = sum(n for _, _, n in owners(meta))
    labels = []
    for j in range(count-1):
        if j in (0, 1, count-2):
            script = ("alternating" if meta["ruled"] else "block") if j == 0 else "ascii" if j == 1 else "bengali"
            code = number(rng, script, meta["leading"] if not j else False, pool, used)
            lang = "en" if j == 1 or (j == 0 and meta["head_en"]) else "bn"
            labels.append(label(lang)+" "+code)
        else:
            labels.append(pair())
    return [*labels, labels[0]], pair(), pair()


def canvas(meta, contents, control=False):
    """Measure source ink after rasterization, before any angle is applied."""
    body, title, footer = contents
    rng = Random(meta["group"]+"/paper")
    rows, cols = meta["shape"]
    xs, ys = [rng.randint(72, 98)], [164]
    for c in range(cols):
        xs.append(xs[-1] + 342 + (17*c + rng.randrange(6)) % 47)
    for r in range(rows):
        ys.append(ys[-1] + 122 + (17*r + rng.randrange(5)) % 33)
    w, h = xs[-1]+rng.randint(76, 108), ys[-1]+164
    kind = meta["control"] if control else "table"
    shade, weight = meta["shade"], meta["rule_width"]
    paper, size = rng.randint(237, 251), meta["size"]
    image = Image.new("L", (w, h), paper)
    draw = ImageDraw.Draw(image)
    lines, cells = [], []

    def line(text, role, l, r, center, cell=None, part=0):
        pieces = [mask(s, meta["face"], size) for s in text.split()]
        gap = round(size*.42)
        width = sum(p.width for p, _ in pieces) + gap*(len(pieces)-1)
        require(width <= r-l-32, "Narrow source cell")
        base = center - (min(t for _, t in pieces) + max(t+p.height for p, t in pieces))//2
        x = rng.choice((l+16, (l+r-width)//2, r-width-16))
        words = []
        for ink, t in pieces:
            box = (x, base+t, x+ink.width, base+t+ink.height)
            require(image.crop(box).getextrema() == (paper, paper), "Overlapping word, rule or page edge")
            image.paste(24, box, ink)
            actual = image.crop(box)
            a, b, c, d = ImageChops.difference(actual, Image.new("L", actual.size, paper)).getbbox()
            words.append([x+a, base+t+b, x+c, base+t+d])
            x += ink.width+gap
        bbox = [words[0][0], min(q[1] for q in words), words[-1][2], max(q[3] for q in words)]
        lines.append(dict(ref=text, role=role, cell=cell, part=part, box=bbox, word_boxes=words))

    surface = "ink"
    if not control:
        cursor = 0
        for anchor, span, count in owners(meta):
            r, c = anchor
            box = [xs[c], ys[r], xs[c+span[1]], ys[r+span[0]]]
            l, t, u, b = box
            draw.line([(l, t), (u, t), (u, b), (l, b), (l, t)], shade, weight)
            cells.append(dict(cell=anchor, span=span, box=box, count=count))
            for part in range(count):
                line(body[cursor], "cell", l, u, (t+b)//2 + (2*part-count+1)*26, anchor, part)
                cursor += 1
        require(cursor == len(body), "Dropped line")
    else:
        if kind in ("ruled", "detached") or (kind == "blank" and meta["ruled"]):
            for y in ys:
                draw.line((xs[0], y, xs[-1], y), shade, weight)
        if kind == "blank":
            surface = "unmarked" if not meta["ruled"] else "ruled"
            if surface == "unmarked":
                # No strokes. A weak illumination gradient makes the two rasters distinct.
                image = Image.linear_gradient("L").resize((w, h)).point(lambda v: paper-4+v*8/255)
        else:
            mid = (xs[0]+xs[-1])//2
            for i, (t, b) in enumerate(zip(ys, ys[1:])):
                if kind == "ruled":
                    line(body[i], "item", xs[0], xs[-1], (t+b)//2)
                else:
                    if kind == "detached":
                        draw.line((mid, t+18, mid, b-18), shade, weight)
                    line(body[2*i], "item", xs[0], mid, (t+b)//2)
                    line(body[2*i+1], "item", mid, xs[-1], (t+b)//2)
    descriptor = dict(kind=kind, table=not control, blank=not lines, surface=surface,
                      shape=meta["shape"] if not control else [0, 0], paper=paper, cells=cells, lines=lines)
    yield image, descriptor
    if not control:
        # Only draw the surrounding ink after taking a copy. Keep all body positions fixed.
        image = image.copy()
        lines = []
        line(title, "title", xs[0], xs[-1], 91)
        line(footer, "footer", xs[0], xs[-1], h-91)
        yield image, dict(descriptor, lines=[lines[0], *descriptor["lines"], lines[1]])


def rotate(meta, image, source, view):
    """Map source pixel edges using the forward transform of Pillow's centered rotation."""
    w, h = image.size
    angle = meta["tilt"] if view in ("tilt", "both", "control_tilt") else 0.
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    matrix = [[c, s, (w*(1-c)-h*s)/2], [-s, c, (h*(1-c)+w*s)/2]]

    def quad(box):
        l, t, r, b = box
        p = [[round(a*x+d*y+e, 8) for a, d, e in matrix]
             for x, y in ((l, t), (r, t), (r, b), (l, b))]
        require(all(4 <= x <= w-4 and 4 <= y <= h-4 for x, y in p), "Clipped reference")
        return p

    cells = [dict(q, quad=quad(q["box"])) for q in source["cells"]]
    lines = [dict(q, quad=quad(q["box"]), words=list(map(quad, q["word_boxes"]))) for q in source["lines"]]
    if angle:
        image = image.rotate(angle, Image.Resampling.BICUBIC, fillcolor=source["paper"])
    buf = BytesIO()
    image.save(buf, "PNG")
    raw = buf.getvalue()
    id_ = sha256(raw).hexdigest()
    blind = dict(id=id_, img=id_+".png", image_sha256=id_, width=w, height=h)
    attrs = {k: meta[k] for k in ("group", "face", "size", "rule_width", "shade")}
    page = dict(source, **blind, **attrs, angle=angle, affine=matrix, view=view,
                surrounded=view in ("surround", "both"), cells=cells, lines=lines)
    return page, blind, raw


def pages(meta, contents):
    for control in (False, True):
        for i, (image, spec) in enumerate(canvas(meta, contents, control)):
            j = 4 if control else 2*i
            for view in VIEWS[j:j+2]:
                yield rotate(meta, image, spec, view)


def inspect(pages_, pool):
    """Check the pairing and physical coverage independently of the detector."""
    groups = defaultdict(dict)
    labels, values, families, words, hashes = set(), set(), set(), set(), set()
    counts = Counter()
    for p in pages_:
        require(p["id"] not in hashes and p["id"] not in pool["images"] and p["view"] not in groups[p["group"]],
                "Repeated page or condition")
        hashes.add(p["id"])
        groups[p["group"]][p["view"]] = p
        require(p["blank"] == (not p["lines"]) and len(p["lines"]) <= 15, "Unexpected page size")
        if p["table"]:
            counts.update(table_pages=1, table_lines=len(p["lines"]), cells=len(p["cells"]),
                          occupied=sum(c["count"] > 0 for c in p["cells"]),
                          spans=sum(c["span"] != [1, 1] for c in p["cells"]),
                          wraps=sum(c["count"] > 1 for c in p["cells"]))
            slots, order = [], []
            for cell in p["cells"]:
                r, c = cell["cell"]
                h, w = cell["span"]
                slots.extend(product(range(r, r+h), range(c, c+w)))
                order.extend((cell["cell"], i) for i in range(cell["count"]))
            require(sorted(slots) == list(product(*map(range, p["shape"]))) and
                    order == [(q["cell"], q["part"]) for q in p["lines"] if q["role"] == "cell"],
                    "Invalid physical partition or reading order")
        else:
            require(not p["cells"] and all(q["role"] == "item" and q["cell"] is None for q in p["lines"]),
                    "Control assigned to a table")
            counts.update(control_pages=1, control_lines=len(p["lines"]), blanks=int(p["blank"]))
        for line in p["lines"]:
            require(len(line["ref"].split()) == len(line["words"]) == 2 and
                    (line["role"] == "cell") == (line["cell"] is not None), "Invalid occurrence")
    require(len(groups) == 32, "Missing source groups")
    for subset in groups.values():
        require(set(subset) == set(VIEWS), "Incomplete source")
        require(len({(p["width"], p["height"]) for p in subset.values()}) == 1, "Changed paper")
        for a, b in zip(VIEWS[::2], VIEWS[1::2], strict=True):
            first, tilt = subset[a], subset[b]
            require(first["angle"] == 0 and tilt["angle"] == subset["tilt"]["angle"] != 0
                    and first["kind"] == tilt["kind"], "Incorrect rotation")
            for k in ("lines", "cells"):
                for q, t in zip(first[k], tilt[k], strict=True):
                    require(all(t[n] == v for n, v in q.items() if n not in ("quad", "words")),
                            "Unpaired angle")
        for a, b in (("grid", "surround"), ("tilt", "both")):
            body, framed = subset[a], subset[b]
            require(body["cells"] == framed["cells"] and body["lines"] == framed["lines"][1:-1]
                    and framed["lines"][0]["role"] == "title" and framed["lines"][-1]["role"] == "footer",
                    "Changed surrounded body")
        lines = subset["surround"]["lines"]
        seen = set()
        for i, q in enumerate(lines):
            label = q["ref"]
            if i == len(lines)-2:
                require(label == lines[1]["ref"] and q["cell"] != lines[1]["cell"], "Lost repeated line")
                continue
            require(f.vocabulary.nfc(label) == label and set(label) <= set(f.vocabulary.ALPHABET)
                    and key(label) not in labels and key(label) not in pool["labels"], "Unexpected line")
            labels.add(key(label))
            seen.add(label)
            for word in label.split():
                family = f.family(word)
                ks = f.values(word)
                require(guards.admissible(word, pool) and family not in families
                        and (all(map(f.in_band, ks)) if ks else f.in_band(family)), "Exposed or reused word")
                words.add(key(word))
                families.add(family)
                values.update(ks)
        require(all(q["ref"] in seen for q in subset["control"]["lines"]), "Unpaired control")
    lists = dict(words=words, families=families, labels=labels, values=values, images=hashes)
    require(tuple(map(len, lists.values())) == (656, 656, 328, 112, 192), "Unexpected lexical coverage")
    require(dict(counts) == dict(table_pages=128, table_lines=1312, cells=1184, occupied=1120, spans=64,
                                 wraps=64, control_pages=64, control_lines=240, blanks=16), "Unexpected panel")
    return counts, lists


def build(lab):
    f.private(lab)
    fonts = {k: v for k, v in f.FONTS.items() if k.startswith("noto/")}
    notice = f.NOTICES["noto-core"]
    require(f.features.check("raqm") and all(f.ink.digest(f.font_path(k)) == v for k, v in fonts.items())
            and f.ink.digest(Path("/usr/share/doc/fonts-noto-core/copyright")) == notice, "Changed font environment")
    pool = exclusions(lab)
    decks, used, items = names(pool), set(), []
    for i in range(32):
        meta = design(i)
        items.extend(pages(meta, content(meta, decks, pool, used)))
    Random(VERSION+"/order").shuffle(items)
    refs = [r for r, _, _ in items]
    totals, lists = inspect(refs, pool)
    files = {"inputs/"+b["img"]: data for _, b, data in items}
    files["inputs/manifest.jsonl"] = b"".join(encoded(b) for _, b, _ in items)
    files["refs.json"] = encoded(refs)
    for kind, hashes in lists.items():
        files[kind+".sha256"] = f.lines(sorted(hashes))
    pins = {k: sha256(data).hexdigest() for k, data in files.items() if not k.endswith(".png")}
    summary = dict(version=VERSION, scripts=guards.scripts([__file__]), groups=32, pages=len(refs),
                   python=sys.version.split()[0], pillow=f.pillow, raqm=f.features.version("raqm"),
                   freetype=f.features.version("freetype2"), harfbuzz=shaper(f.FACES[0]).hb.VERSION_STRING,
                   fonts=fonts, notice=notice, historical=HISTORY, extra=EXTRA, alias_limit=guards.LIMIT,
                   inputs_sha256=pins["inputs/manifest.jsonl"], refs_sha256=pins["refs.json"],
                   lists={k: pins[k+".sha256"] for k in lists}, counts=dict(totals))
    files["summary.json"] = encoded(summary)
    return files, refs


def stage(root, lab):
    f.private(root.parent)
    require(not root.exists() and not root.is_symlink(), "Expected fresh output")
    files, _ = build(lab)
    root.mkdir(mode=0o700)
    (root/"inputs").mkdir(mode=0o700)
    for name, raw in files.items():
        f.write(root/name, raw)
    return sha256(files["summary.json"]).hexdigest()


def verify(root, pin, lab):
    """Rebuild from source, compare every byte and return pages in blind order."""
    f.private(root)
    f.private(root/"inputs")
    require(sha256(f.read(root/"summary.json")).hexdigest() == pin, "Changed grid receipt")
    files, refs = build(lab)
    require({p.name for p in root.iterdir()} == {k.split("/")[0] for k in files} and
            {"inputs/"+p.name for p in (root/"inputs").iterdir()} == {k for k in files if "/" in k},
            "Unexpected grid inventory")
    for name, raw in files.items():
        path = root/name
        require(path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077
                and f.read(path) == raw, "Changed private grid artifact")
    return refs


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = cli.add_subparsers(dest="action", required=True)
    for mode in ("stage", "verify"):
        p = actions.add_parser(mode, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("--lab", type=Path, required=True)
        if mode == "verify":
            p.add_argument("--pin", required=True)
    args = cli.parse_args()
    if args.action == "stage":
        print(stage(args.root, args.lab))
    else:
        print(f.encode(dict(verified=args.pin, pages=len(verify(args.root, args.pin, args.lab)))))
