"""Training-only invented Bengali orthographic words. No external text or model inputs."""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import random
import re
import sys

from PIL import Image, ImageChops, ImageFont, features

import render
import vocabulary as vocab

VERSION = "printed-syllables-1"
# One ordinary spelling witnesses each consonant sequence. Witness words
# document the inventory and are excluded from generated training strings.
WITNESSES = """
ক্ক:পক্ক ক্ত:শক্তি ক্র:চক্র ক্ল:ক্লাস ক্ষ:ক্ষতি
ক্য:বাক্য গ্ধ:মুগ্ধ গ্ন:অগ্নি গ্র:গ্রাম গ্য:ভাগ্য
ঙ্ক:অঙ্ক ঙ্খ:শঙ্খ ঙ্গ:রঙ্গ ঙ্ঘ:লঙ্ঘন চ্চ:উচ্চ
চ্ছ:ইচ্ছা চ্য:চ্যুতি জ্জ:লজ্জা জ্ঞ:জ্ঞান জ্ব:জ্বর
জ্য:জ্যোতি ঞ্চ:পঞ্চ ঞ্ছ:বাঞ্ছা ঞ্জ:অঞ্জলি ট্ট:চট্টগ্রাম
ট্র:ট্রেন ড্র:ড্রাম ণ্ট:ঘণ্টা ণ্ঠ:কণ্ঠ ণ্ড:মণ্ডল
ণ্য:পুণ্য ত্ত:উত্তর ত্থ:উত্থান ত্ম:আত্মা ত্য:সত্য
ত্র:পত্র দ্দ:উদ্দেশ্য দ্ধ:বুদ্ধি দ্ভ:উদ্ভিদ দ্ব:দ্বীপ
দ্য:বিদ্যা দ্র:ভদ্র ধ্য:মধ্য ধ্র:ধ্রুব ন্ড:ঠান্ডা
ন্ত:অন্ত ন্থ:গ্রন্থ ন্দ:আনন্দ ন্ধ:বন্ধ ন্ন:অন্ন
ন্য:ধন্য প্ন:স্বপ্ন প্ত:সপ্তাহ প্র:প্রথম প্ল:প্লাবন
ব্দ:শব্দ ব্ধ:উপলব্ধি ব্য:ব্যবহার ব্র:ব্রত ভ্র:ভ্রমণ
ম্প:সম্পদ ম্ব:কম্বল ম্ভ:সম্ভব ম্য:সৌম্য ম্ম:সম্মান
ম্র:নম্র র্ক:তর্ক র্গ:দুর্গ র্ড:কার্ড র্ণ:বর্ণ
র্ত:শর্ত র্দ:সর্দি র্ধ:অর্ধ র্প:দর্পণ র্ব:পূর্ব
র্ম:কর্ম র্য:কার্য র্ষ:বর্ষ ল্ল:পল্লব ল্প:গল্প
ল্য:মূল্য শ্চ:পশ্চিম শ্ব:বিশ্ব শ্র:শ্রম ষ্ট:কষ্ট
ষ্ঠ:ষষ্ঠ ষ্ণ:কৃষ্ণ স্ক:স্কেল স্ত:বস্তা স্থ:স্থান
স্প:স্পষ্ট স্ন:স্নান স্ম:স্মৃতি স্ব:স্বর স্য:শস্য
স্র:স্রোত হ্ন:চিহ্ন হ্ম:ব্রহ্ম হ্র:হ্রাস হ্য:সহ্য
ক্ষ্ম:লক্ষ্মী ক্ষ্য:লক্ষ্য ঙ্ক্ষ:আকাঙ্ক্ষা চ্ছ্ব:উচ্ছ্বাস জ্জ্ব:উজ্জ্বল
ত্ত্ব:তত্ত্ব ন্ত্র:যন্ত্র ন্দ্র:চন্দ্র ন্দ্ব:দ্বন্দ্ব ন্ধ্য:সন্ধ্যা
ম্প্র:সম্প্রতি ষ্ট্র:রাষ্ট্র স্ত্র:অস্ত্র স্থ্য:স্বাস্থ্য স্ক্র:স্ক্রু
স্প্র:স্প্রে র্থ্য:সামর্থ্য র্ধ্ব:ঊর্ধ্ব র্ঘ্য:অর্ঘ্য র্জ্য:বর্জ্য
"""
VOWELS = tuple("অআইঈউঊঋএঐওঔ")
NUKTA = tuple(map(vocab.nfc, ("ড়", "ঢ়", "য়")))
SIMPLE = (*"কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ", *NUKTA)
SIGNS = ("", *"ািীুূৃেৈোৌ")
KHANDA = "ৎ"
INITIAL_SIMPLE = tuple(s for s in SIMPLE if s not in (*NUKTA, "ঙ", "ঞ", "ণ"))
INITIAL_JOINS = tuple("ক্র ক্ল ক্ষ গ্র জ্ঞ জ্ব জ্য ট্র ড্র ত্র ত্য দ্ব দ্র ধ্র ন্য প্র প্ল ব্য ব্র ভ্র শ্ব শ্র স্ক স্ত স্থ স্প স্ন স্ম স্ব স্র হ্র স্ত্র স্ক্র স্প্র".split())
# Keep most samples free of punctuation. Prefixes and suffixes are outside the syllable count.
EDGES = (("", ""),) * 36 + (("(", ")"), ("'", "'"), ("#", ""), ("", "।"), ("", "."),
                             ("", ","), ("", ":"), ("", "!"), ("", "?"))
FONTS = {
    "Sans": render.FONTS["bn", "Sans"],
    "Serif": render.FONTS["bn", "Serif"],
    "Sans-Bold": (render.SYSTEM / "NotoSansBengali-Bold.ttf",
                  "22c9ff99baca4d31c531ce450a1369beed889467e1ad964f4b8a6f810aa46955"),
    "Serif-Bold": (render.SYSTEM / "NotoSerifBengali-Bold.ttf",
                   "96cc17640329810e2ac1b53d61ec4f429ba9bf729d4f37623a296581d79a5133"),
}
DENY_WORDS = "d951250caf4f56b9db047df182b1f0d165b53bcddfc7a170de71f81d02f03d73"
DENY_IMAGES = "5d1e14aa138aac9cd44d57ce8603e0a52eea1ef8ffeedc23c2a8f8f9ae5626be"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(text):
    return sha256(text.encode()).hexdigest()


def inventory():
    joins = {}
    for pair in WITNESSES.split():
        base, witness = vocab.nfc(pair).split(":")
        letters = base.split("্")
        require(base not in joins and len(letters) in (2, 3) and set(letters) <= set(SIMPLE)
                and re.search("(?<!্)" + base + "(?!্)", witness), "Invalid conjunct witness")
        joins[base] = witness
    require(Counter(s.count("্") for s in joins) == {1: 100, 2: 20}
            and set(INITIAL_JOINS) <= joins.keys(), "Changed conjunct inventory")
    return joins


JOINS = inventory()


def exclusions(paths, required):
    """Read only sorted opaque digest sets and require the supplied baseline guard."""
    pins, blocked = [], set()
    for path in paths:
        require(not path.is_symlink() and path.is_file(), "Expected regular exclusion file")
        raw = path.read_bytes()
        values = raw.decode("ascii").splitlines()
        require(values and values == sorted(set(values))
                and all(re.fullmatch("[0-9a-f]{64}", v) for v in values), "Invalid exclusion list")
        blocked.update(values)
        pins.append(sha256(raw).hexdigest())
    require(required in pins, "Missing frozen exclusion list")
    return blocked, sorted(pins)


class Shaper:
    """Reject missing glyphs, dotted circles and unconjoined visible viramas."""
    def __init__(self, name):
        import gi
        gi.require_version("HarfBuzz", "0.0")
        from gi.repository import HarfBuzz as hb

        path, pin = FONTS[name]
        require(render.digest(path) == pin, "Changed Noto Bengali file")
        self.hb = hb
        self.font = hb.font_create(hb.face_create(hb.blob_create_from_file_or_fail(str(path)), 0))
        hb.ot_font_set_funcs(self.font)
        self.lang = hb.language_from_string(b"bn")
        self.exclude = {0, *(hb.font_get_nominal_glyph(self.font, ord(c))[1] for c in "◌্")}
        require(len(self.exclude) == 3, "Missing shaping sentinels")

    def glyphs(self, text):
        hb = self.hb
        buf = hb.buffer_create()
        hb.buffer_add_utf32(buf, list(map(ord, text)), 0, len(text))
        hb.buffer_set_language(buf, self.lang)
        hb.buffer_guess_segment_properties(buf)
        hb.shape(self.font, buf)
        glyphs = tuple(item.codepoint for item in hb.buffer_get_glyph_infos(buf))
        require(glyphs and self.exclude.isdisjoint(glyphs), "Unshaped Bengali sequence")
        return glyphs

    def check(self):
        for base in (*JOINS, *SIMPLE):
            require(len({self.glyphs(base + mark) for mark in SIGNS}) == len(SIGNS),
                    "Indistinguishable vowel forms")
        for vowel in (*VOWELS, KHANDA):
            self.glyphs(vowel)


@dataclass(frozen=True)
class Focus:
    face: str
    length: int
    base: str
    sign: str
    slot: int


def positions(base, n):
    if base in VOWELS:
        return (0,)
    if base == KHANDA:
        return (n - 1,)
    return tuple(range(0 if base in INITIAL_SIMPLE or base in INITIAL_JOINS else 1, n))


def schedule(smoke=False):
    """Stratify by all 16 size/face cells and rotate legal focus positions."""
    items = []
    clusters = tuple(JOINS)
    for family, face in enumerate(FONTS):
        for n in range(2, 6):
            cell = family * 4 + n - 2
            if smoke:
                focus = [(values[(cell * count + j) % len(values)], SIGNS[(cell + j) % len(SIGNS)], j)
                         for values, count in ((clusters, 20), (SIMPLE, 8)) for j in range(count)]
                focus += [(VOWELS[(cell * 3 + k) % 11], "", k) for k in range(3)]
                focus.append((KHANDA, "", 0))
            else:
                focus = [(base, sign, i + j + repeat) for i, base in enumerate((*clusters, *SIMPLE))
                         for j, sign in enumerate(SIGNS) for repeat in range(2)]
                focus += [(v, "", 0) for v in VOWELS for _ in range(28)]
                focus += [(KHANDA, "", 0)] * 32
            for base, sign, offset in focus:
                allowed = positions(base, n)
                slot = allowed[(offset + 2 * family) % len(allowed)]
                items.append(Focus(face, n, base, sign, slot))
    random.Random(VERSION + ("/smoke" if smoke else "/full")).shuffle(items)
    return items


def sample(task, rng):
    """Build context from closed syllable templates. No corpus word is sampled."""
    parts = []
    # At most two conjuncts per word. An extra one must be a two-consonant cluster.
    others = [j for j in range(task.length) if j != task.slot]
    extra = rng.choice(others) if task.length >= 3 and rng.randrange(3) == 0 else None
    for i in range(task.length):
        if i == task.slot:
            part = task.base + task.sign
        elif i == extra:
            part = rng.choice(SECONDARY if i else SECONDARY_INITIAL) + rng.choice(SIGNS)
        elif i == 0 and rng.randrange(6) == 0:
            part = rng.choice(VOWELS)
        else:
            part = rng.choice(SIMPLE if i else INITIAL_SIMPLE) + rng.choice(("", "", "া", "ি", *SIGNS))
        parts.append(part)
    # Only an ordinary context consonant can carry one final modifier.
    candidates = [i for i in others if i != extra and parts[i][0] not in VOWELS]
    if candidates and rng.randrange(8) == 0:
        k = rng.choice(candidates)
        parts[k] += rng.choice("ঁংঃ" if k + 1 < len(parts) else "ঁং")
    left, right = rng.choice(EDGES)
    return tuple(parts), left + "".join(parts) + right


SECONDARY = tuple(s for s in JOINS if s.count("্") == 1)
SECONDARY_INITIAL = tuple(s for s in INITIAL_JOINS if s in SECONDARY)


def generate(tasks, deny):
    """Never allocate the same bare core to different punctuation, contexts or fonts."""
    rng = random.Random(VERSION + "/contexts")
    seen = {checksum(w) for w in JOINS.values()}
    for task in tasks:
        for _ in range(512):
            parts, label = sample(task, rng)
            core = "".join(parts)
            if len(label) > 20 or label != vocab.nfc(label):
                continue
            require(not set(label) - set(vocab.ALPHABET) and label.strip(vocab.PUNCT) == core,
                    "Invalid training label")
            key = checksum(core)
            if key not in seen and key not in deny and checksum(label) not in deny:
                seen.add(key)
                yield task, parts, label
                break
        else:
            raise ValueError("Cannot draw a fresh syllable sequence")


@lru_cache(maxsize=32)
def font(name, size):
    return ImageFont.truetype(str(FONTS[name][0]), size, layout_engine=ImageFont.Layout.RAQM)


def draw(label, family, index, attempt=0):
    rng = random.Random(f"{VERSION}/draw/{index}/{attempt}")
    x, y = rng.randint(9, 28), rng.randint(7, 19)
    right, bottom = rng.randint(9, 28), rng.randint(7, 19)
    start = rng.randrange(len(render.SIZES))
    for size in reversed(render.SIZES[:start + 1]):
        coverage, _ = font(family, size).getmask2(label, mode="L", language="bn")
        mask = Image.frombytes("L", coverage.size, bytes(coverage))
        box = mask.getbbox()
        require(box, "Empty word shape")
        mask = mask.crop(box)
        dims = x + mask.width + right, y + mask.height + bottom
        if dims[0] <= 1440 and dims[1] <= 108:
            break
    else:
        raise ValueError("Cannot fit a single Bengali word")
    # Use the same indexed source of paper as render.py. This lets an
    # independent check recover exact foreground boxes from the PNG alone.
    background, style = render.background(dims, "train", index)
    image = background.copy()
    image.paste(rng.randint(8, 108), (x, y, x + mask.width, y + mask.height), mask)
    delta = ImageChops.difference(background, image)
    require(delta.getextrema()[1] >= 48, "Insufficient visible ink")
    return image, list(delta.getbbox()), size, style


def write(path, payload):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(payload)


def write_records(train, tasks, shapers, deny_words, deny_images):
    """One word, one measured half-open rectangle and no inter-word gap targets."""
    inputs = train / "inputs"
    inputs.mkdir(mode=0o700)
    labels, images, rasters, glyphs = set(), set(), set(), set()
    sizes, families, papers, lengths = Counter(), Counter(), Counter(), Counter()
    chars, contexts, focus, signs, slots = Counter(), Counter(), Counter(), Counter(), Counter()
    total = Counter(leading_zero_words=0, ascii_digit_words=0, bn_digit_words=0)
    manifest, blind = train / "manifest.jsonl", inputs / "manifest.jsonl"
    with manifest.open("xb") as refs, blind.open("xb") as metadata:
        for i, (task, parts, label) in enumerate(generate(tasks, deny_words)):
            signature = task.face, shapers[task.face].glyphs(label)
            require(signature not in glyphs, "Indistinguishable words in one face")
            glyphs.add(signature)
            for attempt in range(8):
                image, box, size, style = draw(label, task.face, i, attempt)
                raster = image.size, sha256(image.tobytes()).digest()
                out = BytesIO()
                image.save(out, format="PNG")
                raw = out.getvalue()
                key = sha256(raw).hexdigest()
                if raster not in rasters and key not in images and key not in deny_images:
                    break
            else:
                raise ValueError("Repeated PNG or decoded raster")
            rasters.add(raster)
            images.add(key)
            labels.add(checksum(label))
            item = dict(id=key, image_sha256=key, img=key + ".png", width=image.width, height=image.height)
            row = dict(item, label=label, blank=False, words=[dict(text=label, box=box)])
            write(inputs / item["img"], raw)
            refs.write((render.encode(row) + "\n").encode())
            metadata.write((render.encode(item) + "\n").encode())
            families[task.face] += 1
            papers[style] += 1
            sizes[size] += 1
            lengths[len(parts)] += 1
            focus[task.base] += 1
            if task.base not in VOWELS and task.base != KHANDA:
                signs[task.sign or "inherent"] += 1
            slots[task.slot] += 1
            chars.update(label)
            contexts.update(set(label))
            total["words"] += 1
            total["conjunct_words"] += int("্" in label)
            total["punctuated_words"] += int(label != "".join(parts))
    n = len(tasks)
    require(len(images) == len(labels) == len(glyphs) == n and labels.isdisjoint(deny_words)
            and images.isdisjoint(deny_images) and set(vocab.BN_LETTERS) <= chars.keys(),
            "Incomplete training inventory or exclusion failure")
    for name, hashes in (("images", images), ("labels", labels)):
        write(train / (name + ".sha256"), "".join(s + "\n" for s in sorted(hashes)).encode())
    split = dict(images=n, lengths={1: n}, scripts={"bn": n}, papers=papers, sizes=sizes,
                 families=families, unique_words=n, unique_labels=n, characters=chars,
                 distinct_words_per_character=contexts, **total,
                 missing_characters="".join(sorted(set(vocab.ALPHABET) - chars.keys())),
                 punctuation_rate=total["punctuated_words"] / n,
                 manifest_sha256=render.digest(manifest), inputs_sha256=render.digest(blind))
    return split, dict(syllables=lengths, focus_bases=focus, focus_signs=signs, focus_slots=slots)


def prepare(destination, deny, deny_images, smoke=False):
    require(not destination.is_symlink() and not destination.exists()
            and not any((parent / ".git").exists() for parent in destination.resolve().parents),
            "Use a fresh training destination outside Git")
    require(features.check("raqm") and len(vocab.ALPHABET) == 146, "Need RAQM and the original scratch alphabet")
    words, word_pins = exclusions(deny, DENY_WORDS)
    images, image_pins = exclusions(deny_images, DENY_IMAGES)
    shapers = {name: Shaper(name) for name in FONTS}
    for shaper in shapers.values():
        shaper.check()
    tasks = schedule(smoke)
    destination.mkdir(mode=0o700)
    train = destination / "train"
    train.mkdir(mode=0o700)
    split, coverage = write_records(train, tasks, shapers, words, images)
    report = dict(version=VERSION, smoke=smoke, alphabet=vocab.ALPHABET, splits=dict(train=split),
                  exclusions=dict(words=word_pins, images=image_pins), coverage=coverage,
                  fonts={p.name: h for p, h in FONTS.values()}, python=sys.version.split()[0],
                  pillow=render.pillow_version, raqm=features.version("raqm"),
                  freetype=features.version("freetype2"), harfbuzz=shapers["Sans"].hb.VERSION_STRING,
                  scripts={p.name: render.digest(p) for p in
                           (Path(__file__), Path(vocab.__file__), Path(render.__file__))})
    write(destination / "summary.json", (render.encode(report) + "\n").encode())
    return report


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--deny", type=Path, action="append", required=True, metavar="WORDS_SHA256")
    parser.add_argument("--deny-images", type=Path, action="append", required=True, metavar="IMAGES_SHA256")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train = prepare(**vars(args))["splits"]["train"]
    print("train", train["images"], train["unique_words"], train["manifest_sha256"])
