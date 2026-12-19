"""Render original single-line training and development images with measured word ink.

No inference, system font fallback or dataset inputs. Keep manifests containing
labels local and use each split's inputs/ alone for blind prediction.
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFont, __version__ as pillow_version, features

import vocabulary as vocab

VERSION = "printed-words-1"
BUNDLED = Path(__file__).resolve().parents[2] / "eval/fonts"
SYSTEM = Path("/usr/share/fonts/truetype/noto")
FONTS = {
    ("bn", "Sans"): (BUNDLED / "NotoSansBengali-Regular.ttf",
                     "9bb35b3547829ecc42041b6017e87fd4c5f1da1edcd00f59171777050f346018"),
    ("bn", "Serif"): (BUNDLED / "NotoSerifBengali-Regular.ttf",
                      "32b4aeb731e3819d7a31216c885208a96e402ceeebb30fc39723b99220708fef"),
    ("en", "Sans"): (SYSTEM / "NotoSans-Regular.ttf",
                     "89c3c497f618fdaa0b2d1e98fef93582f28c71debd2c4a8cdf41f190ced2909d"),
    ("en", "Serif"): (SYSTEM / "NotoSerif-Regular.ttf",
                      "9d7583b7dc9e812afd32a14280c5cac3160012efe50c8d08938f4fea266ff67f"),
}
# Number of blank images, single words and lines per length from two to seven.
FULL = {"train": (1024, 20480, 2048), "dev": (128, 1280, 128)}
SMOKE = {"train": (12, 96, 14), "dev": (6, 48, 7)}
PAPERS = ("plain", "ramp", "fold", "dots", "rule", "frame")
SIZES = (22, 25, 28, 32, 36, 40, 44, 48)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_fonts():
    if not features.check("raqm") or any(digest(p) != pin for p, pin in FONTS.values()):
        raise ValueError("requires RAQM and the four pinned Noto font files")


def language(text):
    return "bn" if any("\u0980" <= c <= "\u09ff" for c in text) else "en"


@lru_cache(maxsize=64)
def face(lang, family, size):
    return ImageFont.truetype(str(FONTS[lang, family][0]), size, layout_engine=ImageFont.Layout.RAQM)


@lru_cache(maxsize=2048)
def ink(text, family, size):
    """Return an isolated word mask and its top relative to the shared baseline."""
    lang = language(text)
    font = face(lang, family, size)
    left, top, right, bottom = font.getbbox(text, anchor="ls", language=lang)
    pad = 8
    mask = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad))
    ImageDraw.Draw(mask).text((pad - left, pad - top), text, anchor="ls", language=lang, font=font, fill=255)
    bbox = mask.getbbox()
    if not bbox or min(bbox[:2]) < 1 or bbox[2] >= mask.width or bbox[3] >= mask.height:
        raise ValueError("empty or clipped glyph mask")
    return mask.crop(bbox), top - pad + bbox[1]


def background(size, split, index):
    """Reconstruct the exact unmarked paper from split, row number and dimensions."""
    rng = random.Random(f"{VERSION}/paper/{split}/{index}")
    w, h = size
    style = rng.choice(PAPERS)
    level = rng.randint(219, 252)
    image = Image.new("L", size, level)
    pen = ImageDraw.Draw(image)
    if style == "ramp":
        drop = rng.randint(14, 38)
        for x in range(w):
            pen.line((x, 0, x, h - 1), fill=level - x * drop // w)
    elif style == "fold":
        middle = rng.randrange(w)
        for x in range(max(0, middle - 12), min(w, middle + 13)):
            pen.line((x, 0, x, h - 1), fill=level - 36 + 3 * abs(x - middle))
    elif style == "dots":
        for _ in range(w * h // 150):
            pen.point((rng.randrange(w), rng.randrange(h)), fill=level - rng.randint(8, 40))
    elif style == "rule":
        pen.line((1, h - 4, w - 2, h - 3), fill=164)
    elif style == "frame":
        pen.rectangle((2, 2, w - 3, h - 3), outline=171)
    return image, style


def layout(tokens, rng, family):
    """Fit words as a unit, preserving aspect ratios, word order and baseline."""
    left, right = rng.randint(9, 28), rng.randint(9, 28)
    above, below = rng.randint(7, 19), rng.randint(7, 19)
    if not tokens:
        width = rng.randint(45, 245) if rng.randrange(3) else rng.randint(150, 1030)
        return (width, rng.randint(32, 86)), [], None
    gaps = [rng.uniform(.27, .68) for _ in tokens[1:]]
    initial = rng.randrange(len(SIZES))
    for size in reversed(SIZES[:initial + 1]):
        masks = [ink(t, family, size) for t in tokens]
        baseline = above - min(top for _, top in masks)
        x, h = left, 0
        pieces = []
        for i, (mask, top) in enumerate(masks):
            if i:
                x += round(gaps[i - 1] * size)
            y = baseline + top
            pieces.append((mask, (x, y, x + mask.width, y + mask.height)))
            x += mask.width
            h = max(h, y + mask.height)
        if x + right <= 1440 and h + below <= 108:
            return (x + right, h + below), pieces, size
    raise ValueError("line exceeds canvas limit at minimum size")


def render(tokens, split, index, attempt=0):
    """Render one grayscale image with half-open rectangles covering all changed pixels."""
    if (len(tokens) > 7 or any(not t or t != vocab.nfc(t) or " " in t or
                               set(t) - set(vocab.ALPHABET) for t in tokens)):
        raise ValueError("invalid text")
    rng = random.Random(f"{VERSION}/layout/{split}/{index}/{attempt}")
    family = rng.choice(("Sans", "Serif"))
    size, pieces, font_size = layout(tokens, rng, family)
    image, style = background(size, split, index)
    tone = rng.randint(8, 108)
    words = []
    for text, (mask, box) in zip(tokens, pieces, strict=True):
        before = image.crop(box)
        image.paste(tone, box, mask)
        delta = ImageChops.difference(before, image.crop(box))
        if delta.getextrema()[1] < 48:
            raise ValueError("insufficient visible ink")
        x, y = box[:2]
        a, b, c, d = delta.getbbox()
        words.append(dict(text=text, box=[x + a, y + b, x + c, y + d]))
    return image, words, (style, family, font_size)


def lines(split, counts, augment=None):
    blanks, singles, per_length = counts
    rng = random.Random(f"{VERSION}/labels/{split}")
    deck = vocab.Labels(rng, split == "dev", augment)
    lengths = [0] * blanks + [1] * singles + list(range(2, 8)) * per_length
    rng.shuffle(lengths)
    unique = set()
    for n in lengths:
        if n == 0:
            yield []
            continue
        for _ in range(256):
            words = deck.line(n)
            if n == 1 or tuple(words) not in unique:
                if n > 1:
                    unique.add(tuple(words))
                yield words
                break
        else:
            raise ValueError("could not draw a distinct multiword line")


def encode(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def split_files(path, counts, rasters, augment=None):
    path.mkdir(mode=0o700)
    images = path / "inputs"
    images.mkdir(mode=0o700)
    split = path.name
    label_set, tokens, image_hashes = set(), set(), set()
    sizes, fonts, papers, lengths = Counter(), Counter(), Counter(), Counter()
    chars, total, scripts = Counter(), Counter(), Counter()
    manifest, blind = path / "manifest.jsonl", images / "manifest.jsonl"
    with manifest.open("x", encoding="utf-8") as refs, blind.open("x", encoding="utf-8") as inputs:
        for i, text in enumerate(lines(split, counts, augment)):
            for attempt in range(8):
                image, words, (style, family, size) = render(text, split, i, attempt)
                raster = (image.size, sha256(image.tobytes()).digest())
                if raster not in rasters:
                    break
            else:
                raise ValueError("repeated decoded raster")
            rasters.add(raster)
            out = BytesIO()
            image.save(out, format="PNG")
            raw = out.getvalue()
            sha = sha256(raw).hexdigest()
            image_hashes.add(sha)
            item = dict(id=sha, img=sha + ".png", image_sha256=sha, width=image.width, height=image.height)
            (images / item["img"]).write_bytes(raw)
            print(encode(item), file=inputs)
            label = " ".join(text)
            print(encode(dict(item, blank=not text, label=label, words=words)), file=refs)
            lengths[len(text)] += 1
            papers[style] += 1
            if not text:
                continue
            label_set.add(label)
            chars.update(label)
            tokens.update(text)
            sizes[size] += 1
            fonts[family] += 1
            langs = {language(t) for t in text}
            scripts["mixed" if len(langs) == 2 else langs.pop()] += 1
            for word in text:
                total["words"] += 1
                total["conjunct_words"] += int("্" in word)
                total["punctuated_words"] += int(any(c in vocab.PUNCT for c in word))
                numbers = "".join(c for c in word if c.isdecimal())
                total["leading_zero_words"] += int(len(numbers) > 1 and numbers[0] in "০0")
                total["ascii_digit_words"] += int(any(c.isdecimal() and c.isascii() for c in word))
                total["bn_digit_words"] += int(any(c in vocab.BN_DIGITS for c in word))

    labels = {sha256(t.encode()).hexdigest() for t in label_set}
    for name, hashes in (("labels", labels), ("images", image_hashes)):
        (path / f"{name}.sha256").write_text("".join(v + "\n" for v in sorted(hashes)), encoding="ascii")
    contexts = Counter(c for word in tokens for c in set(word))
    report = dict(images=len(image_hashes), lengths=lengths, scripts=scripts, papers=papers,
                  sizes=sizes, families=fonts, unique_words=len(tokens), unique_labels=len(label_set),
                  characters=chars, distinct_words_per_character=contexts, **total,
                  missing_characters="".join(sorted(set(vocab.ALPHABET) - chars.keys())),
                  punctuation_rate=total["punctuated_words"] / total["words"],
                  manifest_sha256=digest(manifest), inputs_sha256=digest(blind))
    return report, (labels, tokens, image_hashes)


def prepare(destination, smoke=False, augment=None):
    """Create only a fresh private directory. A summary marks a completed pair."""
    verify_fonts()
    if destination.is_symlink() or any((d / ".git").exists() for d in destination.resolve().parents):
        raise ValueError("use a private stage outside Git")
    destination.mkdir(mode=0o700)
    rasters = set()
    settings = SMOKE if smoke else FULL
    train, first = split_files(destination / "train", settings["train"], rasters, augment)
    dev, second = split_files(destination / "dev", settings["dev"], rasters, augment)
    if any(x & y for x, y in zip(first, second, strict=True)):
        raise ValueError("shared nonblank label, token or image across splits")
    if not smoke and train["missing_characters"]:
        raise ValueError("incomplete training alphabet")
    meta = dict(version=VERSION, smoke=smoke, alphabet=vocab.ALPHABET, splits=dict(train=train, dev=dev),
                fonts={p.name: pin for p, pin in FONTS.values()}, python=sys.version.split()[0],
                pillow=pillow_version, raqm=features.version("raqm"), freetype=features.version("freetype2"),
                scripts={p.name: digest(p) for p in (Path(__file__), Path(vocab.__file__))})
    (destination / "summary.json").write_text(encode(meta) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    result = prepare(options.destination, options.smoke)
    for name, summary in result["splits"].items():
        print(name, summary["images"], summary["words"], summary["manifest_sha256"])
