"""Freeze a private, scoring-only transfer set of handwritten Bengali numbers and blank controls."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from statistics import median
import sys

from PIL import Image, ImageChops, __version__ as pillow_version, features

import banglalekha as original
import banglalekha_transfer as transfer

VERSION = "hand-numbers-1"
PROVENANCE = {
    "source": "Biswas et al., BanglaLekha-Isolated v2, https://data.mendeley.com/datasets/hf6sf8zrkc/2",
    "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
    "changes": "Cropped isolated masks, composed and scaled fields, altered contrast, added blank paper.",
}
PRIOR = {
    "banglalekha.py": "9ff460b9f7b882e12227abe0facb3430244ef14d963e6244ada3115d276af815",
    "banglalekha_transfer.py": "69ddd641eb9aa86cb2215bf973db57efa629b25ea67ad625bfdc33fb9db13b2d",
}
ORIGINAL_SHA = "bfdafe6119713c27c1f593f9581e1afaa4ead360bba664ff4d933f16fe72c27f"
SELECTION_SHA = "c72ccd77b214a6cd668b66f689fed66c98da5353ea8ad0070001542284fca814"
COUNTS = {1: 90, 2: 90, 3: 90, 4: 100, 5: 100, 6: 100}
DIGITS = "০১২৩৪৫৬৭৮৯"
VIEWS = ("normal", "faint", "small", "blank")
KEYS = ("id", "img", "image_sha256", "width", "height")
N = sum(COUNTS.values())


def digest(data):
    return sha256(data).hexdigest()


def encode(record):
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def select(forms):
    """The old inventory already rejects incomplete forms and globally repeated decoded images."""
    check(len(forms) == 1875, "Wrong eligible inventory")

    def fingerprint(batch):
        return digest(b"".join(g[k][0] for g in batch for k in range(51, 61)))

    check(fingerprint(forms[:800]) == ORIGINAL_SHA, "Unexpected original form selection")
    prior = forms[:800] + transfer.select(forms)
    chosen = Random(VERSION + "/forms").sample(forms[len(prior):], N)
    for index in (0, 1):  # Raw PNG bytes and decoded pixels including shape.
        def keys(groups):
            return {g[k][index] for g in groups for k in range(51, 61)}
        stamps = keys(chosen)
        check(len(stamps) == 10 * N and stamps.isdisjoint(keys(prior)), "Duplicate source or overlap")
    check(fingerprint(chosen) == SELECTION_SHA, "Unexpected fresh selection")
    return chosen


def words():
    """Each pattern contributes ten rotations, balancing every position within its length."""
    # Earlier target generators are used solely to deny previously tested composites.
    deny = {s for s in original.targets() + transfer.targets() if len(s) == 4}
    check(len(deny) == 650, "Changed exclusions")
    rng = Random(VERSION + "/words")
    out = []
    for n, count in COUNTS.items():
        patterns = set()
        for i in range(count // 10):
            # In a repeated pattern use exactly one double or one triple.
            if n == 1:
                out.extend(DIGITS)
                continue
            copies = 3 if n >= 3 and i == 0 else 2 if i < {2: 1, 3: 4}.get(n, 5) else 1
            for _ in range(1000):
                parts = [0] * copies + rng.sample(range(1, 10), n - copies)
                rng.shuffle(parts)
                offsets = tuple((d - parts[0]) % 10 for d in parts)
                cycle = ["".join(DIGITS[(d + k) % 10] for d in offsets) for k in range(10)]
                if offsets in patterns or deny.intersection(cycle):
                    continue
                patterns.add(offsets)
                out.extend(cycle)
                break
            else:
                raise ValueError("Cannot allocate fresh words")
    rng.shuffle(out)
    check(Counter(map(len, out)) == COUNTS and len({s for s in out if len(s) > 1}) == 480,
          "Unexpected target population")
    return out


def mask(group, char):
    raw_sha, pixel_sha, path = group[51 + DIGITS.index(char)]
    try:
        raw = path.read_bytes()
    except OSError:
        raise ValueError("Cannot read selected numeral") from None
    check(sha256(raw).digest() == raw_sha, "Changed numeral")
    with Image.open(BytesIO(raw)) as image:
        check(sha256(str(image.size).encode() + image.tobytes()).digest() == pixel_sha,
              "Changed decoded numeral")
        return image.crop(image.getbbox())


def fit(image, w, h):
    """Preserve aspect ratio with nearest-integer dimensions."""
    scale = min(w / image.width, h / image.height)
    size = tuple(max(1, round(d * scale)) for d in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)


def render(index, glyphs):
    rng = Random(f"{VERSION}/paper/{index}")
    height = rng.randint(56, 96)
    width = round(height * rng.randint(340, 640) / 100)
    corners = Image.new("L", (2, 2))
    corners.putdata([rng.randint(232, 252) for _ in range(4)])
    paper = corners.resize((width, height), Image.Resampling.BILINEAR)

    gap = round(height * rng.randint(4, 10) / 100)
    limit = (width - 2 * (height // 6) - (len(glyphs) - 1) * gap) // len(glyphs)
    scale = rng.randint(61, 76)
    parts = [fit(g, min(limit, round(height * .83)), round(height * (scale + rng.randint(-3, 3)) / 100))
             for g in glyphs]
    margin = max(1, height // 32)
    w = sum(g.width for g in parts) + gap * (len(parts) - 1)
    h = max(g.height for g in parts) + 2 * margin
    word = Image.new("L", (w, h))
    x = 0
    for g in parts:
        y = (h - g.height) // 2 + rng.randint(-margin, margin)
        word.paste(g, (x, y))
        x += g.width + gap
    word = word.crop(word.getbbox())
    left = rng.randint(height // 8, width - word.width - height // 8)
    top = rng.randint(2, height - word.height - 2)
    small = fit(word, round(word.width * .55), round(word.height * .55))

    def draw(ink, contrast):
        layer = Image.new("L", paper.size)
        point = left + (word.width - ink.width) // 2, top + (word.height - ink.height) // 2
        layer.paste(ink, point)
        return ImageChops.subtract(paper, layer.point([(i * contrast + 127) // 255 for i in range(256)]))

    dark = rng.randint(160, 220)
    return dict(normal=draw(word, dark), faint=draw(word, rng.randint(32, 60)), small=draw(small, dark),
                blank=paper)


def geometry(views):
    """Measure ink relative to that group's own blank after a reference 48 by 288 fit."""
    result = {}
    fitted = {name: fit(image, 288, 48) for name, image in views.items()}
    blank = fitted["blank"]
    result["fit_width"], result["fit_height"] = blank.size
    for mode in VIEWS[:-1]:
        diff = ImageChops.subtract(blank, fitted[mode])
        box = diff.point([0] * 4 + [255] * 252).getbbox()
        check(box, "No visible change from paper after reference fit")
        result[mode + "_width"] = box[2] - box[0]
        result[mode + "_height"] = box[3] - box[1]
    return result


def summarize(labels, measurements):
    counts = {}
    for length in COUNTS:
        words = [s for s in labels if len(s) == length]
        counts[length] = dict(groups=len(words), leading_zero=sum(s.startswith(DIGITS[0]) and length > 1
                                                                 for s in words),
                              repeated=sum(len(set(s)) < length for s in words),
                              adjacent=sum(any(a == b for a, b in zip(s, s[1:])) for s in words))
    return counts, {k: [min(v), median(v), max(v)] for k, v in measurements.items()}


def prepare(images, out, verify=False):
    """Create a new private stage or independently rebuild and compare every expected file."""
    for module in (original, transfer):
        path = Path(module.__file__)
        check(digest(path.read_bytes()) == PRIOR[path.name], "Changed prior selection code")
    check(not images.is_symlink() and not out.is_symlink()
          and not any((p / ".git").exists() for p in out.resolve().parents),
          "Expected numeral directories and private staging outside Git")
    try:
        forms = original.inventory(images)
    except (OSError, ValueError):
        raise ValueError("Cannot verify the ten pinned numeral classes") from None
    chosen = select(forms)
    targets = words()
    inputs = out / "inputs"
    if verify:
        check(not inputs.is_symlink() and {p.name for p in out.iterdir()} ==
              {"manifest.jsonl", "summary.json", "inputs"}, "Unexpected stage structure")
    else:
        out.mkdir(mode=0o700)
        inputs.mkdir(mode=0o700)

    def bind(path, data):
        if verify:
            check(path.is_file() and not path.is_symlink() and path.read_bytes() == data, "Changed artifact")
        else:
            with path.open("xb") as stream:
                path.chmod(0o600)
                stream.write(data)
        return digest(data)

    records = []
    samples = set()
    measures = defaultdict(list)
    for i, (group, text) in enumerate(zip(chosen, targets, strict=True)):
        key = digest(f"{VERSION}/group/{i}".encode())
        glyphs = {c: mask(group, c) for c in sorted(set(text))}
        variants = render(i, [glyphs[c] for c in text])
        for k, v in geometry(variants).items():
            measures[k].append(v)
        for view, image in variants.items():
            buf = BytesIO()
            image.save(buf, format="PNG")
            raw = buf.getvalue()
            ident = digest(raw)
            pixels = digest(str(image.size).encode() + image.tobytes())
            check(pixels not in samples, "Duplicate rendered field")
            samples.add(pixels)
            name = ident + ".png"
            bind(inputs / name, raw)
            records.append(dict(id=ident, img=name, image_sha256=ident, width=image.width, height=image.height,
                                label="" if view == "blank" else text, group=key, view=view))
    records.sort(key=lambda r: r["id"])
    refs = bind(out / "manifest.jsonl", b"".join(map(encode, records)))
    blind = bind(inputs / "manifest.jsonl", b"".join(encode({k: r[k] for k in KEYS}) for r in records))
    check({r["img"] for r in records} | {"manifest.jsonl"} == {p.name for p in inputs.iterdir()},
          "Unexpected blind inputs")
    counts, sizes = summarize(targets, measures)
    meta = dict(version=VERSION, provenance=PROVENANCE, groups=N, images=len(records), by_length=counts,
                geometry_min_median_max=sizes, eligible=len(forms), selected_sha256=SELECTION_SHA,
                digit_placements=sum(map(len, targets)), source_glyphs=sum(len(set(s)) for s in targets),
                source_sha256=original.SOURCE, prior_sha256=[ORIGINAL_SHA, transfer.SELECTED_SHA],
                manifest_sha256=refs, inputs_sha256=blind, python=sys.version.split()[0],
                scripts={**PRIOR, Path(__file__).name: digest(Path(__file__).read_bytes())},
                pillow=pillow_version, zlib=features.version("zlib"))
    return bind(out / "summary.json", encode(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(prepare(args.images, args.out, args.verify))
