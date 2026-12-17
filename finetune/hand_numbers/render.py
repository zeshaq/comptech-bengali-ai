"""Training only. Render matched plain and varied crops from the guarded BPS numeral masks."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import PIL

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "ocr_adapter"))
import hand_fields as hand

VERSION = "hand-numbers-training-v1"
CREDIT = hand.CREDIT + " Composed synthetic strings and blanks with scale, contrast, blur, shade, rules and grain."
CODE = dict(hand.SCRIPTS, **{
    "ocr_adapter/hand_fields.py": "44072fe7af2f5274b6adb87fe64ca1a1c78c847c3b6e0ebb480636f8c89722d7",
    "ocr_adapter/prepare.py": "dea9e650c6f635c5067816c5389586b76c572f7de9b228811b75769101f92fc5",
})
H, W = 48, 288
PER_LENGTH = (32, 32, 32, 40, 40, 40, 40)
N = 281 * sum(PER_LENGTH)
# Index by decimal value. Target ID zero is reserved for padding and the CTC blank.
CLASS = (59, *range(50, 59))
SHAPES = {"plain": ("|u1", (H, W)), "varied": ("|u1", (H, W)),
          "targets": ("<i4", (6,)), "lengths": ("<i4", ())}
LEVEL = np.arange(256, dtype=np.int32)
DENSITY = ((LEVEL[:, None] * LEVEL[None, :] + 127)//255).astype(np.uint8)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def inventory(raw, training):
    check(all(digest(BASE / name) == pin for name, pin in CODE.items()), "Unreviewed source extractor")
    check("".join(hand.bps.CH[c] for c in CLASS) == "০১২৩৪৫৬৭৮৯", "Changed numeral mapping")
    manifest = training / "manifest.jsonl"
    check(not training.is_symlink() and manifest.is_file() and not manifest.is_symlink(),
          "Expected the guarded training manifest")
    records, sources = hand.inventory(raw, training)
    masks, evidence = hand.mask_inventory(raw, records)
    pool = defaultdict(dict)
    for (sheet, cls), mask in masks.items():
        check(mask.mode == "L" and mask.getbbox() == (0, 0, *mask.size), "Invalid training mask")
        pool[sheet][CLASS.index(cls)] = np.asarray(mask)
    check(len(pool) == 281 and Counter(map(len, pool.values())) == {10: 257, 9: 20, 8: 2, 7: 2},
          "Different training coverage")
    return pool, sources, evidence


def plan(pool):
    """Shuffle all sheets together. Assign each of eight image conditions equally within each length."""
    order = []
    rng = random.Random(VERSION + "/plan")
    for sheet, masks in sorted(pool.items()):
        digits = sorted(masks)
        check(1 <= len(digits) <= 10 and all(0 <= d < 10 for d in digits), "Bad alphabet")
        rng.shuffle(digits)
        for length, count in enumerate(PER_LENGTH):
            styles = list(range(8)) * (count//8)
            rng.shuffle(styles)
            for i, style in enumerate(styles):
                word = rng.choices(digits, k=length)
                if length == 1:
                    word[0] = digits[i % len(digits)]  # Every available mask occurs alone.
                elif length >= 2:
                    if i < 8 and 0 in digits:
                        word[0] = 0
                    if 8 <= i < 16:
                        j = rng.randrange(1, length)
                        word[j] = word[j-1]
                order.append((sheet, tuple(word), style))
    rng.shuffle(order)
    return order


def sizes(mask, height, step, limit):
    """Even dimensions keep both renderings on one integer center per character."""
    h, w = mask.shape
    cap = min(34, 2 * ((limit*h)//(2*w)))
    check(cap >= 14, "Excessively wide mask")
    plain = min(height, cap)
    varied = min(plain+step, cap)
    if varied == plain:
        varied -= 2
    varied = max(12, varied)
    return [(2*round(y*w/(2*h)), y) for y in (plain, varied)]


def masks_at_centers(masks, rng):
    plain, varied = np.zeros((2, H, W), dtype=np.uint8)
    boxes = []
    if not masks:
        return plain, varied, boxes
    check(1 <= len(masks) <= 6, "Unexpected digit count")
    gaps = [rng.randint(3, 9) for _ in masks[1:]] + [0]
    limit = 2*min(33, (W-12-sum(gaps))//(2*len(masks)))
    height = rng.randrange(24, 33, 2)
    step = rng.choice((-6, -4, -2, 2, 4, 6))
    shapes = [sizes(m, height+rng.choice((-2, 0, 0, 2)), step, limit) for m in masks]
    widths = [max(w for w, h in pair) for pair in shapes]
    x = rng.randint(6, W-6-sum(widths)-sum(gaps))
    for mask, pair, width, gap in zip(masks, shapes, widths, gaps, strict=True):
        cx, cy = x + width//2, H//2 + rng.randint(-2, 2)
        rectangles = []
        for canvas, (w, h) in zip((plain, varied), pair, strict=True):
            a, b = cx-w//2, cy-h//2
            check(4 <= w <= limit and a >= 6 and a+w <= W-6 and b >= 5 and b+h <= H-5, "Clipped glyph")
            piece = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
            check(np.count_nonzero(piece >= 64) >= 12, "Insufficient resized ink")
            canvas[b:b+h, a:a+w] = piece
            rectangles.append((a, b, a+w, b+h))
        boxes.append(rectangles)
        x += width + gap
    return plain, varied, boxes


def render(masks, style, index):
    """Draw one matched pair. Only the final image arrays and padded targets leave the workstation."""
    check(0 <= style < 8, "Unknown paper condition")
    rng = random.Random(f"{VERSION}/render/{index}")
    pixels = np.random.default_rng(rng.getrandbits(128))
    plain, alpha, boxes = masks_at_centers(masks, rng)
    contrast = 70 + 34*(style//2) + rng.randrange(34)
    blur = rng.choice((0., .45, .7, 1.))
    grain = rng.randint(2, 10)
    paper = rng.randint(209, 242)
    slope = rng.randint(-11, 11)
    coarse = pixels.integers(-9, 10, (4, 12), dtype=np.int16)
    coarse += np.linspace(paper-slope, paper+slope, coarse.shape[1]).round().astype(np.int16)
    background = cv2.resize(coarse, (W, H), interpolation=cv2.INTER_LINEAR)
    if style % 2:
        # Keep the rule clear of the ink area. Apply the same distribution to blank fields.
        y = rng.choice((1, 2, H-3, H-2))
        background[y] -= rng.randint(35, 123)
    if blur:
        background = cv2.GaussianBlur(background, (5, 5), blur)
        alpha = cv2.GaussianBlur(alpha, (5, 5), blur)
    background += pixels.integers(-grain, grain+1, (H, W), dtype=np.int16)
    background = background.clip(0, 255).astype(np.uint8)
    varied = cv2.subtract(background, cv2.LUT(alpha, DENSITY[contrast]))
    visible = cv2.subtract(background, varied)
    minimum = None
    if boxes:
        minimum = min(int(np.count_nonzero(visible[b:d, a:c] >= 12)) for _, (a, b, c, d) in boxes)
        check(minimum >= 12, "Insufficient visible ink against matched paper")
    else:
        check(not visible.any() and not plain.any(), "Ink on blank")
    return 255-plain, varied, dict(style=style, boxes=boxes, contrast=contrast, blur=blur, grain=grain,
                                    paper=paper, slope=slope, min_visible=minimum)


def validate_targets(targets, lengths):
    check(targets.shape == (len(lengths), 6) and lengths.ndim == 1
          and lengths.dtype == targets.dtype == np.dtype("<i4")
          and np.all((lengths >= 0) & (lengths <= 6))
          and np.all((targets >= 0) & (targets <= 10))
          and np.array_equal(targets > 0, np.arange(6)[None, :] < lengths[:, None]),
          "Invalid target lengths, IDs or padding")


def store(path, data, verify):
    if verify:
        check(path.is_file() and not path.is_symlink() and path.read_bytes() == data, "Changed staged file")
    else:
        with path.open("xb") as f:
            f.write(data)


def process(root, pool, sources, evidence, verify):
    train = root / "train"
    if not verify:
        train.mkdir(mode=0o700)
    else:
        check(not train.is_symlink() and {p.name for p in train.iterdir()} ==
              {"hashes.json", *(name + ".npy" for name in SHAPES)}, "Unexpected model inputs")
    store(root / "sources.jsonl", sources, verify)
    store(root / "masks.jsonl", evidence, verify)
    order = plan(pool)
    count = len(order)
    check(count == N, "Incomplete plan")
    arrays = {}
    for name, (dtype, dims) in SHAPES.items():
        path = train / (name + ".npy")
        shape = (count, *dims)
        if verify:
            check(path.is_file() and not path.is_symlink(), "Unexpected training array")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            check(array.shape == shape and array.dtype.str == dtype and array.flags.c_contiguous,
                  "Wrong training array format")
        else:
            array = np.lib.format.open_memmap(path, mode="w+", shape=shape, dtype=dtype, version=(1, 0))
        arrays[name] = array
    coverage, stats = Counter(), Counter()
    unique = {"plain": set(), "varied": set()}
    limits = []
    ledger = root / "provenance.jsonl"
    check(not ledger.is_symlink(), "Unexpected private ledger")
    with ledger.open("rb" if verify else "xb") as stream:
        for i, (sheet, word, style) in enumerate(order):
            masks = [pool[sheet][d] for d in word]
            plain, varied, entry = render(masks, style, i)
            ids = [d+1 for d in word] + [0]*(6-len(word))
            for key, value in (("plain", plain), ("varied", varied), ("targets", ids), ("lengths", len(word))):
                if verify:
                    check(np.array_equal(arrays[key][i], value), "Array changed on replay")
                else:
                    arrays[key][i] = value
            for key, image in (("plain", plain), ("varied", varied)):
                unique[key].add(sha256(image).digest())
            record = encode(dict(index=i, sheet=sheet, classes=[CLASS[d] for d in word], **entry))
            if verify:
                check(stream.readline() == record, "Changed training provenance")
            else:
                stream.write(record)
            coverage.update((sheet, d) for d in word)
            if word:
                limits.append(entry["min_visible"])
            stats.update(leading=int(len(word)>1 and word[0] == 0),
                         adjacent=int(any(a == b for a, b in zip(word, word[1:]))),
                         positive_rule=int(bool(word) and style % 2), blank_rule=int(not word and style % 2))
        if verify:
            check(not stream.read(1), "Trailing provenance records")
    if not verify:
        for array in arrays.values():
            array.flush()
    validate_targets(arrays["targets"], arrays["lengths"])
    lengths = np.bincount(arrays["lengths"], minlength=7).tolist()
    check(lengths == [len(pool)*n for n in PER_LENGTH]
          and coverage.keys() == {(s, d) for s, masks in pool.items() for d in masks}
          and stats["blank_rule"]*2 == lengths[0] and stats["positive_rule"]*2 == count-lengths[0],
          "Unexpected training support")
    hashes = {name + ".npy": digest(train / (name + ".npy")) for name in SHAPES}
    store(train / "hashes.json", encode(dict(version=VERSION, n=count, sha256=hashes)), verify)
    report = dict(version=VERSION, n=count, credit=CREDIT, code=CODE, renderer=digest(Path(__file__)),
                  python=sys.version.split()[0], numpy=np.__version__, opencv=cv2.__version__, pillow=PIL.__version__,
                  train_sha256=digest(train / "hashes.json"), provenance_sha256=digest(ledger),
                  training=hand.bps.TRAIN_SHA, sources=hand.SOURCES, masks=hand.MASKS,
                  sheets=len(pool), complete_sheets=sum(len(m)==10 for m in pool.values()),
                  raw_glyphs=len(sources.splitlines()), used_masks=len(coverage),
                  digit_support=[sum(d in m for m in pool.values()) for d in range(10)],
                  lengths=lengths, digit_counts=np.bincount(arrays["targets"].ravel(), minlength=11)[1:].tolist(),
                  minimum_visible=min(limits), unique_images={k: len(v) for k, v in unique.items()},
                  minimum_mask_uses=min(coverage.values()), maximum_mask_uses=max(coverage.values()), **stats)
    store(root / "summary.json", encode(report), verify)
    return report


def prepare(training, raw, destination, verify=False):
    parent = destination.parent
    check(parent.is_dir() and parent.stat().st_uid == os.getuid() and not parent.stat().st_mode & 0o077
          and not destination.is_symlink() and destination.exists() == verify
          and not any((p / ".git").exists() for p in (destination.resolve(), *destination.resolve().parents)),
          "Use a fresh owner-only destination outside Git, or verify an existing stage")
    if verify:
        check(destination.is_dir() and destination.stat().st_uid == os.getuid()
              and not destination.stat().st_mode & 0o077, "Expected private stage")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    pool, sources, evidence = inventory(raw, training)
    if verify:
        return process(destination, pool, sources, evidence, True)
    with TemporaryDirectory(dir=parent) as scratch:
        stage = Path(scratch) / "stage"
        stage.mkdir(mode=0o700)
        summary = process(stage, pool, sources, evidence, False)
        check(not destination.exists() and not destination.is_symlink(), "Destination appeared during rendering")
        stage.rename(destination)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training", "raw", "destination"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(**vars(args)), sort_keys=True))
