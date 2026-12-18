"""Read-only, aggregate-only feasibility audit of the pinned BN-HTRd training lines."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import groupby
import json
import math
from pathlib import Path
import sys
from unicodedata import category, normalize

from PIL import Image

EVAL = Path(__file__).resolve().parents[2] / "eval"
sys.path.insert(0, str(EVAL))
from gcer import seg
from hw_score import hn

SOURCE = "4187f02ad4109b586652f641eb7ce6301119130cf17c7138ab28b65c02b97619"
SPLIT = "2607a74ff55d373a63e3e04e24d5597b65bf29c59d8a099b5d66df5d9006ad3c"
VOCAB = "7562f8a47c200c78f2797e7eb0b80dae6f945dd18a6cd2740e609274f3053b37"
PINS = {"gcer.py": "f66f744e2987b738f0628bdec4e56ad9d571787872e162253626c025e039933e",
        "hw_score.py": "680e8644d76fbe2d647a87d3a7fd211c2234304bd9833950351bc1f6372cb506"}
BUCKETS = (512, 768, 1024, 1280, 1536)
HEIGHT, MARGIN, STRIDE = 48, 8, 4


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def packed(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def validate(rows):
    keys = {"id", "img", "image_sha256", "writer", "ref"}
    for r in rows:
        check(r.keys() == keys and all(isinstance(v, str) and v.strip() for v in r.values()),
              "Invalid training record")
        image = Path(r["img"])
        check(image.name == r["img"] and image.suffix == ".jpg" and r["ref"] == normalize("NFC", r["ref"])
              and hn(r["ref"]) and "\n" not in r["ref"] and "\r" not in r["ref"], "Invalid image or line")
        writer = r["writer"].removeprefix("bn_")
        check(writer.isdecimal() and r["writer"] == "bn_" + str(int(writer)), "Noncanonical writer tag")
    check(all(len({r[k] for r in rows}) == len(rows) for k in ("id", "img", "image_sha256")),
          "Duplicate training identity")


def wording(text):
    """Remove Unicode punctuation only for the diagnostic overlap check."""
    return "".join(" " if category(c).startswith("P") else c for c in hn(text)).split()


def windows(words, n):
    return (tuple(words[i:i+n]) for i in range(len(words)-n+1))


def partition(rows, writers=8):
    """Select whole writer folders without examining labels, then flag the strict subset."""
    available = {r["writer"] for r in rows}
    check(0 < writers < len(available), "Insufficient writers")
    hold = set(sorted(available, key=lambda w: (digest(("bn-hand-lines-v1/"+w).encode()), w))[:writers])
    fit = [i for i, r in enumerate(rows) if r["writer"] not in hold]
    blind = [i for i, r in enumerate(rows) if r["writer"] in hold]
    phrases = set()
    for i in fit:
        tokens = wording(rows[i]["ref"])
        for n in range(1, 6):
            phrases.update(windows(tokens, n))
    strict = []
    for i in blind:
        tokens = wording(rows[i]["ref"])
        if tokens and not any(p in phrases for p in windows(tokens, min(5, len(tokens)))):
            strict.append(i)
    return dict(fit=fit, blind=blind, strict=strict)


def vocabulary(rows, fit):
    characters = "".join(sorted({c for i in fit for c in rows[i]["ref"]}))
    return dict(version="hand-lines-nfc-v1", characters=characters, blank=0)


def source(root):
    path = root / "manifest.jsonl"
    check(root.is_dir() and not root.is_symlink() and not path.is_symlink(), "Expected local training source")
    raw = path.read_bytes()
    check(digest(raw) == SOURCE and all(digest((EVAL / k).read_bytes()) == v for k, v in PINS.items()),
          "Unexpected training inventory or normalizer")
    rows = [json.loads(line) for line in raw.splitlines()]
    validate(rows)
    check(len(rows) == 11936 and {p.name for p in root.iterdir()} == {path.name, *(r["img"] for r in rows)},
          "Incomplete training source")
    split = partition(rows)
    vocab = vocabulary(rows, split["fit"])
    check(digest(packed(split)) == SPLIT and digest(packed(vocab)) == VOCAB, "Changed split or vocabulary")
    return rows, split, vocab


def images(root, rows):
    """Verify bytes and decoded luminance. Never read a file outside this training manifest."""
    seen = set()
    for row in rows:
        path = root / row["img"]
        check(path.parent == root and path.is_file() and not path.is_symlink(), "Expected a local JPEG")
        raw = path.read_bytes()
        check(digest(raw) == row["image_sha256"], "Training hash mismatch")
        with Image.open(BytesIO(raw)) as image:
            check(image.format == "JPEG" and image.mode == "RGB" and image.getexif().get(274, 1) == 1,
                  "Unexpected image format or orientation")
            gray = image.convert("L")
        key = gray.size, digest(gray.tobytes())
        check(key not in seen, "Duplicate gray raster")
        seen.add(key)
        yield gray, len(raw)


def width(w, h):
    """Visible width and bucket depend only on pixel geometry."""
    check(w > 0 and h > 0, "Invalid dimensions")
    natural = max(1, round(HEIGHT*w/h))
    bucket = next((b for b in BUCKETS if natural + 2*MARGIN <= b), None)
    check(bucket is not None, "Oversized line")
    return natural, bucket


def minimum(seq):
    return len(seq) + sum(x == y for x, y in zip(seq, seq[1:]))


def quantiles(numbers):
    values = sorted(numbers)
    return {str(q): values[max(0, math.ceil(len(values)*q/100)-1)] for q in (0, 5, 50, 95, 99, 100)}


def image_stats(root, rows):
    data = defaultdict(list)
    counts = Counter()
    for gray, size in images(root, rows):
        w, h = gray.size
        natural, bucket = width(w, h)
        hist = gray.histogram()
        dark = sum(hist[:128])
        lo, hi = gray.getextrema()
        def percentile(q):
            remaining = math.ceil(w*h*q/100)
            for i, n in enumerate(hist):
                remaining -= n
                if remaining <= 0:
                    return i
        contrast = percentile(99) - percentile(1)
        edges = [(0, 0, w, 1), (0, h-1, w, h), (0, 0, 1, h), (w-1, 0, w, h)]
        border = any(gray.crop(rect).getextrema()[0] < 128 for rect in edges)
        counts.update(bytes=size, border_dark=int(border), no_dark=int(not dark), all_dark=int(hi < 128),
                      majority_dark=int(2*dark > w*h), low_contrast=int(contrast < 32))
        for key, value in dict(width=w, height=h, aspect=w/h, natural=natural, bucket=bucket, darkest=lo,
                               lightest=hi, dark_pct=100*dark/(w*h), contrast=contrast).items():
            data[key].append(value)
    return dict(counts, quantiles={k: quantiles(vals) for k, vals in data.items()}), data["natural"], data["bucket"]


def reuse(rows, texts, split):
    by_text = defaultdict(Counter)
    for row, s in zip(rows, texts, strict=True):
        by_text[s][row["writer"]] += 1
    fit = {texts[i] for i in split["fit"]}
    return dict(distinct=len(by_text), repeated_lines=sum(c.total() for c in by_text.values() if c.total() > 1),
                cross_writer_texts=sum(len(c)>1 for c in by_text.values()),
                cross_writer_lines=sum(c.total() for c in by_text.values() if len(c)>1),
                blind_seen=sum(texts[i] in fit for i in split["blind"]),
                strict_seen=sum(texts[i] in fit for i in split["strict"]))


def analyze(units, split, natural, buckets):
    frequencies = Counter(x for u in units for x in u)
    fit = Counter(x for i in split["fit"] for x in units[i])
    steps = [minimum(u) for u in units]
    repeats = [n-len(u) for n, u in zip(steps, units, strict=True)]
    longest = max(sum(1 for _ in g) for u in units for _, g in groupby(u))
    unknown = {}
    for name in ("blind", "strict"):
        misses = [[t for t in units[i] if t not in fit] for i in split[name]]
        unknown[name] = dict(types=len({t for seq in misses for t in seq}), tokens=sum(map(len, misses)),
                             lines=sum(bool(seq) for seq in misses))
    caps = {}
    for cap in (1280, 1536, 2048):
        slack = [min(w, cap)//STRIDE - n for w, n in zip(natural, steps, strict=True)]
        caps[cap] = dict(over=sum(w>cap for w in natural), short=sum(v<0 for v in slack), slack=quantiles(slack))
    per_split = {}
    for name, idx in split.items():
        slack = [buckets[i]//STRIDE-steps[i] for i in idx]
        per_split[name] = dict(n=len(idx), buckets=Counter(buckets[i] for i in idx),
                               natural_short=sum(natural[i]//STRIDE < steps[i] for i in idx),
                               max_target=max(len(units[i]) for i in idx), max_steps=max(steps[i] for i in idx),
                               bucket_short=sum(v<0 for v in slack), bucket_slack=quantiles(slack))
    return dict(vocabulary=len(frequencies), fit_vocabulary=len(fit), tokens=frequencies.total(),
                singleton=sum(n==1 for n in frequencies.values()), fit_singleton=sum(n==1 for n in fit.values()),
                unknown=unknown, repeat_lines=sum(bool(r) for r in repeats), repeats=sum(repeats),
                longest_run=longest, min_steps=quantiles(steps), caps=caps, split=per_split)


def audit(root):
    rows, split, _ = source(root)
    images_report, natural, buckets = image_stats(root, rows)
    raw = [r["ref"] for r in rows]
    normalized = list(map(hn, raw))
    writers = Counter(r["writer"] for r in rows)
    report = dict(training_sha256=SOURCE, split_sha256=SPLIT, vocabulary_sha256=VOCAB, images=images_report,
                  n=len(rows), writers=len(writers), lines_per_writer=quantiles(writers.values()),
                  group_writers={name: len({rows[i]["writer"] for i in idx}) for name, idx in split.items()},
                  changed_hn=sum(x!=y for x, y in zip(raw, normalized)),
                  twice_changed_hn=sum(s!=hn(s) for s in normalized),
                  lines_with_format_marks=sum(any(category(c)=="Cf" for c in s) for s in raw),
                  digit_lines=sum(any(c.isdecimal() for c in s) for s in raw))
    for name, lines in (("nfc", raw), ("hn", normalized)):
        clusters = [seg(s) for s in lines]
        check(all("".join(g) == s for g, s in zip(clusters, lines)), "Cluster round trip failed")
        report[name] = dict(reuse=reuse(rows, lines, split),
                            points=analyze(lines, split, natural, buckets),
                            clusters=analyze(clusters, split, natural, buckets))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    print(json.dumps(audit(parser.parse_args().training), sort_keys=True, allow_nan=False))
