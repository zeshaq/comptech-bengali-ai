"""BPS2025 short numeric development fields. Keep references on the scoring machine."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import sys

from gcer import norm
from score_ocr_lines import bench

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))
import bps_integrity as bps

SHEETS = frozenset(range(1, 402, 10))
DIGITS = "০১২৩৪৫৬৭৮৯"
SINGLE = tuple(DIGITS * 4 + "৬")
MULTI = (("০১৮", "০২৩", "০৪৯", "০৬৫", "০৭৪") * 4 + ("১০৮", "২৩০", "৪০৯", "৬৫০", "৭০৪") * 2
         + ("১৩৯", "২৮৬", "৩৫৭") * 3 + ("৯৫২",) * 2)
VIEWS = ("normal", "faint", "small", "blank")
RAW = "328e437f312bb4f6579e620d99fe3187c554dbbc1376f91ef724597869807610"
MANIFEST = "7ff02a6ff3e0f64bf652a2cd493744e450009bfcd6063a109eea10d3640814c0"
REFERENCES = "ec6010bc1f6b91099d7c7ce520b333bd73f7e244867644ccb57dec26c0ba9e5b"


def sources(data):
    """Read only the development digit JPEGs, pooling the publisher's three folders."""
    import cv2
    import numpy as np
    from v2.build_bps_lines import glyph

    cv2.setNumThreads(1)
    root = data / "BPS2025/Raw data"
    files, hashes = {}, {}
    for path in sorted(root.glob("*/5[0-9]/img*")):
        m = re.fullmatch(r"img([0-9]+)_cropped_([0-9]+)\.jpg", path.name)
        if not m or int(m[1]) not in SHEETS:
            continue
        sheet, cls = int(m[1]), int(path.parent.name)
        if (sheet in bps.SHEETS or sheet % 5 == 0 or int(m[2]) != cls + 1 or (sheet, cls) in files
                or path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(root.resolve())):
            raise ValueError("Unexpected BPS development source")
        files[sheet, cls] = path
        hashes[sheet, cls] = sha256(path.read_bytes()).hexdigest()
    inventory = sorted((w, c, h) for (w, c), h in hashes.items())
    if len(set(hashes.values())) != 408 or sha256(json.dumps(inventory).encode()).hexdigest() != RAW:
        raise ValueError("Changed BPS digit source inventory")
    masks = defaultdict(dict)
    for key, path in files.items():
        alpha = glyph(str(path))
        if alpha is not None and cv2.connectedComponents((alpha > 0).astype(np.uint8))[0] == 2:
            sheet, cls = key
            masks[sheet][bps.CH[cls]] = (np.rint(255 * alpha).astype(np.uint8), hashes[key])
    if set(masks) != SHEETS or sum(map(len, masks.values())) != 378:
        raise ValueError("Changed source masks")
    return masks


def previous(data):
    """Only use prior BPS development labels to prevent reusing sheet/string combinations."""
    rows = bps.load_rendered(data / "train/bps_lines/manifest.jsonl")
    prior, n = defaultdict(set), 0
    for row in rows:
        sheet = int(row["writer"])
        if sheet % 10 == 1:
            prior[sheet].update(row["ref"].split())
            n += 1
    if n != 401 or set(prior) != SHEETS:
        raise ValueError("Changed BPS development split")
    return prior


def assign(labels, eligible):
    """Match every planned occurrence to a different eligible sheet, reassigning as needed."""
    rng = random.Random(220721)
    options = []
    for label in labels:
        available = [w for w in sorted(SHEETS) if eligible(w, label)]
        rng.shuffle(available)
        options.append(available)
    chosen = {}

    def place(i, seen):
        for w in options[i]:
            if w not in seen:
                seen.add(w)
                if w not in chosen or place(chosen[w], seen):
                    chosen[w] = i
                    return True
        return False

    if not all(place(i, set()) for i in sorted(range(len(labels)), key=lambda i: len(options[i]))):
        raise ValueError("Incomplete field assignment")
    return {w: labels[i] for w, i in chosen.items()}


def plan(masks, prior):
    multi = assign(MULTI, lambda w, s: set(s) <= masks[w].keys() and not any(s in t for t in prior[w]))
    single = assign(SINGLE, lambda w, s: s in masks[w] and s not in prior[w] and s not in multi[w])
    return [(w, s) for w in sorted(SHEETS) for s in (single[w], multi[w])]


def views(masks, index):
    import cv2
    import numpy as np

    rng = np.random.default_rng(900100 + index)
    h, w = int(rng.integers(104, 139)), int(rng.integers(321, 403))
    tone = rng.integers(229, 248) + np.linspace(-4, 4, w)
    paper = np.clip(tone + rng.normal(0, 1.8, (h, w)), 0, 255).astype(np.uint8)
    if index % 3 == 1:
        cv2.rectangle(paper, (9, 8), (w - 10, h - 9), 147, 1)
    if index % 3 == 2:
        cv2.line(paper, (8, h - 14), (w - 9, h - 14), 124, 2)
    dx, dy = int(rng.integers(-17, 18)), int(rng.integers(-4, 5))

    def stamp(height):
        shapes = [(max(1, round(m.shape[1] * height / m.shape[0])), height) for m in masks]
        gap = max(2, height // 9)
        total = sum(width for width, _ in shapes) + gap * (len(shapes) - 1)
        x, y = (w - total) // 2 + dx, (h - height) // 2 + dy
        if min(x, w - x - total, y, h - y - height) < 18:
            raise ValueError("Writing too close to field boundary")
        image = paper.copy()
        for mask, shape in zip(masks, shapes, strict=True):
            alpha = cv2.resize(mask, shape, interpolation=cv2.INTER_AREA).astype(np.int32)
            area = image[y:y + height, x:x + shape[0]]
            area[:] = area - ((area.astype(np.int32) - 14) * alpha + 127) // 255
            x += shape[0] + gap
        return image

    normal = stamp(44)
    delta = paper.astype(np.int16) - normal
    faint = paper - np.where(delta > 0, np.maximum(1, (delta + 2) // 5), 0)
    return dict(normal=normal, faint=faint.astype(np.uint8), small=stamp(17), blank=paper)


def build(data):
    import cv2

    masks = sources(data)
    groups = plan(masks, previous(data))
    random.Random(780391).shuffle(groups)
    cases = []
    for index, (sheet, text) in enumerate(groups):
        kind = "isolated" if len(text) == 1 else "leading" if text[0] == "০" else "ordinary"
        parts, hashes = zip(*(masks[sheet][d] for d in text))
        for view, image in views(parts, index).items():
            ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not ok:
                raise ValueError("PNG encoding failed")
            key = sha256(encoded).hexdigest()
            item = dict(id=key, img=key + ".png", image_sha256=key)
            ref = dict(id=key, sheet=sheet, kind=kind, view=view,
                       ref="" if view == "blank" else text, sources=[] if view == "blank" else hashes)
            cases.append((item, encoded.tobytes(), ref))
    random.Random(519171).shuffle(cases)
    files = {item["img"]: raw for item, raw, _ in cases}
    if len(files) != 328:
        raise ValueError("Missing or duplicated field")
    files["manifest.jsonl"] = "".join(json.dumps(r) + "\n" for r, _, _ in cases).encode()
    labels = (json.dumps([r for _, _, r in cases], ensure_ascii=False) + "\n").encode()
    return files, labels


def check(manifest, labels):
    if sha256(manifest).hexdigest() != MANIFEST or sha256(labels).hexdigest() != REFERENCES:
        raise ValueError("Unexpected BPS fields manifest or references")


def prepare(data, root):
    if any((d / ".git").exists() for d in (root.resolve(), *root.resolve().parents)):
        raise ValueError("Keep development fields outside Git")
    files, labels = build(data)
    check(files["manifest.jsonl"], labels)
    root.mkdir(mode=0o700)
    inputs = root / "inputs"
    inputs.mkdir(mode=0o700)

    def write(path, raw):
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(raw)

    write(root / "refs.json", labels)
    for name, raw in files.items():
        write(inputs / name, raw)


def load(root):
    """Validate private labels and all anonymous files before joining predictions."""
    folder = Path(root) / "inputs"
    path = Path(root) / "refs.json"
    if path.is_symlink() or folder.is_symlink() or any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError("Expected local regular files")
    labels = path.read_bytes()
    check((folder / "manifest.jsonl").read_bytes(), labels)
    items, refs = bench.load_records(folder), json.loads(labels)
    if ({p.name for p in folder.iterdir()} != {"manifest.jsonl", *(r["img"] for r in items)}
            or any(r["id"] != m["id"] or m["image_sha256"] != m["id"]
                   for r, m in zip(refs, items, strict=True))):
        raise ValueError("Changed image inventory or reference order")
    return items, refs


def measure(ref, row):
    text, target = norm(row["hyp"]), ref["ref"]
    capped = row["truncated"]
    counts = Counter(n=1, exact=int(not capped and text == target), empty=int(not text), caps=int(capped))
    digits = "".join(c for c in text if c.isdecimal())
    if not target:
        counts.update(nonempty=int(bool(text)), invented_digits=int(bool(digits)),
                      eos_only=int(not row["raw_hyp"] and row["tokens"] == 1))
        return counts
    values = "".join(DIGITS[int(c)] for c in digits)
    counts.update(digits_exact=int(not capped and digits == target),
                  digits_value=int(not capped and values == target),
                  other_script=int(any(d not in DIGITS for d in digits)),
                  script_only=int(not capped and text == digits and values == target and text != target))
    if ref["kind"] == "leading":
        counts["dropped_prefix"] = int(not capped and values == target[1:])
    return counts


def scopes(kind):
    return ("all", kind) if kind == "isolated" else ("all", "multi", kind)


def tally(refs, rows):
    groups = defaultdict(dict)
    totals = defaultdict(lambda: defaultdict(Counter))
    for ref, row in zip(refs, rows, strict=True):
        if (row["id"] != ref["id"] or row["image_sha256"] != ref["id"]
                or row["hyp"] != row["raw_hyp"].strip() or type(row["truncated"]) is not bool
                or type(row["tokens"]) is not int or not 1 <= row["tokens"] <= 256
                or row["truncated"] and row["tokens"] != 256):
            raise ValueError("Changed prediction, counter or order")
        counts = measure(ref, row)
        groups[ref["sheet"], ref["kind"]][ref["view"]] = counts
        for key in scopes(ref["kind"]):
            totals[key][ref["view"]].update(counts)
            if ref["view"] != "blank":
                totals[key]["positive"].update(counts)
    outcomes = {}
    for group, items in groups.items():
        flags = {view: value["exact"] for view, value in items.items()}
        complete = int(all(flags.values()))
        for key in scopes(group[1]):
            totals[key]["groups"].update(n=1, all_four=complete)
            for view in ("faint", "small"):
                totals[key]["groups"][view + "_lost"] += int(flags["normal"] and not flags[view])
                totals[key]["groups"][view + "_omitted"] += int(flags["normal"] and items[view]["empty"])
        outcomes[group] = {**{k: [v] for k, v in flags.items()}, "all_four": [complete],
                           "positive": [flags[v] for v in VIEWS[:3]],
                           "digits_exact": [items[v]["digits_exact"] for v in VIEWS[:3]],
                           "digits_value": [items[v]["digits_value"] for v in VIEWS[:3]]}
    return totals, outcomes


def effect(pairs):
    """Candidate minus control, jointly resampling complete sheets with replacement."""
    groups = defaultdict(Counter)
    total = Counter()
    for sheet, a, b in pairs:
        total.update(n=1, control=a, candidate=b, gained=int(b > a), lost=int(b < a))
        groups[sheet].update(n=1, delta=b - a)
    pool = [groups[w] for w in sorted(groups)]
    rng = random.Random(7289)
    draws = []
    for _ in range(2000):
        sample = rng.choices(pool, k=len(pool))
        draws.append(100 * sum(x["delta"] for x in sample) / sum(x["n"] for x in sample))
    draws.sort()
    return dict(total, improved_sheets=sum(x["delta"] > 0 for x in pool),
                tied_sheets=sum(x["delta"] == 0 for x in pool), worse_sheets=sum(x["delta"] < 0 for x in pool),
                delta_pp=round(100 * (total["candidate"] - total["control"]) / total["n"], 3),
                interval95_pp=[round(draws[50], 3), round(draws[-51], 3)])


def score(refs, rows, baseline=None):
    """Pure aggregate scoring after the caller has checked model weights and inference settings."""
    if sha256((json.dumps(refs, ensure_ascii=False) + "\n").encode()).hexdigest() != REFERENCES:
        raise ValueError("Changed private references")
    counts, current = tally(refs, rows)
    if baseline is None:
        return dict(counts=counts)
    _, old = tally(refs, baseline)
    pairs = defaultdict(lambda: defaultdict(list))
    for group, labels in current.items():
        for key in scopes(group[1]):
            for metric, flags in labels.items():
                aligned = zip(old[group][metric], flags, strict=True)
                pairs[key][metric].extend((group[0], a, b) for a, b in aligned)
    paired = {k: {m: effect(v) for m, v in metrics.items()} for k, metrics in pairs.items()}
    return dict(counts=counts, paired=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--prepare", type=Path, metavar="DATA_ROOT", help="Build a fresh private stage")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.stage)
    records, labels = load(args.stage)
    print(json.dumps(dict(n=len(records), sheets=len({r["sheet"] for r in labels}),
                          manifest=MANIFEST, refs=REFERENCES)))
