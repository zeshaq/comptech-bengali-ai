"""Training only. Replace one slot of a handwritten field with its paired non-target mask."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import repeat_distractors as repeat

d, r, check = repeat.d, repeat.r, repeat.check
VERSION = "hand-distractors-intruder-v1"


def half(counts, n):
    """Round odd cells jointly to balance length, family and paper totals."""
    styles = range(8)
    kinds = tuple(d.COUNTS)
    sizes = {cell: count//2 for cell, count in counts.items()}
    need = {}
    for s in styles:
        total = sum(counts[k, s] for k in kinds)
        goal = (total + (n+s) % 2)//2
        need[s] = goal - sum(sizes[k, s] for k in kinds)

    def assign(todo):
        if not todo:
            return not any(need.values())
        k = todo[0]
        total = sum(counts[k, s] for s in styles)
        goal = (total + (n+int(k == "symbol")) % 2)//2
        extra = goal - sum(sizes[k, s] for s in styles)
        options = [s for s in styles if counts[k, s] % 2 and need[s]]
        for chosen in combinations(options, extra):
            for s in chosen:
                need[s] -= 1
            if assign(todo[1:]):
                for s in chosen:
                    sizes[k, s] += 1
                return True
            for s in chosen:
                need[s] += 1
        return False

    check(assign(kinds), "Unbalanced split")
    return sizes


def choose(order):
    groups = defaultdict(lambda: defaultdict(list))
    for j, (i, kind) in enumerate(d.schedule(order)):
        _, word, style = order[i]
        if len(word) > 1:
            groups[len(word)][kind, style].append(j)
    positions = {}
    for n, cells in sorted(groups.items()):
        quotas = half({k: len(v) for k, v in cells.items()}, n)
        for (kind, style), items in sorted(cells.items()):
            rng = random.Random(f"{VERSION}/sample/{n}/{kind}/{style}")
            for j in rng.sample(items, quotas[kind, style]):
                positions[j] = rng.randrange(n)
    check(len(positions) == 26976, "Unexpected intrusion count")
    return positions


def replacement(originals, expected, bank, row, index):
    """Copy every original digit mask except the chosen one. Do not composite rendered images."""
    check(len(originals) >= 2 and 0 <= index < len(originals), "Invalid intrusion position")
    altered = list(originals)
    key = row["glyphs"][index]
    altered[index] = d.fitted(bank[key], originals[index].shape)
    _, image, layout = r.render(altered, row["style"], row["positive"])
    check(all(v == row[k] for k, v in json.loads(r.encode(layout)).items() if k != "min_visible"),
          "Changed geometry or paper")
    delta = cv2.absdiff(image, expected)
    x, y, a, b = layout["boxes"][index][1]
    check(delta[y:b, x:a].any(), "Unchanged positive")
    delta[y-2:b+2, x-2:a+2] = 0
    check(not delta.any(), "Changes outside intrusion footprint")
    return image, dict(row, intruder=index, min_visible=layout["min_visible"], sha256=sha256(image).hexdigest())


PREVIOUS = "fa4b82026d4c4c1c556f1f226f1bb3cd271052e31c8d936b5b56072bdf7a4dcf"
PINS = {
    "train/hashes.json": "98a162aa34e9084087022010b9cdf793e07fc51e703f09c396a7e164ed6dd473",
    "train/distractors.npy": "097b1a678cf7c807044e6739a0d5ee244e67b66e2652e2d7aa67f76756671b4f",
    "provenance.jsonl": "a0676118e397eba407e39679a7be510dfc13df7dd9556e95f88ef7969b6a74ea",
    "summary.json": "0b37c3dabc86022083b0bbcee7fe469948cd77a56fe9dc119667afd0c64cb1d2",
}


def fields(base, order, varied, indices, digits, letters, printed):
    selection = choose(order)
    source = np.load(base/"train/distractors.npy", mmap_mode="r", allow_pickle=False)
    prior, positives = ({sha256(x).hexdigest() for x in array} for array in (source, varied))
    with (base/"provenance.jsonl").open("rb") as stream:
        for j, (i, data, plan) in enumerate(zip(indices.tolist(), stream, d.schedule(order), strict=True)):
            row = json.loads(data)
            sheet, word, style = order[i]
            kind, owner = row["kind"], row["source"]
            check(row["index"] == j and row["positive"] == i and (i, kind) == plan and style == row["style"]
                  and row["sha256"] == sha256(source[j]).hexdigest()
                  and repeat.equality(word) == repeat.equality(row["glyphs"])
                  and (owner == sheet if kind == "hand" else owner in d.FONTS), "Mismatched baseline")
            if j not in selection:
                yield source[j], dict(row, intruder=None)
                continue
            originals = [digits[sheet][x] for x in word]
            bank = letters[owner] if kind == "hand" else printed[kind, owner]
            image, new = replacement(originals, varied[i], bank, row, selection[j])
            check(new["sha256"] not in prior and new["sha256"] not in positives, "Repeated intrusion")
            yield image, new


def process(stage, base, order, varied, indices, digits, letters, printed, verify):
    train = stage/"train"
    path = train/"distractors.npy"
    shape = (d.N, r.H, r.W)
    if verify:
        check({p.name for p in stage.iterdir()} == {"train", "provenance.jsonl", "summary.json"}
              and {p.name for p in train.iterdir()} == {"hashes.json", path.name}, "Changed inventory")
        out = np.load(path, mmap_mode="r", allow_pickle=False)
        check(out.shape == shape and out.dtype.str == "|u1" and out.flags.c_contiguous, "Changed array")
    else:
        train.mkdir(mode=0o700)
        out = np.lib.format.open_memmap(path, mode="w+", dtype="|u1", shape=shape, version=(1, 0))
    ledger = stage/"provenance.jsonl"
    cases = fields(base, order, varied, indices, digits, letters, printed)
    kinds, lengths, styles, positions = Counter(), Counter(), Counter(), Counter()
    seen, support, minimum = set(), defaultdict(set), 10**6
    with ledger.open("rb" if verify else "xb") as dst:
        for image, row in cases:
            j, slot = row["index"], row["intruder"]
            seen.add(row["sha256"])
            minimum = min(minimum, row["min_visible"])
            if slot is not None:
                kind = row["kind"]
                kinds[kind] += 1
                styles[row["style"]] += 1
                lengths[len(row["glyphs"])] += 1
                positions[slot] += 1
                support[kind].add((row["source"], row["glyphs"][slot]))
            if verify:
                check(dst.readline() == r.encode(row) and np.array_equal(out[j], image), "Changed intrusion")
            else:
                dst.write(r.encode(row))
                out[j] = image
        if verify:
            check(not dst.read(1), "Trailing intrusion")
    if not verify:
        out.flush()
    del out
    check(len(seen) == d.N and lengths == {2: 4496, 3: 5620, 4: 5620, 5: 5620, 6: 5620}
          and styles == dict.fromkeys(range(8), 3372)
          and kinds == dict(hand=13488, ascii=6744, latin=3372, symbol=3372), "Unexpected distribution")
    manifest = dict(version=VERSION, n=d.N, sha256={path.name: r.digest(path)}, positives=d.POSITIVE,
                    indices=sha256(indices.tobytes()).hexdigest())
    r.store(train/"hashes.json", r.encode(manifest), verify)
    report = dict(version=VERSION, base=PINS, base_code=PREVIOUS, credit=d.CREDIT, minimum_visible=minimum,
                  generator=r.digest(Path(__file__)), train_sha256=r.digest(train/"hashes.json"),
                  unique=len(seen), provenance=r.digest(ledger), changed=kinds, lengths=lengths, styles=styles,
                  positions=positions, intruder_masks={k: len(v) for k, v in support.items()})
    r.store(stage/"summary.json", r.encode(report), verify)
    return report


def prepare(training, raw, positives, base, destination, verify=False):
    d.private(destination.parent)
    check(not destination.is_symlink() and destination.exists() == verify and
          not any((p/".git").exists() for p in (destination.resolve(), *destination.resolve().parents)),
          "Use a fresh private stage outside Git or verify an existing one")
    if verify:
        repeat.private_tree(destination)
    repeat.private_tree(base)
    check(all(r.digest(base/f) == pin for f, pin in PINS.items())
          and r.digest(Path(repeat.__file__)) == PREVIOUS and r.digest(Path(d.__file__)) == repeat.PREVIOUS
          and r.digest(Path(r.__file__)) == d.RENDER and raw.resolve() == raw.absolute(),
          "Changed repeat condition")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    digits, numeral_sources, _ = r.inventory(raw, training)
    order = r.plan(digits)
    varied, indices = d.load_positive(positives, order)
    letters, _, _ = d.letter_pool(raw, r.hand.writers(training/"manifest.jsonl"), digits, numeral_sources)
    args = base, order, varied, indices, digits, letters, d.fonts()
    if verify:
        return process(destination, *args, True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/"stage"
        stage.mkdir(mode=0o700)
        summary = process(stage, *args, False)
        check(not destination.exists() and not destination.is_symlink(), "Destination appeared during render")
        stage.rename(destination)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("training", "raw", "positives", "base", "destination"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    print(json.dumps(prepare(**vars(parser.parse_args())), sort_keys=True))
