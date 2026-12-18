"""Match the equality pattern of each training number against its frozen distractor."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import distractors as d

r, check = d.r, d.check
VERSION = "hand-distractors-repeat-v1"
PREVIOUS = "9577a8e2b5dd491d72a78a2d29b4339e9ca7f465bee2f02a2192cc18a5f65130"
PINS = {
    "sources.jsonl": d.SOURCES, "masks.jsonl": d.MASKS,
    "train/hashes.json": "81ea7de14c5d2039e2f4a7ef6d961ec81c3b4e34000962732a342038c8491fa0",
    "train/distractors.npy": "26e2fb3a0203a4a650098e5257a643d10b6746a29243f054184860a48c235510",
    "provenance.jsonl": "c1b1993810dde4055b2eb0bd179b742f52c3ebab5d0e5e1b35026a884d83b59e",
    "summary.json": "42e57fab6f777704c43cb80257735955e2fe78538b6423b2393289f5d3fbf741",
}


def equality(seq):
    """Canonical zero-based ordinal of each symbol's first occurrence."""
    first = {}
    return tuple(first.setdefault(k, i) for i, k in enumerate(seq))


def repeat_row(word, originals, bank, frozen, old):
    """Reuse each digit's first mask if it is visible at every occurrence."""
    keys = frozen["glyphs"]
    check(len(set(keys)) == len(keys) == len(word) == len(originals) and set(keys) <= bank.keys(),
          "Invalid original glyph assignment")
    pattern = equality(word)
    if len(set(word)) == len(word):
        return old, frozen, 0
    mapped, fallback = {}, 0
    for first in sorted(set(pattern)):
        indices = [j for j, k in enumerate(pattern) if k == first]
        slot = originals[first].shape
        check(all(originals[j].shape == slot for j in indices), "Inconsistent digit dimensions")
        options = [keys[j] for j in indices]
        options += [k for k in bank if k not in keys and k not in mapped.values()]
        for k in options:
            mask = d.fitted(bank[k], slot)
            if all(d.visible(mask, frozen["boxes"][j], frozen) for j in indices):
                check(k == keys[first] or len(indices) > 1, "Changed singleton")
                fallback += int(k != keys[first])
                mapped[first] = k
                break
        else:
            raise ValueError("No shared visible replacement")
    chosen = [mapped[x] for x in pattern]
    check(equality(chosen) == pattern, "Unmatched symbol equality")
    masks = [d.fitted(bank[k], orig.shape) for k, orig in zip(chosen, originals, strict=True)]
    _, image, layout = r.render(masks, frozen["style"], frozen["positive"])
    check(all(value == frozen[key] for key, value in json.loads(r.encode(layout)).items()
              if key != "min_visible"), "Changed geometry or paper")
    delta = cv2.absdiff(old, image)
    edits = [j for j, k in enumerate(chosen) if k != keys[j]]
    for j in edits:
        x, y, u, v = layout["boxes"][j][1]
        check(delta[y:v, x:u].any(), "Unchanged replacement")
    for j in edits:
        x, y, u, v = layout["boxes"][j][1]
        delta[y-2:v+2, x-2:u+2] = 0
    check(not delta.any(), "Change outside edited footprint")
    return image, dict(frozen, glyphs=chosen, min_visible=layout["min_visible"],
                       sha256=sha256(image).hexdigest()), fallback


def private_tree(root):
    d.private(root)
    d.private(root/"train")
    check(all(not p.is_symlink() and p.stat().st_uid == os.getuid() and not p.stat().st_mode & 0o077
              and (p.is_file() or p == root/"train") for p in root.rglob("*")), "Unexpected private file")


def generate(stage, base, source, order, varied, indices, digits, letters, printed, verify):
    train = stage/"train"
    path = train/"distractors.npy"
    if verify:
        check({p.name for p in stage.iterdir()} == {"train", "provenance.jsonl", "summary.json"}
              and {p.name for p in train.iterdir()} == {"hashes.json", path.name}, "Changed inventory")
        out = np.load(path, mmap_mode="r", allow_pickle=False)
        check(out.shape == source.shape and out.dtype.str == "|u1" and out.flags.c_contiguous, "Changed array")
    else:
        train.mkdir(mode=0o700)
        out = np.lib.format.open_memmap(path, mode="w+", dtype="|u1", shape=source.shape, version=(1, 0))
    prior = {sha256(x).hexdigest() for x in source}
    positives = {sha256(x).hexdigest() for x in varied}
    seen, usage, stats, changes = set(), defaultdict(Counter), Counter(), Counter()
    ledger = stage/"provenance.jsonl"
    with (base/"provenance.jsonl").open("rb") as rows, ledger.open("rb" if verify else "xb") as dst:
        for j, (i, data, plan) in enumerate(zip(indices.tolist(), rows, d.schedule(order), strict=True)):
            f = json.loads(data)
            sheet, word, style = order[i]
            kind, owner = f["kind"], f["source"]
            check(f["index"] == j and f["positive"] == i and (i, kind) == plan and style == f["style"]
                  and f["sha256"] == sha256(source[j]).hexdigest()
                  and (owner == sheet if kind == "hand" else owner in d.FONTS), "Unpaired baseline")
            bank = letters[owner] if kind == "hand" else printed[kind, owner]
            image, row, fallback = repeat_row(word, [digits[sheet][x] for x in word], bank, f, source[j])
            h = row["sha256"]
            repeat = len(set(word)) != len(word)
            check((h in prior) != repeat and h not in seen and h not in positives, "Unexpected image collision")
            seen.add(h)
            usage[kind].update((owner, x) for x in row["glyphs"])
            changes[kind] += int(repeat)
            stats["fallback"] += fallback
            stats["replaced_slots"] += sum(x != y for x, y in zip(row["glyphs"], f["glyphs"], strict=True))
            stats["adjacent"] += int(any(x == y for x, y in zip(word, word[1:])))
            stats["minimum_visible"] = min(stats.get("minimum_visible", 10**6), row["min_visible"])
            if verify:
                check(dst.readline() == r.encode(row) and np.array_equal(out[j], image), "Changed repeat pair")
            else:
                dst.write(r.encode(row))
                out[j] = image
        if verify:
            check(not dst.read(1), "Trailing pair record")
    if not verify:
        out.flush()
    del out
    check(len(seen) == d.N and sum(changes.values()) == 32976 and stats["adjacent"] == 23028,
          "Changed repeat coverage")
    manifest = dict(version=VERSION, n=d.N, sha256={path.name: r.digest(path)}, positives=d.POSITIVE,
                    indices=sha256(indices.tobytes()).hexdigest())
    r.store(train/"hashes.json", r.encode(manifest), verify)
    report = dict(version=VERSION, base=PINS, base_code=PREVIOUS, credit=d.CREDIT, **stats,
                  generator=r.digest(Path(__file__)), train_sha256=r.digest(train/"hashes.json"),
                  unique=len(seen), changed=changes, provenance=r.digest(ledger),
                  support={k: dict(masks=len(v), minimum=min(v.values()), maximum=max(v.values()),
                                   symbols=sum(v.values())) for k, v in usage.items()})
    r.store(stage/"summary.json", r.encode(report), verify)
    return report


def prepare(training, raw, positives, base, destination, verify=False):
    d.private(destination.parent)
    check(not destination.is_symlink() and destination.exists() == verify and
          not any((p/".git").exists() for p in (destination.resolve(), *destination.resolve().parents)),
          "Use a fresh private stage outside Git or verify an existing one")
    if verify:
        private_tree(destination)
    private_tree(base)
    check(all(r.digest(base/f) == pin for f, pin in PINS.items()) and
          r.digest(Path(d.__file__)) == PREVIOUS and r.digest(Path(r.__file__)) == d.RENDER
          and raw.resolve() == raw.absolute(), "Unreviewed original condition")
    source = np.load(base/"train/distractors.npy", mmap_mode="r", allow_pickle=False)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    digits, numeral_sources, _ = r.inventory(raw, training)
    order = r.plan(digits)
    varied, indices = d.load_positive(positives, order)
    letters, _, _ = d.letter_pool(raw, r.hand.writers(training/"manifest.jsonl"), digits, numeral_sources)
    args = base, source, order, varied, indices, digits, letters, d.fonts()
    if verify:
        return generate(destination, *args, True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/"stage"
        stage.mkdir(mode=0o700)
        summary = generate(stage, *args, False)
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
