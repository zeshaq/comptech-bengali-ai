"""New alphanumeric development data. Reuse the frozen natural renderer and scoring rules."""
import argparse
import os
from pathlib import Path
from random import Random
import sys

import numpy as np

if __package__:
    from . import alpha2_guards as guards
else:
    import alpha2_guards as guards

old = guards.fields
groups, vectors, paired_vectors, score = old.groups, old.vectors, old.paired_vectors, old.score
VERSION = guards.DEV
check = guards.check


def replace_alias(labels, slots, used, rng):
    """Preserve script per position, all letter choices and any untouched repeated digit."""
    base, final = labels[0], labels[-1]
    script = [c in old.vocabulary.BN_DIGITS for c in base]
    letters = [final[j] for j in slots]
    leading = old.numeric(base).startswith("0")
    repeat = next((i for i in range(1, len(base)-1)
                   if i not in slots and i+1 not in slots and int(base[i]) == int(base[i+1])), None)
    return old.codes(rng, used, script, slots, letters, leading, repeat)


def plan(pool):
    used = {k: set(v) for k, v in pool.items()}
    items = []
    redraw = Random(VERSION+"/redraw")
    retries = 0
    for meta, labels, slots in old.code_groups(Random(VERSION+"/codes"), used):
        for _ in range(128):
            if all(guards.admissible(label, pool) for label in labels):
                items.append((meta, labels, slots))
                break
            labels = replace_alias(labels, slots, used, redraw)
            retries += 1
        else:
            raise ValueError("Exhausted development replacements")
    items.extend(old.latin_groups(Random(VERSION+"/latin"), used))
    Random(VERSION+"/shuffle").shuffle(items)
    for i, (meta, _, _) in enumerate(items):
        meta["group"] = old.key(f"{VERSION}/{i}")
    return items, retries


def validate(refs, pool):
    counts, inventories = old.ledger(refs, pool)
    check(all(guards.admissible(r["label"], pool) for r in refs), "Left-zero alias")
    check(len(inventories["values"]) == 5760, "Changed digit key count")
    return counts, inventories


def prepare(root, lab, train_pin):
    old.private(root.parent)
    check(not root.exists() and not root.is_symlink(), "Expected a fresh private stage")
    hb = old.preflight()
    pool = guards.guard(lab, train_pin)
    design, retries = plan(pool)
    items = [p for group in design for p in old.render_group(*group)]
    Random(VERSION+"/rows").shuffle(items)
    counts, lists = validate([r for r, _, _ in items], pool)
    root.mkdir(mode=0o700)
    inputs = root/"inputs"
    inputs.mkdir(mode=0o700)
    for _, item, data in items:
        old.write(inputs/item["img"], data)
    result = dict(version=VERSION, count=len(items), groups=counts, fonts=old.FONTS, notices=old.NOTICES,
                  python=sys.version.split()[0], pillow=old.pillow, numpy=np.__version__, harfbuzz=hb,
                  raqm=old.features.version("raqm"), freetype=old.features.version("freetype2"),
                  scripts=guards.scripts([__file__]), guards=guards.GUARDS, train_sha256=train_pin,
                  alias_limit=guards.LIMIT, redrawn_groups=retries,
                  manifest_sha256=old.write(root/"manifest.jsonl", old.lines(old.encode(r) for r, _, _ in items)),
                  inputs_sha256=old.write(inputs/"manifest.jsonl", old.lines(old.encode(i) for _, i, _ in items)),
                  lists={k: old.write(root/(k+".sha256"), old.lines(sorted(v))) for k, v in lists.items()})
    return old.write(root/"summary.json", old.lines([old.encode(result)]))


def verify(root, pin, lab, train_pin=None):
    """Check the new immutable receipt, labels, rasters and blind order before paired scoring."""
    old.private(root)
    old.private(root/"inputs")
    cfg = old.parse(old.read(root/"summary.json"))
    check(old.ink.digest(root/"summary.json") == pin and cfg["version"] == VERSION
          and cfg["guards"] == guards.GUARDS and cfg["count"] == 5616 and cfg["alias_limit"] == guards.LIMIT
          and (train_pin is None or cfg["train_sha256"] == train_pin), "Changed field or training receipt")
    expected = {"summary.json", "manifest.jsonl", "inputs", "families.sha256", "images.sha256",
                "labels.sha256", "values.sha256"}
    check({p.name for p in root.iterdir()} == expected and
          old.ink.digest(root/"manifest.jsonl") == cfg["manifest_sha256"], "Unverified ledger")
    refs = list(map(old.parse, old.read(root/"manifest.jsonl").splitlines()))
    counts, lists = validate(refs, guards.guard(lab, cfg["train_sha256"]))
    check(counts == cfg["groups"], "Changed schedule")
    for k, entries in lists.items():
        path = root/(k+".sha256")
        check(old.read(path) == old.lines(sorted(entries)) and old.ink.digest(path) == cfg["lists"][k],
              "Changed exclusion list")
    rasters, crops = set(), set()
    for r, item in zip(refs, old.ink.manifest(root/"inputs", cfg["inputs_sha256"]), strict=True):
        check({k: r[k] for k in old.ink.KEYS} == item, "Changed blind order")
        pixels = old.ink.load_image(root/"inputs", item)
        yy, xx = np.where(pixels < pixels.max())
        check(len(xx) and [xx.min(), yy.min(), xx.max()+1, yy.max()+1] == r["words"][0]["box"]
              and pixels.min() == r["ink"] and 231 <= pixels.max() <= 253, "Bad measured ink")
        line = old.ink.Line.observe(pixels)
        box, = line.regions(line.targets(r["words"]))
        crop, _ = line.word(box)
        rasters.add(old.sha256(pixels.tobytes()).digest())
        crops.add(old.sha256(crop.tobytes()).digest())
    check(len(rasters) == len(crops) == len(refs), "Repeated raster or normalized crop")
    return refs


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--lab", type=Path, required=True)
    p.add_argument("--train-pin", required=True)
    p.add_argument("--verify")
    p.add_argument("--predictions", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    if args.baseline and not args.predictions or args.predictions and not args.verify:
        p.error("Predictions require --verify and a baseline requires predictions")
    if args.verify:
        checked = verify(args.root, args.verify, args.lab, args.train_pin)
        print(old.encode(score(checked, args.predictions, baseline=args.baseline) if args.predictions
                         else dict(verified=args.verify, n=len(checked))))
    else:
        print(prepare(args.root, args.lab, args.train_pin))
