"""Build paired, training-only typography arrays and opaque exclusion lists."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
import os
from pathlib import Path
from random import Random
from string import ascii_letters
import sys

import numpy as np
from PIL import features

import alpha_train as base
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"eval"))
import type63_fields as panel

check, digest, old = panel.check, panel.ink.digest, panel.old
VERSION = "type63-train-2"
DRAFT = "76006c31b2bc561670c782b466b3cc0082f25d38315829e20a85cfd64fcf2225"
DEV = "36175306e4e73f48d1ac49a5ca0805b18b1c4ce1237c89524ec4d1f3363570b0"
ARMS = ("noto", "diverse")
COUNT = 12288


def guards(lab):
    pool = panel.history(lab)
    include(pool, lab/"type63-dev", DEV, "guard")
    include(pool, lab/"type63-train", DRAFT, "history")
    return pool


def include(pool, dev, pin, field):
    old.private(dev)
    raw = old.read(dev/"summary.json")
    check(sha256(raw).hexdigest() == pin, "Changed exclusion inventories")
    data = old.parse(raw)
    check(data[field] == panel.GUARD and set(data["lists"]) == set(panel.inventory()), "Changed keys")
    for key, h in data["lists"].items():
        group, _ = base.sy.exclusions([dev/(key+".sha256")], h)
        check(len(group) == data["counts" if pin == DEV else "unique"][key], "Truncated inventory")
        pool[key].update(group)


def design():
    """New assignment with independent shuffles, keeping 16 changes per 32 items."""
    rng = Random(VERSION+"/factors")
    alphabet = rng.sample(ascii_letters, 52)
    plans = []
    for script, role, face, size in product(base.SCRIPTS, base.ROLES, base.sy.FONTS, base.render.SIZES):
        indexes = range(len(plans), len(plans)+32)
        letters = [alphabet[i % 52] for i in indexes]
        lengths = [7+i % 5 for i in indexes]
        changed, orientation = [[False, True]*16 for _ in range(2)]
        for deck in (letters, lengths, changed, orientation):
            rng.shuffle(deck)
        leading = rng.sample([i for i, n in enumerate(lengths) if n > 7], 0 if role == "start" else 12)
        repeats = rng.sample([i for i in range(32) if i not in leading], 8)
        for i, n in enumerate(lengths):
            slot = {"start": 0, "interior": rng.randrange(1, n-1), "end": n-1}[role]
            task = base.Task(face, size, script, role, n, slot, letters[i], i in leading, i in repeats,
                             orientation[i] if script in base.SCRIPTS[2:] else script == "bengali",
                             rng.randint(2, n-2) if script == "block" else 0)
            plans.append((task, changed[i]))
    rng.shuffle(plans)
    check(len(plans) == COUNT and sorted(Counter(t.letter for t, _ in plans).values()) == [236]*36+[237]*16,
          "Changed assignment")
    return plans


def propose(task, rng):
    """Draw into the retained digit positions, preserving the requested leading-zero status."""
    seq = list(str(rng.randrange(10**(task.n-1), 10**task.n)))
    first = int(task.index == 0)
    seq[first] = "0" if task.leading else str(rng.randrange(1, 10))
    if task.leading:
        # The letter may occupy the second slot. Constrain the second retained digit.
        seq[1+int(task.index == 1)] = str(rng.randrange(1, 10))
    if task.repeat:
        j = rng.choice([k for k in range(1, task.n-1) if task.index not in (k, k+1)])
        seq[j+1] = seq[j]
    return task.labels("".join(seq))[1]


def faces(task, changed):
    name, _, style = task.face.partition("-")
    weight = style or "Regular"
    latin = {"Sans": "Lato", "Serif": "LiberationSerif"}[name] if changed else "Noto"+name
    bengali = None if task.script == "ascii" else f"Noto{name}Bengali-{weight}"
    return f"{latin}-{weight}", bengali


def render_pair(task, changed, label, index):
    rng = Random(f"{VERSION}/canvas/{index}")
    plans = [faces(task, flag) for flag in (False, True)[:1+changed]]
    shaped = [panel.shape(label, latin, bn, task.size) for latin, bn in plans]
    all_parts = [p for _, parts in shaped for p in parts]
    x0 = rng.randint(10, 26)-min(x for _, x, _ in all_parts)
    baseline = rng.randint(9, 17)-min(y for _, _, y in all_parts)
    width = x0+max(x+mask.width for mask, x, _ in all_parts)+rng.randint(10, 26)
    height = baseline+max(y+mask.height for mask, _, y in all_parts)+rng.randint(9, 17)
    check(width <= 1440 and height <= 108, "Oversized supplement")
    bg, paper = base.render.background((width, height), VERSION, index)
    tone = rng.randint(8, 94)
    meta = dict(x0=x0, baseline=baseline, width=width, height=height, paper=paper, tone=tone)
    repeat = sum(a == b for a, b in zip(label, label[1:]))
    rendered = []
    for (latin, bn), (runs, parts) in zip(plans, shaped, strict=True):
        image = bg.copy()
        for mask, x, y in parts:
            left, top = x0+x, baseline+y
            image.paste(tone, (left, top, left+mask.width, top+mask.height), mask)
        measured = panel.measure(image, bg, label)
        line = panel.ink.Line.observe(np.asarray(image))
        crop, frames = line.word(line.extent)
        check(measured["crop_sha256"] == sha256(crop.tobytes()).hexdigest()
              and measured["frames"] == frames, "Non-reproducible observation")
        if (frames*100+111)//112 < len(label)+repeat:
            raise panel.Redraw("shrink")
        png = BytesIO()
        image.save(png, format="PNG")
        pixels = sha256(f"{width}x{height}\0".encode()+image.tobytes()).hexdigest()
        info = dict(**measured, runs=runs, latin=latin, bengali=bn, pixel_sha256=pixels,
                    image_sha256=sha256(png.getvalue()).hexdigest())
        rendered.append((info, crop))
    return meta, rendered


def accept(task, changed, index, pool, used, rejected):
    rng = Random(f"{VERSION}/digits/{index}")
    for trial in range(1, 10001):
        label = propose(task, rng)
        digits = old.numeric(label)
        check(len(digits)-len(digits.lstrip("0")) == int(task.leading), "Wrong zero prefix")
        if not panel.admissible(label, pool, "train") or not panel.admissible(label, used, "train"):
            continue
        seen = panel.inventory()
        panel.merge(seen, panel.keys(label))
        check(not panel.admissible(label, pool, "dev") and not any(
            vals & pool[k] or vals & used[k] for k, vals in seen.items()),
            "Split overlap")
        try:
            meta, rendered = render_pair(task, changed, label, index)
            for info, _ in rendered:
                for k, name in (("images", "image_sha256"), ("pixels", "pixel_sha256"), ("crops", "crop_sha256")):
                    h = info[name]
                    if h in pool[k] or h in used[k] or h in seen[k]:
                        raise panel.Redraw(k)
                    seen[k].add(h)
        except panel.Redraw as error:
            rejected[str(error)] += 1
            continue
        panel.merge(used, seen)
        row = dict(index=index, task=vars(task), changed=changed, label=label, trial=trial, **meta)
        return row, rendered
    raise ValueError("No suitable training pair")


def export(root, plans, pool):
    seen = panel.inventory()
    counts, rejected = Counter(), Counter()
    stats = {arm: Counter() for arm in ARMS}
    order = sha256()
    arrays = {arm+"."+k: np.zeros((len(plans), *shape), dtype)
              for arm in ARMS for k, (dtype, shape) in base.SCHEMA.items()}
    with (root/"pairs.jsonl").open("xb") as log:
        for index, (task, changed) in enumerate(plans):
            row, rendered = accept(task, changed, index, pool, seen, rejected)
            label = row["label"]
            order.update((panel.key(label)+"\n").encode())
            counts.update(leading=task.leading, forced_repeat=task.repeat, changed=changed,
                          proposals=row["trial"], different_frames=rendered[0][0]["frames"] != rendered[-1][0]["frames"])
            for arm, i in zip(ARMS, (0, -1), strict=True):
                info, crop = rendered[i]
                row[arm] = info
                arrays[arm+".word_images"][index] = crop
                arrays[arm+".targets"][index, :len(label)] = [base.LOOKUP[c] for c in label]
                arrays[arm+".frames"][index] = info["frames"]
                arrays[arm+".sizes"][index] = len(label)
                stats[arm].update([info["latin"]])
                stats[arm].update(above_cap=info["natural_width"] > 248, full_frames=info["frames"] == 64)
            log.write(panel.packed([row]))
    files = {"pairs.jsonl": digest(root/"pairs.jsonl")}
    for k, arr in arrays.items():
        files[k+".npy"] = base.save_array(root/(k+".npy"), arr)
    lists = {k: base.numeral.save(root/(k+".sha256"), old.lines(sorted(vals))) for k, vals in seen.items()}
    check(all(not (v & pool[k]) for k, v in seen.items()), "History overlap")
    return dict(count=len(plans), counts=counts, arms=stats, redraws=rejected, files=files, lists=lists,
                order_sha256=order.hexdigest(), unique={k: len(v) for k, v in seen.items()})


def prepare(lab, root):
    old.private(root.parent)
    check(not root.exists() and not root.is_symlink(), "Require a new destination")
    hb = old.preflight()
    pool = guards(lab)
    root.mkdir(mode=0o700)
    data = export(root, design(), pool)
    check(data["counts"]["changed"] == COUNT//2 and data["counts"]["forced_repeat"] ==
          data["counts"]["leading"] == COUNT//4 and data["unique"]["values"] == 15360
          and all(data["unique"][k] == 18432 for k in ("images", "pixels", "crops")), "Incomplete supplement")
    modules = (base, base.render, base.sy, base.numeral, panel, panel.prior, panel.prior.prior,
               panel.prior.t, old, old.vocabulary, panel.ink)
    sources = [Path(__file__), *(Path(m.__file__) for m in modules)]
    summary = dict(version=VERSION, alphabet=base.ALPHABET, development=DEV, draft=DRAFT, history=panel.GUARD,
                   guards={k: len(v) for k, v in pool.items()}, alias_limit=24,
                   fonts=old.FONTS, notices=old.NOTICES, scripts={p.name: digest(p) for p in sources},
                   python=sys.version.split()[0], numpy=np.__version__, pillow=old.pillow, harfbuzz=hb,
                   raqm=features.version("raqm"), freetype=features.version("freetype2"), **data)
    return base.numeral.save(root/"summary.json", panel.packed([summary]))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("root", type=Path)
    print(prepare(**vars(cli.parse_args())))
