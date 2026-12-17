"""Original labelled compact and tracked lines. No model or previous image is read."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
import os
from pathlib import Path
from random import Random
import sys

import numpy as np
from PIL import Image, features

import confidence_render as cr
import ink
import line_training_data as training
import robust_ink
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import print_tracking_keys as t

VERSION = "track52-forms-1"
BAND = range(64)
VIEWS = ("compact-single", "compact-pair", "tracked-single", "tracked-pair")
GROUPS = 2048
DEV = {
    "families": "43a1f70b0aa348717f79e6043d3de234273a998a350d8abba74688eb25dd0680",
    "images": "0d1c3199e031558359c27b18602a89e5f1151c6406e5762a83a308b81acdedcc",
    "labels": "753b5cb21ce9f07130a3a2f2adaf1863cfed66056e6468e7d3dc80b76b22a0ee",
    "values": "75565754ec7dd733e535124b873fa63e6ae8641a67023297518260d3061a441b",
}
check = ink.require


def decks(pool, rng):
    result = {}
    for lang in ("bn", "en"):
        heads = sorted({t.vocab.nfc(w) + ":" for w in t.HEADINGS[lang].split()})
        heads = [w for w in heads if t.allowed(w, pool, BAND)]
        avoid = {t.spacing.family(h) for h in heads}
        names = sorted({t.vocab.nfc(a+b) for a in t.cw.FIRST[lang].split() for b in t.cw.LAST[lang].split()})
        names = [w for w in names if len(w) <= 12 and t.allowed(w, pool, BAND) and t.spacing.family(w) not in avoid]
        check(len(heads) >= 2 and len(names) >= GROUPS, "Insufficient training names")
        rng.shuffle(names)
        result[lang] = (heads, names)
    return result


def draw(rng, pools, used, script, leading, mirror, repeat):
    def fresh(s):
        keys = {t.key(s), t.key(s.lstrip("0") or "0")}
        return (all(int(k[:2], 16) in BAND for k in keys) and keys.isdisjoint(used) and keys.isdisjoint(pools["values"])
                and t.spacing.family(s) not in pools["families"])

    def part(n, zero, double):
        for _ in range(4096):
            raw = "0"*zero + str(rng.randrange(10**(n-zero-1), 10**(n-zero)))
            if double:
                raw = raw[:-1] + raw[-2]
            if fresh(raw):
                return raw
        raise ValueError("Training component pool exhausted")

    first, second = (6 if leading else rng.randint(5, 6)), rng.randint(5, 6)
    for _ in range(8192):
        a = part(first, leading, repeat and not leading)
        b = a if mirror else part(second, False, repeat and leading)
        if (not mirror and int(a) == int(b)) or not fresh(a+b):
            continue
        # Spell the whole sequence once, including across the central gap.
        raw = a+b
        if script == "bengali":
            how = [True]*len(raw)
        elif script == "ascii":
            how = [False]*len(raw)
        elif script == "alternating":
            how = [bool(i % 2) for i in range(len(raw))]
        else:
            check(script == "block", "Unexpected script")
            how = [i < len(a) for i in range(len(raw))]
        if script in ("alternating", "block") and rng.randrange(2):
            how = [not flag for flag in how]
        text = "".join(c.translate(t.cw.TO_BN) if bn else c for bn, c in zip(how, raw, strict=True))
        halves = (text[:len(a)], text[len(a):])
        if all(t.key(v) not in pools["words"] and t.key(v) not in pools["labels"]
               for w in (*halves, text) for v in t.cw.variants(w)):
            return halves
    raise ValueError("No eligible training pair")


def source(grid, pool, used, names, rng):
    face, size, script, template, rep = grid
    leading = rep < 2
    mirror = rep == 3 and rng.randrange(2) == 0
    halves = draw(rng, pool, used, script, leading, mirror, rng.randrange(2) == 0)
    x, y = rng.sample(("bn", "en"), 2)
    a, b = names[x][1].pop(), names[y][1].pop()
    if rng.randrange(2):
        a, b = a.title(), b.title()
    words = ([None, a, b], [a, None, b], [a, b, None],
             [a, rng.choice(names[x][0]), None, b])[template]
    n, middle = sum(map(len, halves)), len(halves[0])-1
    compact = max(2, round(size * rng.uniform(.07, .14)))
    inc = min(n-2, max(2, round(size * rng.uniform(.10, .15))))
    subtract = sorted(rng.sample([i for i in range(n-1) if i != middle], inc))
    return dict(face=face, size=size, script=script, template=template, rep=rep,
                paper=rng.randint(220, 255), pen=rng.randint(10, 85), words=words, pair=list(halves),
                outer=[round(size*rng.uniform(.32, .65)) for _ in words[1:]],
                compact=compact, inc=inc, subtract=subtract)


def spacing(row, tracked, pair):
    a, b = row["pair"]
    middle = len(a)-1
    inc = row["inc"]
    sub = row["subtract"]
    gap = row["compact"] + tracked*inc
    n = len(a+b)-1
    check(len(set(sub)) == len(sub) == inc and middle not in sub and set(sub) <= set(range(n)),
          "Invalid compensation layout")
    widths = [gap + pair*(inc*(j == middle) - (j in sub)) for j in range(n)]
    check(min(widths) > 0 and sum(widths) == gap*n, "Broken spacing budget")
    return widths


@lru_cache(maxsize=2048)
def tile(text, face, size):
    mask, _, top = cr.shape(text, face, size, 0, 0)
    return mask, top


def layout(row, tracked, pair):
    """Within a condition, all pixels outside the code stay in the same place."""
    face, size = row["face"], row["size"]
    lo, hi = row["pair"]
    gap = spacing(row, tracked, pair)
    pos, stamps, names = 8, [], []
    for i, word in enumerate(row["words"]):
        if i:
            pos += row["outer"][i-1]
        if word is not None:
            names.append(word)
            mask, dy = tile(word, face, size)
            stamps.append((mask, pos, dy, len(names)-1))
            pos += mask.width
        else:
            names.append(lo if pair else lo+hi)
            for j, c in enumerate(lo+hi):
                if j:
                    pos += gap[j-1]
                if pair and j == len(lo):
                    names.append(hi)
                mask, dy = tile(c, face, size)
                stamps.append((mask, pos, dy, len(names)-1))
                pos += mask.width
    origin = 8 - min(y for _, _, y, _ in stamps)
    height = origin + max(y+mask.height for mask, _, y, _ in stamps) + 8
    paper = Image.new("L", (pos+8, height), row["paper"])
    boxes = [[paper.width, height, 0, 0] for _ in names]
    glyphs = []
    for mask, x, dy, index in stamps:
        y, u, v = origin+dy, x+mask.width, origin+dy+mask.height
        paper.paste(row["pen"], (x, y, u, v), mask)
        a, b, c, d = boxes[index]
        boxes[index] = [min(a, x), min(b, y), max(c, u), max(d, v)]
        glyphs.append([index, x, y, u, v])
    return paper, names, boxes, glyphs, origin


def observe(row, tracked, pair):
    image, names, boxes, glyphs, baseline = layout(row, tracked, pair)
    line = robust_ink.RobustLine.observe(np.asarray(image))
    flags = line.targets([dict(box=box) for box in boxes])
    check(len(line.gaps) == len(flags) and sum(flags) == len(names)-1, "Training ownership lost")
    out = BytesIO()
    image.save(out, format="PNG")
    proof = dict(label=" ".join(names), dimensions=list(image.size), boxes=boxes, glyphs=glyphs,
                 baseline=baseline, extent=list(line.extent), gaps=line.gaps, flags=flags,
                 png=sha256(out.getvalue()).hexdigest())
    return line, proof


def verify_group(views):
    a, b, c, d = views
    check(a["flags"] == c["flags"] and b["flags"] == d["flags"] and
          len(a["flags"]) == len(b["flags"]) and
          sum(x != y for x, y in zip(a["flags"], b["flags"], strict=True)) == 1 and
          sum(b["flags"]) == sum(a["flags"])+1, "Changed candidate ownership")
    for x, y in ((a, b), (c, d)):
        check(x["dimensions"] == y["dimensions"] and x["extent"] == y["extent"] and
              x["label"].replace(" ", "") == y["label"].replace(" ", ""), "Mismatched pair")
    check(a["dimensions"][0] < c["dimensions"][0] and a["label"] == c["label"] and
          b["label"] == d["label"] and len({v["baseline"] for v in views}) == 1, "Mismatched views")


def one_group(row, pool, seen):
    results = [observe(row, i >= 2, i % 2 == 1) for i in range(4)]
    views = [proof for _, proof in results]
    verify_group(views)
    labels = [view["label"] for view in views[:2]]
    check(all(t.vocab.nfc(s) == s and set(s) <= set(t.vocab.ALPHABET) for s in labels), "Invalid label")
    keys = dict(labels=set(map(t.key, labels)), images={v["png"] for v in views},
                values=t.values(*row["pair"]),
                families={t.spacing.family(w) for s in labels for w in s.split()})
    check(len(keys["images"]) == 4 and len(keys["labels"]) == 2, "Missing alternatives")
    check(all(int(k[:2], 16) in BAND for k in keys["values"]), "Invalid numeric key")
    check(all(t.allowed(w, pool, BAND) for w in row["words"] if w), "Invalid word family")
    for kind, vals in keys.items():
        check(not vals & pool[kind] and (kind == "families" or not vals & seen[kind]),
              "Overlapping " + kind)
    return results, keys


def build(lab, out):
    check(not out.exists() and not out.is_symlink() and
          not any((p / ".git").exists() for p in out.resolve().parents), "Fresh private directory required")
    check(features.check("raqm") and len(cr.FONTS) == 8 and
          all(ink.digest(path) == pin for path, pin in cr.FONTS.values()), "Unexpected fonts")
    pool = t.guards(lab)
    rng = Random(VERSION)
    names = decks(pool, rng)
    grid = list(product(t.cw.FACES, cr.SIZES, t.SCRIPTS, range(4), range(4)))
    check(len(grid) == GROUPS, "Unexpected grid")
    rng.shuffle(grid)
    seen = {k: set() for k in DEV}
    masks, geometry, labels, offsets = [], [], [], [0]
    counts, rejects = Counter(), Counter()
    out.mkdir(mode=0o700)
    with (out/"plan.jsonl").open("x", encoding="utf8") as file:
        for cell in grid:
            for _ in range(20):
                row = source(cell, pool, seen["values"], names, rng)
                try:
                    results, keys = one_group(row, pool, seen)
                    break
                except ValueError as e:
                    if str(e) not in ("Invisible reference word", "Missing whitespace boundary",
                                      "Unowned ink in training field", "Changed candidate ownership"):
                        raise
                    rejects[str(e)] += 1
            else:
                raise ValueError("Too many failed training sources")
            for k, vals in keys.items():
                seen[k].update(vals)
            lo, hi = [v.translate(t.cw.TO_ASCII) for v in row["pair"]]
            counts.update(groups=1, leading=lo.startswith("0"), mirror=lo == hi,
                          repeats=any(a == b for a, b in zip(lo+hi, (lo+hi)[1:])))
            file.write(t.render.encode(dict(source=row, views=[p for _, p in results]))+"\n")
            for line, proof in results:
                for (mask, ratio), geom in zip(line.contexts(), training.geometry(line), strict=True):
                    check(geom[0] == ratio, "Invalid geometry")
                    masks.append(mask)
                    geometry.append(geom)
                labels.extend(proof["flags"])
                offsets.append(len(labels))
                check(len(masks) == len(labels), "Wrong number of gaps")
    for kind, values in seen.items():
        blocked, _ = t.sy.exclusions([lab/"track52-dev"/(kind+".sha256")], DEV[kind])
        check(not values & blocked, "Development key collision")
        (out/(kind+".sha256")).write_text("".join(v+"\n" for v in sorted(values)), encoding="ascii")
    check(len(offsets) == GROUPS*4+1 and len(seen["labels"]) == GROUPS*2, "Incomplete training")
    folder = out/"train"
    folder.mkdir(mode=0o700)
    pins = {}
    for name, values, dtype in (("masks", masks, np.uint8), ("geometry", geometry, np.float32),
                                ("targets", labels, np.uint8), ("offsets", offsets, np.int32)):
        path = folder/(name+".npy")
        np.save(path, np.asarray(values, dtype=dtype), allow_pickle=False)
        pins[path.name] = ink.digest(path)
    receipt = dict(version=VERSION, views=list(VIEWS), counts=dict(counts), rejects=dict(rejects),
                   guards=t.key(t.render.encode(t.PINS)), dev=DEV, script=ink.digest(Path(__file__)),
                   sources={Path(m.__file__).name: ink.digest(Path(m.__file__)) for m in
                            (ink, cr, training, robust_ink, t, t.cw, t.spacing, t.render, t.vocab, t.sy)},
                   pillow=t.render.pillow_version, raqm=features.version("raqm"), numpy=np.__version__,
                   fonts={f"{k[0]}/{k[1]}": p for k, (_, p) in cr.FONTS.items()},
                   gaps=len(labels), positives=sum(labels), longest=int(np.diff(offsets).max()),
                   arrays=pins, local={p.name: ink.digest(p) for p in out.iterdir() if p.is_file()})
    path = folder/"hashes.json"
    path.write_bytes(t.encoded([receipt]))
    print(t.render.encode(dict(counts=dict(counts), rejected=dict(rejects), receipt=ink.digest(path),
                               gaps=len(labels), positives=sum(labels), longest=receipt["longest"])))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.lab, args.out)
