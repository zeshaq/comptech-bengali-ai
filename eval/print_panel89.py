"""Prepare or exactly replay the synthetic printed development panel for study 89.

Previous data access is limited to pinned lists of opaque SHA-256 digests.
The stage is private. Only the anonymous inputs/ directory is suitable for
blind observation. load(root, pin) returns the study 78 group/page interface.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import sys

import numpy as np
from PIL import features

if __package__:
    from . import print_panel78 as prior
else:
    import print_panel78 as prior

old, k, t, check, ink = prior.old, prior.k, prior.t, prior.check, prior.ink
SPLIT, PAPER, SIZES = prior.SPLIT, prior.PAPER, prior.SIZES
VERSION = "receipt-panel-89.1"
GUARD = "e4a2dc5941326d0cd6ed9fc3eaff11d7945d205c2097b8dbbed0e7b9e6acb05f"
PLAN = "979d5f1ca333ebaa8ed205662305b80bcd33349d607afa6458cbf6ac5f664fa7"
BASE = (*k.inventories(), "ink", "compact_ink")
INVENTORY = (*BASE, "groups", "crops")
EXTRA = {"panel78-dev": BASE, "captures83-dev": BASE,
         "amount86-dev": (*BASE, "groups"), "amount86-train": INVENTORY}
SLOTS = (51,51,52,51,51)
LENGTHS = (8,40,80,80,40,8)


def private(path, directory=False):
    prior.private(path, directory)
    check(path.resolve() == path.absolute() and (directory or path.stat().st_nlink == 1),
          "Indirect storage or shared file")


def history(lab):
    """Bind all 137 inventories before drawing from the development namespace."""
    lab = Path(lab)
    private(lab, True)
    pool, bank, pins = prior.history(lab)
    for directory, kinds in EXTRA.items():
        private(lab/directory, True)
        for kind in kinds:
            name = f"{directory}/{kind}.sha256"
            private(lab/name)
            pins[name] = ink.digest(lab/name)
    check(len(pins) == 137 and k.key(t.render.encode(pins)) == GUARD, "Changed historical roster")
    for directory, kinds in EXTRA.items():
        for kind in kinds:
            name = f"{directory}/{kind}.sha256"
            pool[kind].update(t.sy.exclusions([lab/name], pins[name])[0])
    rng = Random(VERSION+"/lexicon")
    for terms in bank.values():
        terms.sort()
        rng.shuffle(terms)
    return pool, bank, pins


def design():
    """Counterbalance ordinary word counts and target position without seeing any text."""
    rng = Random(VERSION+"/design")
    cells = list(product(range(4),repeat=4))
    rng.shuffle(cells)
    # Four optional compounds and one optional stock code. Every mask occurs eight times.
    masks = list(product(range(2),repeat=5))*8
    rng.shuffle(masks)
    decks = defaultdict(list)
    for kind in (*k.KINDS,"target"):
        for bits in product(range(2),repeat=4):
            decks[kind,optional(kind,bits)].extend([bits]*16)
    for deck in decks.values():
        rng.shuffle(deck)
    # Cycle the five positions across script and prefix strata, randomize within each.
    strata = defaultdict(list)
    rows = []
    for cell, mask in zip(cells,masks,strict=True):
        face,size,paper,script = cell
        leading = bool((face ^ size ^ script ^ paper) & 1)
        mirror = not leading and size == paper
        fields = dict(zip(k.KINDS, mask[:4], strict=True))
        fields["mixed"] = (fields["mixed"], mask[4])
        fields["target"] = None
        values = {kind:decks[kind,flag].pop() for kind,flag in fields.items()}
        row = dict(cell=cell, factors=values, leading=leading, mirror=mirror)
        strata[script,leading,mirror].append(row)
        rows.append(row)
    offset = 2
    for key in sorted(strata):
        members = strata[key]
        slots = [(offset+j)%5 for j in range(len(members))]
        offset += len(members)
        rng.shuffle(slots)
        for row,slot in zip(members,slots,strict=True):
            row["slot"] = slot
    check(not any(decks.values()) and len(rows) == 256, "Incomplete design")
    return rows


def optional(kind, bits):
    if kind == "target":
        return None
    return bits[1:3] if kind == "mixed" else bits[1]


def counts(rows):
    """Verify the full factorial and the number of genuine spaces, independently of OCR."""
    totals = k.totals(rows)
    cells, patterns, lengths = Counter(), Counter(), Counter()
    for row in rows:
        *ordinary, target = row["lines"]
        check([r["kind"] for r in ordinary] == list(k.KINDS) and target["kind"] == "target"
              and len(target["tokens"]) == 4 and target["slot"] in range(5), "Changed phrase layout")
        mask = (*("compound" in r["roles"] for r in ordinary), "stock" in ordinary[2]["roles"])
        words = sum(len(r["tokens"]) for r in ordinary)
        check(words == 13+sum(mask), "Changed word count")
        cells[row["face"],row["size"],row["paper"],target["script"]] += 1
        patterns[mask] += 1
        lengths[words] += 1
    check(cells == Counter(product(t.cw.FACES,SIZES,PAPER,t.SCRIPTS))
          and len(patterns) == 32 and set(patterns.values()) == {8}
          and tuple(lengths[n] for n in range(13,19)) == LENGTHS
          and tuple(totals["slot_"+str(i)] for i in range(5)) == SLOTS
          and totals["leading"] == totals["ruled_negatives"] == totals["plain_negatives"] == 128
          and totals["mirrored"] == 32 and totals["compound"] == 768
          and totals["number"] == totals["price"] == totals["stock"] == 128, "Changed panel balance")
    return dict(totals, ordinary_lengths={str(i):lengths[i] for i in range(13,19)})


def plan(pool, bank):
    """Draw complete sources before foreground measurement. Only empty controls may use a reserve canvas."""
    draw, ordinary_words, ordinary_families = prior.vocabulary(pool,bank)
    rng = Random(VERSION+"/sources")
    dims = list(product(range(1952,2049),range(108,123)))
    rng.shuffle(dims)
    available = len(dims)
    rows,used,compounds = [],k.inventories(),set()
    used["groups"] = set()
    for i,entry in enumerate(design()):
        group = k.key(f"{VERSION}/group/{i}")
        check(group not in pool["groups"] and group not in used["groups"], "Repeated source")
        used["groups"].add(group)
        face,size,paper,script = entry["cell"]
        base = dict(group=group,face=t.cw.FACES[face],size=SIZES[size],paper=PAPER[paper],
                    ruled=bool((size ^ paper ^ (face >> 1)) & 1))
        lines = [k.phrase(kind,entry["factors"][kind],SPLIT,draw,used,bank,rng)
                 for kind in (*k.KINDS,"target")]
        pair = k.draw_number(rng,prior.BAND,used["values"],draw,"code",t.SCRIPTS[script],
                             entry["leading"],entry["mirror"])
        lines[-1].update(slot=entry["slot"],pair=pair,script=t.SCRIPTS[script])
        k.reserve(lines[-1],SPLIT,draw,used)
        for line in lines:
            for text,role in zip(line["tokens"],line["roles"],strict=True):
                if role == "compound":
                    key = t.spacing.family(text)
                    check(key not in compounds | ordinary_families and t.allowed(text,pool,prior.BAND),
                          "Repeated compound")
                    compounds.add(key)
        order = [*k.KINDS,"target","negative"]
        rng.shuffle(order)
        rows.append(dict(base,lines=lines,order=order,dimensions=prior.dimensions(base,dims,pool)))
    check(len(used["labels"]) == 1536 and len(compounds) == 768 and len(used["groups"]) == 256,
          "Incomplete source inventory")
    check(not (used["aliases"] | used["values"]) & draw["values"]
          and not used["labels"] & (pool["labels"] | pool["words"])
          and not (used["words"]-ordinary_words) & (pool["words"] | pool["labels"])
          and not (used["families"]-ordinary_families) & pool["families"], "Source overlap")
    coverage = dict(dimension_rejections=available-len(dims)-len(rows),compound_families=len(compounds),
                    ordinary_families=len(used["families"] & ordinary_families),
                    ordinary_reused=len(used["families"] & pool["families"]))
    return rows,used,coverage


def uncut(pixels):
    """Comparable study 86 field bytes if the original estimator found ink in the whole band."""
    line = ink.Line.observe(pixels)
    if not line.extent:
        return None
    crop,_ = line.word(line.extent)
    return sha256(crop.tobytes()).hexdigest()


def characterize(root, files, used, pool):
    stats = prior.characterize(root,files,used,pool)
    check(not used["ink"] & pool["ink"] and not used["compact_ink"] & pool["compact_ink"],
          "Prior ink support")
    used["crops"] = set()
    measured = Counter()
    for _,ref,item in prior.aligned(root,files):
        crop = uncut(ink.load_image(root/"inputs",item))
        if crop is not None:
            used["crops"].add(crop)
            measured["controls" if ref["blank"] else "positive"] += 1
    check(not used["crops"] & pool["crops"], "Prior uncut field bytes")
    return dict(stats,uncut=dict(measured))


def exposure(lab, used, pins):
    report = {}
    for directory,kinds in EXTRA.items():
        values = report[directory] = {}
        for kind in kinds:
            name = f"{directory}/{kind}.sha256"
            past = t.sy.exclusions([lab/name],pins[name])[0]
            hits = values[kind] = len(past & used[kind])
            check(not hits or directory == "panel78-dev" and kind in ("families","words"),
                  "Unexpected overlap with previous sources")
    return report


def scripts():
    return {**prior.scripts(),Path(__file__).name:ink.digest(Path(__file__))}


def stage(lab, out, verify=False):
    """Create a fresh private stage, or re-render and check all files without overwriting."""
    lab,out = Path(lab),Path(out)
    check(out.resolve() == out.absolute(), "Indirect destination")
    check(features.check("raqm") and len(old.previous.cr.FONTS) == 8 and
          all(ink.digest(p) == h for p,h in old.previous.cr.FONTS.values()), "Changed fonts or RAQM")
    pool,bank,pins = history(lab)
    rows,used,coverage = plan(pool,bank)
    totals = counts(rows)
    source = t.encoded(rows)
    check(sha256(source).hexdigest() == PLAN, "Changed source plan")
    store = old.Storage(out,"inputs",verify)
    store.save("sources.jsonl",source)
    stats,files = old.dev(store,rows,pool,used)
    files["sources.jsonl"] = PLAN
    check(stats["words"] == 21504 and stats["placed_words"] == 86016, "Unexpected word counts")
    stats.update(characterize(out,files,used,pool))
    check(used.keys() == set(INVENTORY), "Missing opaque ledgers")
    opaque = {}
    for kind in INVENTORY:
        key = kind+".sha256"
        files[key] = opaque[kind] = store.save(key,"".join(v+"\n" for v in sorted(used[kind])).encode())
    files["inventories.json"] = store.save("inventories.json",
        t.encoded([dict(split=SPLIT,plan=PLAN,pins=opaque)]))
    receipt = dict(version=VERSION,split=SPLIT,plan=PLAN,counts=totals,coverage=coverage,
                   scripts=scripts(),guard=GUARD,exclusions=pins,overlap59=prior.exposure(lab,used),
                   overlap=exposure(lab,used,pins),keys={name:len(v) for name,v in used.items()},files=files,
                   **stats,python=sys.version.split()[0],numpy=np.__version__,pillow=t.render.pillow_version,
                   fonts={p.name:h for p,h in old.previous.cr.FONTS.values()},
                   raqm=features.version("raqm"),freetype=features.version("freetype2"),
                   harfbuzz=old.shaper(t.cw.FACES[0]).hb.VERSION_STRING)
    pin = store.save("summary.json",t.encoded([receipt]))
    store.finish()
    return dict(receipt=pin,inventories=files["inventories.json"],**stats)


def load(root, pin):
    """Authenticate the entire stage against an external receipt before returning group and page links."""
    root = Path(root)
    private(root,True)
    private(root/"inputs",True)
    path = root/"summary.json"
    private(path)
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "Wrong panel pin")
    info = json.loads(raw)
    files = info["files"]
    names = {"manifest.jsonl","sources.jsonl","pages.jsonl","inputs/manifest.jsonl",
             "inventories.json",*(n+".sha256" for n in INVENTORY)}
    check(raw == t.encoded([info]) and info["version"] == VERSION and info["split"] == SPLIT
          and files.keys() == names and info["scripts"] == scripts() and len(info["exclusions"]) == 137
          and info["guard"] == GUARD == k.key(t.render.encode(info["exclusions"]))
          and info["plan"] == PLAN == files["sources.jsonl"]
          and info["inputs_sha256"] == files["inputs/manifest.jsonl"]
          and info["manifest_sha256"] == files["manifest.jsonl"], "Wrong development protocol")
    check({p.name for p in root.iterdir()} == {"inputs","summary.json",*(n for n in names if "/" not in n)},
          "Unexpected local artifact")
    for name,digest in files.items():
        private(root/name)
        check(ink.digest(root/name) == digest, "Changed local evidence")
    sources = list(map(json.loads,(root/"sources.jsonl").read_bytes().splitlines()))
    check(info["counts"] == counts(sources), "Changed coverage")
    groups,pages = defaultdict(list),defaultdict(list)
    for i,ref,item in prior.aligned(root,files):
        private(root/"inputs"/item["img"])
        ink.load_image(root/"inputs",item)
        groups[ref["group"]].append((i,ref,item))
    for line in (root/"pages.jsonl").read_bytes().splitlines():
        page = json.loads(line)
        pages[page["group"]].append(page)
    expected = {*product(k.KINDS,k.VIEWS), *product(("target",),k.CODES), ("negative","negative")}
    check(groups.keys() == pages.keys() == {r["group"] for r in sources} and len(groups) == 256,
          "Unexpected source groups")
    for group,entries in groups.items():
        check(len(entries) == 21 and {(r["kind"],r["view"]) for _,r,_ in entries} == expected
              and [(p["spacing"],p["view"]) for p in pages[group]] == list(product(k.VIEWS,k.CODES)),
              "Unexpected source pairing")
    return groups,pages


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--verify",action="store_true")
    print(t.render.encode(stage(**vars(cli.parse_args()))))
