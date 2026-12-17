"""Build or replay study 78's private development-only spacing panel.

All prior data reads are pinned opaque digest lists. New labels and ink
inventories stay local. Only inputs/ is an anonymous image collection.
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
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import print_spacing59 as old
import type63_fields as fields

k, t, check, ink = old.k, old.t, old.check, old.ink
VERSION = "receipt-panel-78.1"
GUARD = "9174b49ab0daee5c67d1afeba90783f743cfdb714a8d51fc1b0bd664a344792e"
PLAN = "530963964346afbbbbad2aa42012de8ce5beb57cad6604248417ab575c5da3b6"
SPLIT = "dev"
BAND = k.BANDS[SPLIT]
PAPER = ("strong", "faint", "noise", "rule")
SIZES = (23, 29, 35, 41)


def history(lab):
    """Ensure the inherited and added lists, names and contents all match their pins."""
    pool = k.guards(lab)
    # Pre-59 lexical eligibility is preserved for reusable ordinary terms.
    bank = k.decks(SPLIT, pool, Random(VERSION+"/lexicon"))
    names = [f"{folder}/{kind}.sha256"
             for folder in ("type63-train", "type63b-train", "type63-dev")
             for kind in fields.inventory()]
    names.append("track52-dev-aliases.sha256")  # Affected *groups*, not decimal literals.
    check(all(not (lab/n).is_symlink() and (lab/n).is_file() for n in names), "Missing opaque list")
    extra = {**fields.EXTRA, **{n: ink.digest(lab/n) for n in names}}
    pins = {**k.PINS, **extra}
    check(len(pins) == 98 and k.key(t.render.encode(pins)) == GUARD, "Changed exclusion roster")
    for name, pin in extra.items():
        blocked, _ = t.sy.exclusions([lab/name], pin)
        kind = "groups" if "/" not in name else Path(name).stem
        pool[kind].update(blocked)
    return pool, bank, pins


def vocabulary(pool, bank):
    """Exempt only the reusable headings, modifiers and items. Compounds stay fresh."""
    words, families = set(), set()
    for (role, _), entries in bank.items():
        if role in k.BANK:
            for term in entries:
                forms = (term, term+":") if role == "heading" else (term,)
                for word in forms:
                    check(not k.digits(word), "Unexpected number in ordinary vocabulary")
                    words.update(k.key(v) for v in t.cw.variants(word))
                    families.add(t.spacing.family(word))
    draw = dict(pool, words=pool["words"]-words, families=pool["families"]-families,
                values=pool["values"] | pool["aliases"])
    for (role, lang), entries in bank.items():
        if role == "compound":
            entries = [x for x in entries if t.allowed(x, pool, BAND)
                       and t.spacing.family(x) not in families]
            check(len({t.spacing.family(x) for x in entries}) == len(entries) >= 384,
                  "Insufficient unique compound families")
        else:
            entries = [x for x in entries if t.allowed(x, draw, BAND)
                       and (role != "heading" or t.allowed(x+":", draw, BAND))]
            check(len(entries) >= 3, "Ordinary vocabulary exhausted")
        bank[role, lang] = entries
    return draw, words, families


def digest_pixels(pixels):
    """Identical to the #59 dimensioned uint8 grayscale byte convention."""
    h, w = pixels.shape
    return sha256(f"{w}x{h}\0".encode()+pixels.tobytes()).hexdigest()


def dimensions(base, available, pool):
    """Keep the first size whose ruled/plain empty control is fresh."""
    while available:
        size = available.pop()
        bg, _ = old.canvas(dict(base, dimensions=size), "negative")
        if (digest_pixels(np.asarray(bg)) not in pool["pixels"] and
                old.previous.png(bg)[0]["id"] not in pool["images"]):
            return size
    raise ValueError("No fresh control raster")


def plan(pool, bank):
    """Fresh factorial roster with #59's language, amount and code assignments."""
    draw, ordinary_words, ordinary_families = vocabulary(pool, bank)
    rng = Random(VERSION+"/sources")
    grid = list(product(range(4), repeat=4))
    rng.shuffle(grid)
    factors = {}
    for kind in (*k.KINDS, "target"):
        factors[kind] = list(product(range(2), repeat=4))*16
        rng.shuffle(factors[kind])
    dims = list(product(range(1952, 2049), range(108, 123)))
    rng.shuffle(dims)
    available = len(dims)
    rows, used, compounds = [], k.inventories(), set()
    for i, (face, size, paper, script) in enumerate(grid):
        group = k.key(f"{VERSION}/group/{i}")
        check(group not in pool["groups"], "Historical group collision")
        base = dict(group=group, face=t.cw.FACES[face], size=SIZES[size], paper=PAPER[paper],
                    ruled=bool((size ^ paper ^ (face >> 1)) & 1))
        lines = [k.phrase(kind, factors[kind].pop(), SPLIT, draw, used, bank, rng)
                 for kind in (*k.KINDS, "target")]
        target = lines[-1]
        leading = bool((face ^ size ^ script ^ paper) & 1)
        mirror = not leading and size == paper
        pair = k.draw_number(rng, BAND, used["values"], draw, "code", t.SCRIPTS[script], leading, mirror)
        target.update(slot=rng.randrange(len(target["tokens"])+1), pair=pair, script=t.SCRIPTS[script])
        k.reserve(target, SPLIT, draw, used)
        for line in lines:
            for token, role in zip(line["tokens"], line["roles"], strict=True):
                if role == "compound":
                    family = t.spacing.family(token)
                    check(t.allowed(token, pool, BAND) and family not in compounds | ordinary_families,
                          "Repeated compound")
                    compounds.add(family)
        order = [*k.KINDS, "target", "negative"]
        rng.shuffle(order)
        rows.append(dict(base, lines=lines, order=order, dimensions=dimensions(base, dims, pool)))
    check(len(used["labels"]) == 1536 and len(compounds) == 768 and
          len({r["group"] for r in rows}) == 256, "Incomplete panel")
    check(not (used["aliases"] | used["values"]) & draw["values"]
          and not used["labels"] & pool["labels"]
          and not (used["words"]-ordinary_words) & (pool["words"] | pool["labels"])
          and not (used["families"]-ordinary_families) & pool["families"], "Source overlap")
    stats = dict(dimension_rejections=available-len(dims)-len(rows), compound_families=len(compounds),
                 ordinary_families=len(used["families"] & ordinary_families),
                 ordinary_reused=len(used["families"] & pool["families"]))
    return rows, used, stats


def ink_keys(bg, pixels):
    """Source-side binary ink support, with and without empty columns. Skip controls."""
    check(pixels.ndim == 2 and pixels.dtype == bg.dtype == np.uint8 and pixels.shape == bg.shape
          and np.all(pixels <= bg), "Unexpected paper or altered ink")
    mask = (pixels != bg).astype(np.uint8)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if not rows.size:
        return None
    strip = mask[rows[0]:rows[-1]+1]
    return digest_pixels(strip[:, cols[0]:cols[-1]+1]), digest_pixels(strip[:, cols])


def aligned(root, files):
    """Join anonymous inputs to local metadata after checking identities."""
    items = ink.manifest(root/"inputs", files["inputs/manifest.jsonl"])
    records = (root/"manifest.jsonl").read_bytes().splitlines()
    check(len(records) == 5376 and [i["id"] for i in items] == sorted(i["id"] for i in items),
          "Unexpected count or anonymous order")
    for i, (raw, item) in enumerate(zip(records, items, strict=True)):
        ref = json.loads(raw)
        check({name: ref[name] for name in ink.KEYS} == item, "Changed reference alignment")
        yield i, ref, item


def characterize(root, files, used, pool):
    """Count blind gaps only after freezing all bands. Never screen on detector output."""
    check(not used["images"] & pool["images"] and not used["pixels"] & pool["pixels"],
          "Previously rendered image or grayscale raster")
    support, compact, counts = set(), {}, Counter()
    gaps, max_gaps = Counter(), 0
    for _, ref, item in aligned(root, files):
        pixels = ink.load_image(root/"inputs", item)
        line = old.robust_ink.RobustLine.observe(pixels)
        gaps[ref["kind"]] += len(line.gaps)
        max_gaps = max(max_gaps, len(line.gaps))
        counts["positive_empty"] += int(not ref["blank"] and not line.extent)
        counts["negative_signal"] += int(ref["blank"] and bool(line.extent))
        cfg = dict(ref, dimensions=pixels.shape[::-1], ruled=ref["paper"] == "rule")
        bg, _ = old.canvas(cfg, ref["kind"])
        pair = ink_keys(np.asarray(bg), pixels)
        check((pair is None) == ref["blank"], "Wrong control ink")
        if pair:
            full, stripped = pair
            owner = (ref["group"], ref["kind"])
            check(full not in support and compact.setdefault(owner, stripped) == stripped,
                  "Repeated raster or changed glyph ink")
            support.add(full)
    check(len(support) == 5120 and len(set(compact.values())) == len(compact) == 1280,
          "Repeated underlying glyphs across source lines")
    used.update(ink=support, compact_ink=set(compact.values()))
    return dict(gaps=sum(gaps.values()), max_gaps=max_gaps, by_kind=dict(gaps), **counts)


def exposure(lab, used):
    """Report all seven #59 comparisons, even for the allowed lexical overlaps."""
    overlap = {}
    for split in ("train", "dev"):
        overlap[split] = {}
        for kind in k.inventories():
            name = f"spacing59-{split}/{kind}.sha256"
            values, _ = t.sy.exclusions([lab/name], fields.EXTRA[name])
            hits = len(values & used[kind])
            check(not hits or (split == "dev" and kind in ("families", "words")),
                  "Historical spacing exposure")
            overlap[split][kind] = hits
    return overlap


def scripts():
    modules = (old, fields, k, k.prior, k.prior.fields, t, t.cw, t.spacing, t.render, t.sy,
               t.vocab, t.boundary, old.previous, old.previous.cr, ink, old.training, old.robust_ink)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {p.name: ink.digest(p) for p in paths}


def stage(lab, out, verify=False):
    """Create in a new private root or re-render in memory against every existing byte."""
    lab, out = Path(lab), Path(out)
    check(features.check("raqm") and len(old.previous.cr.FONTS) == 8 and
          all(ink.digest(p) == h for p, h in old.previous.cr.FONTS.values()), "Changed fonts or RAQM")
    pool, bank, pins = history(lab)
    rows, used, coverage = plan(pool, bank)
    source = t.encoded(rows)
    check(sha256(source).hexdigest() == PLAN, "Changed source plan")
    store = old.Storage(out, "inputs", verify)
    store.save("sources.jsonl", source)
    stats, files = old.dev(store, rows, pool, used)
    files["sources.jsonl"] = PLAN
    check(stats["words"] == 21504 and stats["placed_words"] == 86016, "Unexpected word counts")
    stats.update(characterize(out, files, used, pool))
    opaque = {}
    for kind, values in used.items():
        name = kind+".sha256"
        files[name] = opaque[kind] = store.save(name, "".join(v+"\n" for v in sorted(values)).encode())
    files["inventories.json"] = store.save("inventories.json",
        t.encoded([dict(split=SPLIT, plan=PLAN, pins=opaque)]))
    receipt = dict(version=VERSION, split=SPLIT, plan=PLAN, counts=k.totals(rows), coverage=coverage,
                   scripts=scripts(), guard=GUARD, exclusions=pins, overlap59=exposure(lab, used),
                   keys={k: len(v) for k, v in used.items()}, files=files, **stats,
                   python=sys.version.split()[0], numpy=np.__version__, pillow=t.render.pillow_version,
                   fonts={p.name: h for p, h in old.previous.cr.FONTS.values()},
                   raqm=features.version("raqm"), freetype=features.version("freetype2"),
                   harfbuzz=old.shaper(t.cw.FACES[0]).hb.VERSION_STRING)
    pin = store.save("summary.json", t.encoded([receipt]))
    store.finish()
    check({p.name for p in out.iterdir()} == {"inputs", "summary.json", *(n for n in files if "/" not in n)},
          "Unexpected local artifact")
    return dict(receipt=pin, inventories=files["inventories.json"], **stats)


def private(path, directory=False):
    check(not path.is_symlink() and (path.is_dir() if directory else path.is_file())
          and path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077,
          "Expected owner-only storage")


def load(root, pin):
    """Validate an externally pinned #78 pack. Return the #59 group and page API."""
    root = Path(root)
    private(root, True)
    private(root/"inputs", True)
    path = root/"summary.json"
    private(path)
    check(ink.digest(path) == pin, "Wrong panel pin")
    info = json.loads(path.read_bytes())
    files = info["files"]
    names = {"manifest.jsonl", "sources.jsonl", "pages.jsonl", "inputs/manifest.jsonl",
             "inventories.json", "ink.sha256", "compact_ink.sha256", *(n+".sha256" for n in k.inventories())}
    check(info["version"] == VERSION and info["split"] == SPLIT and files.keys() == names
          and info["scripts"] == scripts() and info["guard"] == GUARD == k.key(t.render.encode(info["exclusions"]))
          and info["plan"] == PLAN == files["sources.jsonl"]
          and info["inputs_sha256"] == files["inputs/manifest.jsonl"]
          and info["manifest_sha256"] == files["manifest.jsonl"], "Wrong development protocol")
    check({p.name for p in root.iterdir()} == {"inputs", "summary.json", *(n for n in names if "/" not in n)},
          "Unexpected local artifact")
    for name, digest in files.items():
        private(root/name)
        check(ink.digest(root/name) == digest, "Changed local evidence")
    groups, pages = defaultdict(list), defaultdict(list)
    for i, ref, item in aligned(root, files):
        private(root/"inputs"/item["img"])
        ink.load_image(root/"inputs", item)
        groups[ref["group"]].append((i, ref, item))
    for line in (root/"pages.jsonl").read_bytes().splitlines():
        page = json.loads(line)
        pages[page["group"]].append(page)
    expected = {*product(k.KINDS, k.VIEWS), *product(("target",), k.CODES), ("negative", "negative")}
    check(groups.keys() == pages.keys() and len(groups) == 256, "Unexpected source groups")
    for group, entries in groups.items():
        check(len(entries) == 21 and {(r["kind"], r["view"]) for _, r, _ in entries} == expected
              and [(p["spacing"], p["view"]) for p in pages[group]] == list(product(k.VIEWS, k.CODES)),
              "Unexpected source pairing")
    return groups, pages


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify", action="store_true")
    print(t.render.encode(stage(**vars(cli.parse_args()))))
