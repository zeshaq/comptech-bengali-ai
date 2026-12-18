"""Prepare three disjoint synthetic printed panels for study 91.

Only pinned opaque inventories are read from previous experiments. Every
source choice precedes rendering and foreground measurement. Use make()
only during panel preparation. A consumer calls load() on its own split.
Only inputs/ is suitable for blind observation.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
from random import Random
import sys

import numpy as np
from PIL import features

if __package__:
    from . import print_panel89 as previous
else:
    import print_panel89 as previous

prior, old, k, t = previous.prior, previous.old, previous.k, previous.t
check, private, ink, key = previous.check, previous.private, previous.ink, previous.k.key
PAPER, SIZES, INVENTORY = previous.PAPER, previous.SIZES, previous.INVENTORY
VERSION = "receipt-panel-91.1"
GUARD = "9c494ac76ca684bb1e270b8d8a90d6b70efc046a51c7713ee78ff2f84437efae"
REPEATS = {"train": 4, "fit": 2, "dev": 2}
BANDS = {name: t.BANDS[name] for name in REPEATS}
PLANS = {
    "train": "5180e7eb45803673c0ef1676f6772e3a620ea1fdd05898af813b464857a9987d",
    "fit": "3a01e77fb962697c1778e8ec9044f5e3b2ff8cab1280d1e22364df106661ea6e",
    "dev": "adeed0f53b3ef8d5a0e9a68748febe737c4b7a303f99f58e4ef400a93a6bcd91",
}
NEW_SUFFIXES = {
    "bn": """কুঞ্জ কানন কেতন সদন বিপণি বিতান গুদাম ভুবন পসরা সম্ভার ভিলা দুয়ার
             বাগিচা দোকান সমবায় খামার হাটঘর প্রাঙ্গণ""",
    "en": """works supply mart outlet bazaar depot trade traders barn pier
             plaza mills terrace pantry lodge garden forge gallery""",
}
# Only these previous stages may share the original reusable receipt vocabulary.
SHARED = {"train": {"spacing59-train"}, "fit": set(),
          "dev": {"spacing59-dev", "panel78-dev", "panel89-dev"}}
RULES = "rule_only.sha256"


def history(root):
    """Open exactly the 148 authorized hash lists, never old stage metadata."""
    root = Path(root)
    private(root, True)
    names = {*k.PINS, *prior.fields.EXTRA, "track52-dev-aliases.sha256"}
    extra = {**previous.EXTRA, "panel89-dev": INVENTORY}
    for directory in ("type63-train", "type63b-train", "type63-dev"):
        extra[directory] = prior.fields.inventory()
    names.update(f"{folder}/{tag}.sha256" for folder, tags in extra.items() for tag in tags)
    check(len(names) == 148, "Changed exclusion roster")
    pins = {}
    for name in sorted(names):
        path = root/name
        private(path)
        pins[name] = ink.digest(path)
    check(key(t.render.encode(pins)) == GUARD, "Changed historical inventory")
    pool, lists = defaultdict(set), {}
    for name, pin in pins.items():
        tag = Path(name).stem.split("-")[-1]
        if name == "track52-dev-aliases.sha256":
            tag = "groups"
        check(tag in INVENTORY, "Unknown historical key")
        entries = t.sy.exclusions([root/name], pin)[0]
        pool[tag].update(entries)
        lists[name] = tag, entries
    return pool, lists, pins


def lexical(split, pool, lists):
    """Exempt only ordinary terms eligible before study 59 in the same namespace."""
    band = BANDS[split]
    initial = defaultdict(set)
    for name, (tag, hashes) in lists.items():
        if tag in ("words", "families") and Path(name).parent.as_posix() not in SHARED[split]:
            initial[tag].update(hashes)
    initial["labels"] = pool["labels"]
    bank, ordinary = {}, {"words": set(), "families": set()}
    rng = Random(f"{VERSION}/{split}/lexicon")
    for lang, role in product(("bn", "en"), k.BANK):
        tokens = sorted({t.vocab.nfc(w) for w in k.BANK[role][lang].split()})
        deck = []
        for word in tokens:
            forms = (word, word+":") if role == "heading" else (word,)
            if (len(word) <= 14 and set(word) <= set(t.vocab.ALPHABET)
                    and all(t.allowed(w, initial, band) for w in forms)):
                check(not k.digits(word), "Numeric token in ordinary vocabulary")
                deck.append(word)
                ordinary["families"].add(t.spacing.family(word))
                for w in forms:
                    ordinary["words"].update(map(key, t.cw.variants(w)))
        check(len(deck) >= 3, "Insufficient reusable ordinary vocabulary")
        rng.shuffle(deck)
        bank[role, lang] = deck
    draw = dict(pool, values=pool["values"] | pool["aliases"])
    for name in ordinary:
        draw[name] = pool[name] - ordinary[name]
    for lang in ("bn", "en"):
        suffixes = [*t.cw.LAST[lang].split(), *NEW_SUFFIXES[lang].split()]
        candidates = {t.vocab.nfc(a+b) for a, b in product(t.cw.FIRST[lang].split(), suffixes)}
        names = sorted(w for w in candidates if len(w) <= 14 and set(w) <= set(t.vocab.ALPHABET)
                       and t.allowed(w, pool, band) and t.spacing.family(w) not in ordinary["families"])
        check(len({t.spacing.family(w) for w in names}) == len(names) >= 384*REPEATS[split],
              "Insufficient unique compound families")
        rng.shuffle(names)
        bank["compound", lang] = names
    return draw, bank, ordinary


def design(split):
    """Each replicate crosses all 256 cells and all 32 optional-word patterns."""
    rows, strata = [], defaultdict(list)
    for rep in range(REPEATS[split]):
        rng = Random(f"{VERSION}/{split}/{rep}/design")
        cells = list(product(range(4), repeat=4))
        masks = list(product(range(2), repeat=5))*8
        rng.shuffle(cells)
        rng.shuffle(masks)
        decks = defaultdict(list)
        for kind in (*k.KINDS, "target"):
            for bits in product(range(2), repeat=4):
                decks[kind, previous.optional(kind, bits)].extend([bits]*16)
        for deck in decks.values():
            rng.shuffle(deck)
        for i, (cell, bits) in enumerate(zip(cells, masks, strict=True)):
            f, s, p, script = cell
            leading = bool((f ^ s ^ p ^ script) & 1)
            mirror = not leading and s == p
            flags = dict(zip(k.KINDS, bits[:4], strict=True))
            flags.update(mixed=(flags["mixed"], bits[4]), target=None)
            spec = dict(group=key(f"{VERSION}/{split}/{rep}/group/{i}"), cell=cell,
                        factors={kind: decks[kind, flag].pop() for kind, flag in flags.items()},
                        leading=leading, mirror=mirror)
            rows.append(spec)
            strata[script, leading, mirror, rep].append(spec)
        check(not any(decks.values()), "Incomplete factorial")
    # Advance across replicates within each crossed stratum, then between strata.
    rng = Random(f"{VERSION}/{split}/slots")
    start = 2
    for _, members in sorted(strata.items()):
        slots = [(start+i) % 5 for i in range(len(members))]
        rng.shuffle(slots)
        for row, slot in zip(members, slots, strict=True):
            row["slot"] = slot
        start += len(members)
    return rows


def reserve(piece, band, pool, used):
    """Reserve whole phrases, both code halves and their union, including zeroes."""
    added = k.inventories()
    for tokens in k.labels(piece):
        phrase = " ".join(tokens)
        label = key(phrase)
        check(phrase == t.vocab.nfc(phrase) and set(phrase) <= set(t.vocab.ALPHABET)
              and label not in pool["labels"] and label not in pool["words"]
              and label not in used["labels"] and label not in added["labels"], "Repeated or invalid phrase")
        added["labels"].add(label)
        for token in tokens:
            raw = k.digits(token)
            if raw:
                check(k.numeric_ok(token, pool, used["values"], band), "Numeric overlap")
                added["values"].update((key(raw), key(raw.lstrip("0") or "0")))
                added["aliases"].update(map(key, k.aliases(raw)))
            else:
                check(t.allowed(token, pool, band), "Lexical overlap")
            added["words"].update(map(key, t.cw.variants(token)))
            added["families"].add(t.spacing.family(token))
    check(not used["aliases"] & added["aliases"], "Padded decimal overlap")
    for tag, hashes in added.items():
        used[tag].update(hashes)


def phrase(kind, factors, band, pool, used, bank, rng):
    """Use the study 59 phrase templates in all three decimal namespaces."""
    language, compound, numeric, other = factors
    left = kind if kind in ("bn", "en") else ("bn", "en")[language]
    right = ("en" if left == "bn" else "bn") if kind in ("mixed", "target") else left
    number = None
    if kind == "amount" or (kind == "mixed" and numeric):
        role = ("number", "price")[numeric] if kind == "amount" else "stock"
        script = "bengali" if role != "stock" and other else "ascii"
        leading = bool(rng.getrandbits(1)) and role != "price"
        number = (role, k.draw_number(rng, band, used["values"], pool, role, script, leading)[0])
    name = None
    if compound or kind == "target":
        name = bank["compound", left].pop()
        if left == "en":
            name = name.title()
    for _ in range(1000):
        parts = [[(role, rng.choice(bank[role, right])) for role in ("modifier", "item")],
                 [("heading", rng.choice(bank["heading", left])+":")]]
        if name:
            parts.append([("compound", name)])
        if number:
            parts.append([number])
        rng.shuffle(parts)
        tokens = [w for block in parts for _, w in block]
        tokens[-1] = tokens[-1].removesuffix(":")
        piece = dict(kind=kind, tokens=tokens, roles=[r for block in parts for r, _ in block])
        if kind == "target":
            return piece
        ref = key(" ".join(tokens))
        if ref not in used["labels"] and ref not in pool["labels"] and ref not in pool["words"]:
            reserve(piece, band, pool, used)
            return piece
    raise ValueError("Not enough distinct ordinary phrases")


def dimensions():
    """Distribute the smallest sufficient number of additional full height rows."""
    dims = list(product(range(1952, 2049), range(105, 127)))
    Random(VERSION+"/dimensions").shuffle(dims)
    return dims


def plan(split, pool, lists, dims):
    draw, bank, ordinary = lexical(split, pool, lists)
    used = dict(k.inventories(), groups=set())
    sources, compounds = [], set()
    available = len(dims)
    before = {lang: len(bank["compound", lang]) for lang in ("bn", "en")}
    for entry in design(split):
        group = entry["group"]
        check(group not in pool["groups"] and group not in used["groups"], "Repeated source")
        used["groups"].add(group)
        rng = Random(group+"/tokens")
        f, s, p, script = entry["cell"]
        base = dict(group=group, face=t.cw.FACES[f], size=SIZES[s], paper=PAPER[p],
                    ruled=bool((s ^ p ^ (f >> 1)) & 1))
        lines = [phrase(kind, factors, BANDS[split], draw, used, bank, rng)
                 for kind, factors in entry["factors"].items()]
        pair = k.draw_number(rng, BANDS[split], used["values"], draw, "code", t.SCRIPTS[script],
                             entry["leading"], entry["mirror"])
        lines[-1].update(slot=entry["slot"], pair=pair, script=t.SCRIPTS[script])
        reserve(lines[-1], BANDS[split], draw, used)
        for line in lines:
            for token, role in zip(line["tokens"], line["roles"], strict=True):
                if role == "compound":
                    family = t.spacing.family(token)
                    check(t.allowed(token, pool, BANDS[split]) and family not in compounds
                          and family not in ordinary["families"], "Repeated compound")
                    compounds.add(family)
        order = [*k.KINDS, "target", "negative"]
        Random(group+"/order").shuffle(order)
        sources.append(dict(base, lines=lines, order=order, dimensions=prior.dimensions(base, dims, pool)))
    replicas = REPEATS[split]
    check(len(used["groups"]) == 256*replicas and len(used["labels"]) == 1536*replicas
          and len(compounds) == 768*replicas and all(before[lang]-len(bank["compound", lang]) == 384*replicas
                                                      for lang in before), "Incomplete source plan")
    check(not (used["aliases"] | used["values"]) & draw["values"]
          and not used["labels"] & (pool["labels"] | pool["words"])
          and not (used["words"]-ordinary["words"]) & (pool["words"] | pool["labels"])
          and not (used["families"]-ordinary["families"]) & pool["families"], "Historical source overlap")
    stats = dict(dimension_rejections=available-len(dims)-len(sources),
                 compound_families=len(compounds), available_compounds=before,
                 ordinary_families=len(used["families"] & ordinary["families"]),
                 ordinary_reused=len(used["families"] & pool["families"]))
    return sources, used, stats


def counts(rows, split):
    """Check every complete replicate and the position balance across strata."""
    copies = REPEATS[split]
    check(len(rows) == copies*256, "Incorrect group population")
    counts = k.totals(rows)
    strata, lengths = defaultdict(Counter), Counter()
    for r in range(copies):
        cells, methods, masks = Counter(), Counter(), Counter()
        for i, row in enumerate(rows[256*r:256*r+256]):
            *ordinary, target = row["lines"]
            check(row["group"] == key(f"{VERSION}/{split}/{r}/group/{i}")
                  and [p["kind"] for p in ordinary] == list(k.KINDS)
                  and target["kind"] == "target" and target["slot"] in range(5)
                  and len(target["tokens"]) == 4
                  and sorted(row["order"]) == sorted((*k.KINDS, "target", "negative")),
                  "Changed source order or templates")
            flags = (*("compound" in p["roles"] for p in ordinary), "stock" in ordinary[2]["roles"])
            n = sum(len(p["tokens"]) for p in ordinary)
            check(n == 13+sum(flags), "Unexpected ordinary length")
            lengths[n] += 1
            masks[flags] += 1
            faces = row["face"], row["size"], row["paper"], target["script"]
            cells[faces] += 1
            a, b = map(k.digits, target["pair"])
            cell = (target["script"], a.startswith("0"), a == b)
            strata[cell][target["slot"]] += 1
            methods[cell] += 1
        check(cells == Counter(product(t.cw.FACES, SIZES, PAPER, t.SCRIPTS))
              and len(masks) == 32 and set(masks.values()) == {8}
              and all((methods[script, False, False], methods[script, False, True],
                       methods[script, True, False]) == (24, 8, 32) for script in t.SCRIPTS),
              "Incomplete factorial replicate")
    positions = [counts["slot_"+str(i)] for i in range(5)]
    check(max(positions)-min(positions) == 1
          and all(max(v.values())-min(v.values()) <= 1 and len(v) == 5 for v in strata.values())
          and counts["number"] == counts["stock"] == counts["price"] == counts["leading"] ==
              counts["plain_negatives"] == counts["ruled_negatives"] == copies*128
          and counts["compound"] == copies*768 and counts["mirrored"] == copies*32,
          "Changed field balance")
    return dict(counts, ordinary_lengths={str(n): lengths[n] for n in range(13, 19)})


def exposure(split, used, lists):
    """Report every historical same-category intersection, including permitted ones."""
    report = {}
    for name, (tag, hashes) in lists.items():
        hits = len(hashes & used[tag])
        check(not hits or tag in ("words", "families") and Path(name).parent.as_posix() in SHARED[split],
              "Unexpected historical overlap")
        report[name] = hits
    return report


def disjoint(stages):
    """Reject collisions across any pair of new splits, including alias spellings."""
    for a, b in combinations(stages.values(), 2):
        check(a.keys() == b.keys() and not any(a[tag] & b[tag] for tag in a), "Shared split inventory")
        for left, right in ((a, b), (b, a)):
            check(not (left["aliases"] | left["values"]) & (right["words"] | right["labels"])
                  and not left["words"] & right["labels"], "Shared numerical or word spelling")


def scripts():
    return {**previous.scripts(), Path(__file__).name: ink.digest(Path(__file__))}


def render(row):
    """Render the entire frozen group with development spacing in every split."""
    bands, payloads = {}, []
    for piece in [*row["lines"], dict(kind="negative")]:
        for image, fields in old.render(row, piece, "dev"):
            info, raw = old.previous.png(image)
            ref = dict(info, **fields)
            bands[ref["kind"], ref["view"]] = image, ref
            payloads.append((ref, raw))
    pages = [old.page_map(row, bands, spacing, code) for spacing, code in product(k.VIEWS, k.CODES)]
    return payloads, pages


def observe(args):
    """Measure all saved bands. This function cannot replace or remove a sample."""
    folder, ref = args
    pixels = ink.load_image(folder, {k: ref[k] for k in ink.KEYS})
    bg, _ = old.canvas(dict(ref, dimensions=pixels.shape[::-1], ruled=ref["paper"] == "rule"), ref["kind"])
    support = prior.ink_keys(np.asarray(bg), pixels)
    check((support is None) == ref["blank"], "Incorrect blank control")
    line = old.robust_ink.RobustLine.observe(pixels)
    return prior.digest_pixels(pixels), support, previous.uncut(pixels), len(line.gaps), bool(line.extent)


def measure(folder, refs, used, pool, run):
    """Keep rule-only controls outside the positive legacy crop comparison."""
    counts, gaps, uncut = Counter(), Counter(), Counter()
    maximum, compact, controls = 0, {}, set()
    used.update(ink=set(), compact_ink=set(), crops=set())
    values = run(observe, ((folder, ref) for ref in refs))
    for ref, (pixels, support, crop, n, signal) in zip(refs, values, strict=True):
        used["pixels"].add(pixels)
        if support:
            full, stripped = support
            owner = ref["group"], ref["kind"]
            check(compact.setdefault(owner, stripped) == stripped, "Glyphs changed across views")
            used["ink"].add(full)
        if crop is not None:
            if ref["blank"]:
                check(ref["paper"] == "rule", "Unexpected legacy control crop")
                controls.add(crop)
                uncut["controls"] += 1
            else:
                used["crops"].add(crop)
                uncut["positive"] += 1
        gaps[ref["kind"]] += n
        maximum = max(n, maximum)
        counts["positive_empty"] += int(not ref["blank"] and not signal)
        counts["negative_signal"] += int(ref["blank"] and signal)
    used["compact_ink"] = set(compact.values())
    n = len(refs)//21
    check(len(used["pixels"]) == len(refs) and len(used["ink"]) == n*20
          and len(used["compact_ink"]) == len(compact) == n*5, "Repeated raster or glyphs")
    check(len(controls) == 1 and controls <= pool["crops"] and uncut["controls"]*2 == n
          and not controls & used["crops"] and not used["crops"] & pool["crops"], "Legacy crop overlap")
    return dict(gaps=sum(gaps.values()), max_gaps=maximum, by_kind=dict(gaps), **counts,
                uncut=dict(uncut), rule_only=dict(keys=len(controls), prior=len(controls & pool["crops"]))), controls


def stage(store, split, rows, used, pool, run):
    refs, pages, appearances = [], [], Counter()
    for payloads, maps in run(render, rows):
        for ref, raw in payloads:
            digest = ref["id"]
            check(digest not in used["images"] and digest not in pool["images"], "Repeated PNG")
            used["images"].add(digest)
            store.save("inputs/"+ref["img"], raw)
            refs.append(ref)
        for page in maps:
            appearances.update(line["id"] for line in page["lines"])
            pages.append(page)
    n = len(rows)
    refs.sort(key=lambda r: r["id"])
    blind = [{k: r[k] for k in ink.KEYS} for r in refs]
    words = sum(len(r["words"]) for r in refs)
    placed = sum(len(line["words"]) for page in pages for line in page["lines"])
    check(len(refs) == n*21 and len(pages) == len({p["pixel_sha256"] for p in pages}) == n*16
          and words == n*84 and placed == n*336
          and all(appearances[r["id"]] == (16 if r["blank"] else 4) for r in refs),
          "Changed page coverage")
    files = {"sources.jsonl": PLANS[split]}
    for name, values in (("manifest.jsonl", refs), ("inputs/manifest.jsonl", blind), ("pages.jsonl", pages)):
        files[name] = store.save(name, t.encoded(values))
    check(ink.manifest(store.root/"inputs", files["inputs/manifest.jsonl"]) == blind,
          "Anonymous manifest changed")
    stats, controls = measure(store.root/"inputs", refs, used, pool, run)
    stats.update(images=len(refs), pages=len(pages), words=words, placed_words=placed,
                 inputs_sha256=files["inputs/manifest.jsonl"], manifest_sha256=files["manifest.jsonl"])
    check(used.keys() == set(INVENTORY), "Incomplete split inventory")
    ledgers = {}
    for kind in INVENTORY:
        name = kind+".sha256"
        files[name] = ledgers[kind] = store.save(name, "".join(v+"\n" for v in sorted(used[kind])).encode())
    files[RULES] = store.save(RULES, "".join(v+"\n" for v in sorted(controls)).encode())
    files["inventories.json"] = store.save("inventories.json",
        t.encoded([dict(split=split, plan=PLANS[split], pins=ledgers)]))
    return files, stats


def make(root, out, verify=False, workers=3):
    """Create train/, fit/, dev/ exclusively outside Git, or check all bytes in place."""
    root, out = Path(root), Path(out)
    check(type(workers) is int and 1 <= workers <= 3 and type(verify) is bool, "Invalid worker or mode")
    check(out.resolve() == out.absolute() and not any((p/".git").exists() for p in (out, *out.parents)),
          "Indirect or in-repository destination")
    private(out.parent, True)
    if verify:
        private(out, True)
    else:
        check(not out.exists() and not out.is_symlink(), "Expected a new destination")
    check(features.check("raqm") and len(old.previous.cr.FONTS) == 8
          and all(ink.digest(p) == h for p, h in old.previous.cr.FONTS.values()), "Changed fonts or RAQM")
    code = scripts()
    pool, lists, pins = history(root)
    rows, keys, stats, coverage, files, totals = ({} for _ in range(6))
    sizes = dimensions()
    for split in REPEATS:
        rows[split], keys[split], coverage[split] = plan(split, pool, lists, sizes)
        totals[split] = counts(rows[split], split)
        check(sha256(t.encoded(rows[split])).hexdigest() == PLANS[split], "Changed source plan")
    disjoint(keys)
    check(len({tuple(r["dimensions"]) for v in rows.values() for r in v}) == 2048, "Repeated canvas")
    if not verify:
        out.mkdir(mode=0o700)
    stores = {s: old.Storage(out/s, "inputs", verify) for s in REPEATS}
    check({p.name for p in out.iterdir()} == set(REPEATS), "Unexpected split")
    for split, store in stores.items():
        store.save("sources.jsonl", t.encoded(rows[split]))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for split, store in stores.items():
            files[split], stats[split] = stage(store, split, rows[split], keys[split], pool, executor.map)
    disjoint(keys)
    check(code == scripts(), "Changed generator during build")
    result = {}
    for split, store in stores.items():
        report = dict(version=VERSION, split=split, plan=PLANS[split], counts=totals[split],
                      coverage=coverage[split], scripts=code, suffixes_sha256=key(t.render.encode(NEW_SUFFIXES)),
                      guard=GUARD, exclusions=pins, overlap=exposure(split, keys[split], lists),
                      keys={k: len(v) for k, v in keys[split].items()}, files=files[split], **stats[split],
                      python=sys.version.split()[0], numpy=np.__version__, pillow=t.render.pillow_version,
                      fonts={p.name: h for p, h in old.previous.cr.FONTS.values()},
                      raqm=features.version("raqm"), freetype=features.version("freetype2"),
                      harfbuzz=old.shaper(t.cw.FACES[0]).hb.VERSION_STRING)
        pin = store.save("summary.json", t.encoded([report]))
        store.finish()
        result[split] = dict(receipt=pin, inventories=files[split]["inventories.json"], **stats[split])
    return result


def load(root, pin):
    """Verify one externally pinned split. Do not read any sibling split or prior data."""
    root = Path(root)
    private(root, True)
    private(root/"inputs", True)
    private(root/"summary.json")
    raw = (root/"summary.json").read_bytes()
    check(sha256(raw).hexdigest() == pin, "Wrong panel pin")
    info = json.loads(raw)
    split, files = info["split"], info["files"]
    names = {"sources.jsonl", "manifest.jsonl", "pages.jsonl", "inputs/manifest.jsonl",
             "inventories.json", RULES, *(name+".sha256" for name in INVENTORY)}
    check(split in REPEATS and raw == t.encoded([info]) and info["version"] == VERSION
          and files.keys() == names and info["scripts"] == scripts()
          and info["suffixes_sha256"] == key(t.render.encode(NEW_SUFFIXES))
          and len(info["exclusions"]) == 148 and info["guard"] == GUARD == key(t.render.encode(info["exclusions"]))
          and PLANS[split] == info["plan"] == files["sources.jsonl"]
          and info["manifest_sha256"] == files["manifest.jsonl"]
          and info["inputs_sha256"] == files["inputs/manifest.jsonl"], "Wrong study protocol")
    check({p.name for p in root.iterdir()} == {"inputs", "summary.json", *(n for n in names if "/" not in n)},
          "Unexpected local artifact")
    for name, digest in files.items():
        private(root/name)
        check(ink.digest(root/name) == digest, "Changed split evidence")
    sources = list(map(json.loads, (root/"sources.jsonl").read_bytes().splitlines()))
    check(info["counts"] == counts(sources, split), "Incomplete source factorial")
    n = len(sources)
    items = ink.manifest(root/"inputs", info["inputs_sha256"])
    check(len(items) == info["images"] == 21*n and [r["id"] for r in items] == sorted(r["id"] for r in items)
          and (info["pages"], info["words"], info["placed_words"]) == (16*n, 84*n, 336*n),
          "Changed population or blind order")
    groups, pages = defaultdict(list), defaultdict(list)
    records = (root/"manifest.jsonl").read_bytes().splitlines()
    for i, (raw, item) in enumerate(zip(records, items, strict=True)):
        ref = json.loads(raw)
        check({k: ref[k] for k in ink.KEYS} == item, "Changed reference alignment")
        private(root/"inputs"/item["img"])
        ink.load_image(root/"inputs", item)
        groups[ref["group"]].append((i, ref, item))
    for raw in (root/"pages.jsonl").read_bytes().splitlines():
        page = json.loads(raw)
        pages[page["group"]].append(page)
    expected = {*product(k.KINDS, k.VIEWS), *product(("target",), k.CODES), ("negative", "negative")}
    check(groups.keys() == pages.keys() == {r["group"] for r in sources} and len(groups) == n,
          "Unexpected source groups")
    for group, entries in groups.items():
        check(len(entries) == 21 and {(r["kind"], r["view"]) for _, r, _ in entries} == expected
              and [(p["spacing"], p["view"]) for p in pages[group]] == list(product(k.VIEWS, k.CODES)),
              "Unexpected source pairing")
    return groups, pages


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--workers", type=int, default=3)
    print(t.render.encode(make(**vars(cli.parse_args()))))
