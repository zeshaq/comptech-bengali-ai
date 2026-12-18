"""Disjoint unfiltered synthetic amount sources for the CPU study.

Use make(lab, out, verify=False, workers=4) to create a fresh, owner-only
panel, or verify=True to regenerate all bytes. load(folder, pin) checks
its split against an external summary digest and returns digest-ordered
references. Only the five-key manifest and PNG files in inputs/ are blind.
A source can give two captures or two renderings of the same numeric value.
Pair metadata refer to the first value. Code length includes both letters.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
import os
from pathlib import Path
from random import Random
from string import ascii_lowercase

import numpy as np
from PIL import Image

if __package__:
    from . import print_amounts86 as old, print_panel91 as history91
else:
    import print_amounts86 as old
    import print_panel91 as history91

check, ink, t, key = old.check, old.ink, old.t, old.key
fields, prior, panel = old.panel.fields, old.prior, old.panel
private, INVENTORY, RULES = history91.private, old.INVENTORY, history91.RULES
VERSION = "printed-amounts96.1"
GUARD = "d29fbe362c557001acf1ebf85c3bb4b75e891606de20e4bc950c81e51b036fcd"
PLANS = {
    "train": "46e4b1fbd9c88055a00126679ef38f1841892c61c205ae77ba4ead6b8b667a74",
    "dev": "cf972dd153c4e8054c01d803fe9149c09e355b14d04749f731cec08631df2926",
}
BANDS = {s: history91.BANDS[s] for s in PLANS}
FACES, SCRIPTS, FORMATS, FACTORS = old.FACES, old.SCRIPTS, old.FORMATS, old.FACTORS
SIZES = {"train": (18, 20, 22, 24, 26, 28, 32, 36), "dev": old.SIZES}
CONTRASTS = {"train": (110, 195), "dev": old.CONTRASTS}
QUALITY = (None, 52, 82)
COUNTS = {
    "train": dict(single=12288, code=2048, pair=2048, bn=768, en=768, blank=512),
    "dev": dict(single=1536, code=384, pair=128, bn=192, en=192, blank=64),
}
SUFFIXES = {
    "bn": """নীড় ছায়া কুটির নিকুঞ্জ বীথি বীথিকা নীড়া নিবাস ভ্রমণ সাজ দেশ কথা
             পীঠ পত্রিকা উৎস বিন্দু দিগন্ত সাজঘর বাজারঘর বাহন রথ তরণী কিরণ চূড়া
             পবন কুঠি আলো সরোবর ভান্ডার সংবাদ আশ্রম প্রদীপ রশ্মি শিখা নদী খেয়া""",
    "en": """services desk lab bookshop trading catering press basket paper goods
             stores print shoppe avenue rack room books works outfitters garden
             fruit cafe arts foods gardens supply office club park news studio
             mark trail terrace center lodging trees greenway mill logistics""",
}


def history(lab):
    """Extend the verified 148 prior digest lists by 12 from each study 91 split."""
    root = Path(lab)
    check(root.resolve() == root.absolute(), "Expected a direct lab path")
    pool, lists, pins = history91.history(root)
    private(root/"panel91", True)
    for stage in history91.BANDS:
        base = root/"panel91"/stage
        private(base, True)
        for tag in (*history91.INVENTORY, Path(RULES).stem):
            path = base/(tag+".sha256")
            private(path)
            name = str(path.relative_to(root))
            pin = pins[name] = ink.digest(path)
            values, _ = t.sy.exclusions([path], pin)
            category = "crops" if tag == Path(RULES).stem else tag
            lists[name] = category, values
            pool[category].update(values)
    check(len(lists) == len(pins) == 184 and key(t.render.encode(pins)) == GUARD, "Historical drift")
    return pool, lists, pins


def compounds(split, pool, lang):
    suffixes = (t.cw.LAST[lang] + " " + history91.NEW_SUFFIXES[lang] + " " + SUFFIXES[lang]).split()
    raw = {t.vocab.nfc(a+b) for a, b in product(t.cw.FIRST[lang].split(), suffixes)}
    allowed = sorted(w for w in raw if len(w) <= 14 and set(w) <= set(t.vocab.ALPHABET)
                     and t.allowed(w, pool, BANDS[split]))
    check(len({t.spacing.family(w) for w in allowed}) == len(allowed) >= COUNTS[split][lang],
          "Insufficient fresh compound families")
    Random(f"{VERSION}/{split}/compounds/{lang}").shuffle(allowed)
    return allowed


def lettered(rng, n, adjacent, case):
    slots = rng.choice([(x, y) for x, y in combinations(range(2, n-1), 2) if (y == x+1) == adjacent])
    letters = "".join(c.upper() if case & (1 << j) else c
                      for j, c in enumerate(rng.sample(ascii_lowercase, 2)))
    return dict(slots=list(slots), letters=letters)


def training():
    """Study 86 balance over positive cells, with a new independent assignment deck."""
    for script in SCRIPTS:
        rng = Random(f"{VERSION}/train/cell/{script}")
        deck = list(product(range(2), repeat=3))*16
        rng.shuffle(deck)
        for face, size, contrast, form in product(FACES, SIZES["train"], CONTRASTS["train"], FORMATS):
            qa, jp, flip = deck.pop()
            for i, z in product(range(4), range(2)):
                high, low = (i//2)^qa, (i%2)^jp
                q = (52, 82)[high^z]
                schedule = (None, q, (134-q) if low^z else None)
                for j, quality in enumerate(schedule):
                    alternate = high ^ low ^ z ^ flip ^ (j == 0)
                    first = script if script in SCRIPTS[:2] else SCRIPTS[alternate]
                    yield dict(face=face, size=size, contrast=contrast, script=script, format=form,
                               kind="single", length=i+7, leading=bool(z), first=first, quality=quality)
        check(not deck, "Incomplete assignment deck")
    rng = Random(VERSION+"/train/controls")
    for face, size, contrast in product(FACES, SIZES["train"], CONTRASTS["train"]):
        style = dict(face=face, size=size, contrast=contrast)
        for script, kind in product(SCRIPTS, ("code", "pair")):
            qa, qb, case = rng.randrange(2), rng.randrange(2), rng.randrange(4)
            for i, z, b in product(range(2), repeat=3):
                # Within each quality, length, leading zero and mixed first script are balanced.
                q = (52, 82)[i^b^qb] if i^z^qa else None
                first = script if script in SCRIPTS[:2] else SCRIPTS[b]
                common = dict(style, script=script, first=first, leading=bool(z), quality=q, kind=kind)
                if kind == "pair":
                    yield dict(common, format="bare", length=8+2*i)
                else:
                    n = 10+2*i
                    yield dict(common, length=n, format=None, **lettered(rng, n, i == z == b, case^(z+2*b)))
        for lang, q in product(("bn", "en"), (None, None, 52, 82)*3):
            yield dict(style, kind=lang, quality=q, **dict.fromkeys(FACTORS[3:]))
    for q in (None, None, 52, 82)*128:
        yield dict(kind="blank", quality=q, **dict.fromkeys(FACTORS))


def design(split):
    """Retain the development factorial grid, redrawing letter slots, groups, words and amounts."""
    check(split in PLANS, "Unknown split")
    rng = Random(f"{VERSION}/{split}/assignment")
    if split == "train":
        rows = list(training())
    else:
        rows = []
        for item in old.design():
            row = {k: item[k] for k in ("kind", *FACTORS)}
            if row["kind"] == "code":
                x, y = item["slots"]
                case = sum(1 << i for i, letter in enumerate(item["letters"]) if letter.isupper())
                row.update(lettered(rng, row["length"], x+1 == y, case))
            rows.append(row)
    rng.shuffle(rows)
    return [dict(row, group=key(f"{VERSION}/{split}/group/{i}")) for i, row in enumerate(rows)]


def token(row, digits):
    if row["kind"] == "code" or len(digits) in old.LENGTHS:
        return old.token(row, digits)
    # The two odd training lengths use the same Indian grouping rule.
    check(len(digits) in (7, 9) and row["format"] in FORMATS, "Unexpected field")
    whole = digits[:-2]
    if row["format"] == "grouped":
        whole = "৳"+",".join([*(whole[i:i+2] for i in range(0, len(whole)-3, 2)), whole[-3:]])
    return whole+"."+digits[-2:]


def in_band(split, digits):
    return all(int(h[:2], 16) in BANDS[split] for h in fields.old.values(digits))


def propose(row, split, rng):
    words, digits = [], []
    for n, z, first in old.specs(row):
        for _ in range(10000):
            raw = str(rng.randrange(10**(n-1-z), 10**(n-z))).zfill(n)
            if in_band(split, raw):
                digits.append(raw)
                words.append(token(row, old.spell(raw, row["script"], first)))
                break
        else:
            raise ValueError("Decimal band sampling exhausted")
    if len(words) > 1 and not in_band(split, "".join(digits)):
        return None
    return words


def reserve(row, split, pool, used):
    """Take a whole group or nothing, including both pair halves and their concatenation."""
    kind, words = row["kind"], row["texts"]
    if kind == "blank":
        return not words
    fresh = defaultdict(set)
    fresh["labels"].add(key(" ".join(words)))
    if kind in ("bn", "en"):
        word, = words
        if not t.allowed(word, pool, BANDS[split]):
            return False
        fresh["families"].add(t.spacing.family(word))
        fresh["words"].update(map(key, t.cw.variants(word)))
    else:
        if kind == "code":
            code, = words
            if not fields.admissible(code, pool, split):
                return False
            for cases in product((str.lower, str.upper), repeat=2):
                parts = list(code)
                for i, case in zip(row["slots"], cases, strict=True):
                    parts[i] = case(parts[i])
                fresh["words"].update(fields.keys("".join(parts))["words"])
        if kind == "single":
            fresh["labels"].add(key(dict(old.views(row))["digits"][0]))
        for text in [*words, " ".join(words)] if len(words) > 1 else words:
            digits = "".join(c for c in text if c.isdecimal())
            if not in_band(split, digits) or not fields.admissible(digits, pool, split):
                return False
            keys = fields.keys(digits)
            if keys["values"] & fresh["values"]:
                return False
            for tag in ("words", "aliases", "values", "families"):
                fresh[tag].update(keys[tag])
            forms = {v for literal in (text, text.replace(" ", "")) for v in t.cw.variants(literal)}
            forms.update(v.translate(table) for v in tuple(forms) for table in (t.cw.TO_ASCII, t.cw.TO_BN))
            fresh["words"].update(map(key, forms))
    if any(fresh["words"] & pool[tag] for tag in ("words", "labels")):
        return False
    if any(values & used[tag] for tag, values in fresh.items()):
        return False
    fields.merge(used, fresh)
    return True


def plan(split, pool):
    used = {tag: set() for tag in INVENTORY}
    sources = []
    deck = {lang: compounds(split, pool, lang) for lang in ("bn", "en")}
    for row in design(split):
        prior.remember("groups", row["group"], pool, used)
        rng = Random(row["group"]+"/digits")
        for attempt in range(1, 10001):
            words = [deck[row["kind"]].pop()] if row["kind"] in deck else propose(row, split, rng)
            if words is not None:
                source = dict(row, texts=words, attempts=attempt)
                if reserve(source, split, pool, used):
                    sources.append(source)
                    break
        else:
            raise ValueError("Study 96 source sampling exhausted")
    return sources, used


def coverage(split, sources):
    """Count assignments and independently verify source grammar and positive balance."""
    counts, cells, starts = Counter(), Counter(), Counter()
    lengths, leading, quality = Counter(), Counter(), Counter()
    for row, expected in zip(sources, design(split), strict=True):
        check(row.keys() == expected.keys() | {"texts", "attempts"}
              and all(row[k] == v for k, v in expected.items()) and type(row["attempts"]) is int
              and row["attempts"] > 0, "Changed assignment")
        kind, texts = row["kind"], row["texts"]
        counts[kind] += 1
        q = row.get("quality")
        quality[kind, q] += 1
        check(all(w and w == t.vocab.nfc(w) and set(w) <= set(t.vocab.ALPHABET) for w in texts),
              "Invalid spelling")
        if kind in ("bn", "en"):
            check(len(texts) == 1 and not panel.k.digits(texts[0])
                  and all(c.isascii() == (kind == "en") for c in texts[0])
                  and int(t.spacing.family(texts[0])[:2], 16) in BANDS[split], "Invalid compound")
            continue
        for text, (n, z, first) in zip(texts, old.specs(row), strict=True):
            raw = panel.k.digits(text)
            check(len(raw) == n and raw.startswith("0") == z and raw[int(z)] != "0"
                  and in_band(split, raw) and text == token(row, old.spell(raw, row["script"], first)),
                  "Changed length, zero, script or marks")
        if kind == "pair":
            check(in_band(split, "".join(map(panel.k.digits, texts))), "Joined value outside band")
        if kind == "single":
            cell = tuple(row[k] for k in FACTORS[:5])
            cells[cell] += 1
            lengths[cell, row["length"], row["leading"]] += 1
            leading[cell, q, row["leading"]] += 1
            if row["script"] in SCRIPTS[2:]:
                starts[cell, q, row["first"]] += 1
    train = split == "train"
    per_cell = 24 if train else 6
    check(counts == COUNTS[split] and cells == {k: per_cell for k in product(
        FACES, SIZES[split], CONTRASTS[split], SCRIPTS, FORMATS)}, "Unbalanced grid")
    check(all(lengths[k, n, z] == (3 if train else 1) for k, n, z in product(
        cells, range(7, 11) if train else old.LENGTHS, (False, True))), "Unbalanced lengths")
    rates = {None: 2, 52: 4, 82: 4} if train else {None: 1}
    for q, rate in rates.items():
        check(all(quality[k, q] == n//rate for k, n in counts.items())
              and all(leading[k, q, z] == per_cell//(2*rate) for k, z in product(cells, (False, True)))
              and all(starts[k, q, first] == per_cell//(2*rate) for k, first in product(cells, SCRIPTS[:2])
                      if k[3] in SCRIPTS[2:]), "Unbalanced quality, first script or prefix")
    views = len(sources)+counts["single"]
    n = views*(1 if train else 2)
    check(n == (30720 if train else 8064), "Changed image count")
    return dict(counts, groups=len(sources), cells=len(cells), per_cell=per_cell, views=views, captures=n,
                proposals=sum(r["attempts"] for r in sources), leading=counts["single"]//2,
                numeric_words=counts["single"]+counts["code"]+2*counts["pair"])


def captures(row, original):
    if "quality" not in row:
        yield from old.captures(original)
        return
    quality = row["quality"]
    check(quality in QUALITY, "Bad training quality")
    if quality is None:
        yield "original", original, None
        return
    stream = BytesIO()
    original.save(stream, format="JPEG", quality=quality, optimize=False, progressive=False)
    raw = stream.getvalue()
    with Image.open(BytesIO(raw)) as image:
        check(image.format == "JPEG" and image.mode == "L" and image.size == prior.DIMENSIONS,
              "JPEG altered geometry")
        yield f"jpeg{quality}", image.copy(), sha256(raw).hexdigest()


def render(row):
    """Each numeric twin reuses the source's paper and jitter. Never inspect a detector."""
    outputs = []
    for view, texts in old.views(row):
        paper, original, words = prior.render(dict(row, texts=texts))
        marks = panel.ink_keys(np.asarray(paper), np.asarray(original))
        check(bool(marks) == bool(words), "Unexpected source ink")
        proof = dict(group=row["group"], view=view, ink=marks, captures={})
        staged = []
        factors = {k: row[k] for k in ("kind", "group", *FACTORS)}
        for name, image, jpeg in captures(row, original):
            item, raw = panel.old.previous.png(image)
            proof["captures"][name] = dict(png=item["id"], pixels=panel.digest_pixels(np.asarray(image)),
                                           jpeg=jpeg)
            staged.append((dict(item, **factors, view=view, capture=name, words=words), raw))
        outputs.append((proof, staged))
    return outputs


def draw(store, sources, pool, used, run):
    refs, ledger = [], []
    # Cap the number of outstanding PNGs regardless of how far the workers get ahead.
    for start in range(0, len(sources), 512):
        for outputs in run(render, sources[start:start+512]):
            for proof, staged in outputs:
                if proof["ink"]:
                    for tag, digest in zip(("ink", "compact_ink"), proof["ink"], strict=True):
                        prior.remember(tag, digest, pool, used)
                for ref, raw in staged:
                    pixel = proof["captures"][ref["capture"]]["pixels"]
                    prior.remember("images", ref["id"], pool, used)
                    prior.remember("pixels", pixel, pool, used)
                    check(store.save("inputs/"+ref["img"], raw) == ref["id"], "Changed PNG")
                    refs.append(ref)
                ledger.append(proof)
    return sorted(refs, key=lambda r: r["id"]), ledger


def exposure(used, lists):
    """The old crop hashes depend on a foreground detector. Do not claim a comparison."""
    hits = {}
    for name, (tag, entries) in lists.items():
        hits[name] = None if tag == "crops" else len(used[tag] & entries)
        check(not hits[name], "Unexpected historical overlap")
    return hits


def scripts():
    return {**old.scripts(), **history91.scripts(), Path(__file__).name: ink.digest(Path(__file__))}


def inventories(split, counts, used):
    n = counts["views"]-counts["blank"]
    sizes = {k: len(v) for k, v in used.items()}
    fixed = dict(train=(22016, 30720, 325632), dev=(2688, 3456, 35328))[split]
    expected = dict(groups=counts["groups"], labels=n, ink=n, compact_ink=n, images=counts["captures"],
                    pixels=counts["captures"], **dict(zip(("families", "values", "aliases"), fixed, strict=True)))
    check(set(sizes) == set(INVENTORY) and all(sizes[k] == v for k, v in expected.items())
          and used["labels"] <= used["words"] and used["values"] <= used["aliases"],
          "Changed identity counts or missing spelling")
    return sizes


def make(lab, out, verify=False, workers=4):
    """Write a new private panel or verify an earlier build by regenerating every byte."""
    out = Path(out)
    check(type(workers) is int and 1 <= workers <= 4 and type(verify) is bool, "Invalid workers or mode")
    check(out.resolve() == out.absolute() and not any((p/".git").exists() for p in (out, *out.parents)),
          "Indirect or in-repository destination")
    private(out.parent, True)
    if verify:
        private(out, True)
    else:
        check(not out.exists() and not out.is_symlink(), "Expected an unused destination")
    code = scripts()
    pool, lists, pins = history(lab)
    rows, used, counts = {}, {}, {}
    for split in PLANS:
        rows[split], used[split] = plan(split, pool)
        counts[split] = coverage(split, rows[split])
        check(sha256(t.encoded(rows[split])).hexdigest() == PLANS[split], "Changed source roster")
    history91.disjoint(used)
    fonts = old.fonts([r for group in rows.values() for r in group])
    if not verify:
        out.mkdir(mode=0o700)
    stores = {s: panel.old.Storage(out/s, "inputs", verify) for s in PLANS}
    check({p.name for p in out.iterdir()} == PLANS.keys(), "Unexpected split")
    files = {s: {"sources.jsonl": store.save("sources.jsonl", t.encoded(rows[s]))}
             for s, store in stores.items()}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for s, store in stores.items():
            refs, ledger = draw(store, rows[s], pool, used[s], executor.map)
            check(len(ledger) == counts[s]["views"] and len(refs) == counts[s]["captures"],
                  "Incomplete source ledger")
            blind = [{k: ref[k] for k in ink.KEYS} for ref in refs]
            for name, data in (("manifest.jsonl", refs), ("hashes.jsonl", ledger),
                               ("inputs/manifest.jsonl", blind)):
                files[s][name] = store.save(name, t.encoded(data))
            for tag, values in used[s].items():
                name = tag+".sha256"
                files[s][name] = store.save(name, "".join(v+"\n" for v in sorted(values)).encode())
            check(ink.manifest(out/s/"inputs", files[s]["inputs/manifest.jsonl"]) == blind,
                  "Invalid blind inventory")
    history91.disjoint(used)
    check(code == scripts(), "Generator changed during build")
    result = {}
    for s, store in stores.items():
        result[s] = dict(inputs_sha256=files[s]["inputs/manifest.jsonl"], manifest_sha256=files[s]["manifest.jsonl"],
                         counts=counts[s], keys=inventories(s, counts[s], used[s]))
        doc = dict(version=VERSION, split=s, plan=PLANS[s], guard=GUARD, exclusions=pins,
                   overlap=exposure(used[s], lists), files=files[s], scripts=code, runtime=prior.runtime(),
                   fonts=fonts, **result[s])
        result[s]["summary_sha256"] = store.save("summary.json", t.encoded([doc]))
        store.finish()
        prior.check_tree(out/s, files[s])
    return result


def align(root, sources, ledger, refs, blind):
    """Rejoin private group/view evidence to ordered byte identities. No pairing hints in inputs."""
    expected = {}
    cursor = iter(ledger)
    for source in sources:
        group = source["group"]
        q = source.get("quality")
        names = (("original" if q is None else f"jpeg{q}"),) if "quality" in source else old.CAPTURES
        for view, texts in old.views(source):
            proof = next(cursor, None)
            check(proof and (proof["group"], proof["view"]) == (group, view)
                  and set(proof["captures"]) == set(names) and bool(proof["ink"]) == bool(texts),
                  "Misaligned source ledger")
            for name, record in proof["captures"].items():
                digest = record["png"]
                check(digest not in expected and (record["jpeg"] is None) == (name == "original"),
                      "Duplicate capture or wrong encoding")
                expected[digest] = source, view, texts, name, proof
    check(next(cursor, None) is None and len(expected) == len(blind) == len(refs)
          and [r["id"] for r in blind] == sorted(expected), "Unordered or missing capture")
    boxes = {}
    for ref, item in zip(refs, blind, strict=True):
        source, view, texts, name, proof = expected[item["id"]]
        group = source["group"]
        words = ref["words"]
        check(ref.keys() == {*ink.KEYS, "kind", "group", "view", "capture", "words", *FACTORS}
              and {k: ref[k] for k in ink.KEYS} == item and (ref["view"], ref["capture"]) == (view, name)
              and all(ref[k] == source[k] for k in ("kind", "group", *FACTORS))
              and [w["text"] for w in words] == texts and all(w.keys() == {"box", "text"} for w in words)
              and boxes.setdefault((group, view), words) == words, "Changed reference or identity")
        for w in words:
            x, y, X, Y = w["box"]
            check(all(type(i) is int for i in w["box"]) and 10 <= x < X <= 502 and 10 <= y < Y <= 70,
                  "Invalid word bounds")
        pixels = ink.load_image(root/"inputs", item)
        private(root/"inputs"/item["img"])
        check(pixels.shape[::-1] == prior.DIMENSIONS
              and panel.digest_pixels(pixels) == proof["captures"][name]["pixels"], "Changed pixels")
        if name == "original":
            paper = prior.paper(group)
            t.boundary.verify(Image.fromarray(pixels), words, paper)
            marks = panel.ink_keys(np.asarray(paper), pixels)
            check(proof["ink"] == (list(marks) if marks else None), "Changed source ink")


def load(folder, summary_pin):
    """Check a single private stage using only its receipt and return digest-ordered references."""
    root = Path(folder)
    private(root, True)
    private(root/"inputs", True)
    private(root/"summary.json")
    raw = (root/"summary.json").read_bytes()
    check(sha256(raw).hexdigest() == summary_pin, "Wrong panel pin")
    doc = json.loads(raw)
    split, files = doc["split"], doc["files"]
    names = {"manifest.jsonl", "sources.jsonl", "inputs/manifest.jsonl", "hashes.jsonl",
             *(tag+".sha256" for tag in INVENTORY)}
    check(raw == t.encoded([doc]) and doc["version"] == VERSION and split in PLANS
          and files.keys() == names and doc["scripts"] == scripts()
          and doc["plan"] == PLANS[split] == files["sources.jsonl"]
          and len(doc["exclusions"]) == 184 and key(t.render.encode(doc["exclusions"])) == GUARD == doc["guard"]
          and doc["inputs_sha256"] == files["inputs/manifest.jsonl"]
          and doc["manifest_sha256"] == files["manifest.jsonl"], "Changed panel protocol")
    prior.check_tree(root, names)
    for name, digest in files.items():
        private(root/name)
        check(ink.digest(root/name) == digest, "Changed metadata")
    sources, ledger, refs = ([json.loads(line) for line in (root/name).read_bytes().splitlines()]
                             for name in ("sources.jsonl", "hashes.jsonl", "manifest.jsonl"))
    check(coverage(split, sources) == doc["counts"], "Changed source counts")
    blind = ink.manifest(root/"inputs", doc["inputs_sha256"])
    align(root, sources, ledger, refs, blind)
    return refs


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    print(t.render.encode(make(**vars(cli.parse_args()))))
