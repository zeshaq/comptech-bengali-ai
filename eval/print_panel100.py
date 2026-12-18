"""Study 100. New synthetic amount, digit and one-letter views.

make(lab, out, verify=False, workers=4) creates a private panel or replays
every byte. load(folder, summary_pin) verifies one split and returns its
digest-ordered references. Only inputs/ is for blind observation.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import groupby, product
import json
import os
from pathlib import Path
from random import Random
from string import ascii_letters, ascii_lowercase, ascii_uppercase

import numpy as np
from PIL import Image

if __package__:
    from . import print_panel96 as prev
else:
    import print_panel96 as prev

check, ink, key, t = prev.check, prev.ink, prev.key, prev.t
old, prior, panel, fields = prev.old, prev.prior, prev.panel, prev.fields
private, INVENTORY = prev.private, prev.INVENTORY
FACES, SCRIPTS, FORMATS, FACTORS = prev.FACES, prev.SCRIPTS, prev.FORMATS, prev.FACTORS
LENGTHS = old.LENGTHS
POSITIONS = ("first", "last", "interior")
VERSION = "printed-letter100.1"
GUARD = "118764fcb4ef9868885c56dce35ed789b243f75aa75171f00b3b6147047d98f0"
PLANS = {
    "train": "27a360aec0c650ece8ff51aad33e4f24000cef9d59d8a6a71779b89327e1bc58",
    "fit": "42022d2a8c011371f562265b131882fbf20aa1503eaea4c92a4c684140093c26",
    "dev": "9e6890e50dd371544e92453245c74f2a5f175762c1c768648fff7265c949a0f0",
}
BANDS = {s: prev.history91.BANDS[s] for s in PLANS}
SIZES = dict(prev.SIZES, fit=(18, 22, 26, 32))
CONTRASTS = dict(prev.CONTRASTS, fit=prev.CONTRASTS["train"])
REPEATS = dict(train=12, fit=2, dev=2)
COUNTS = dict(train=dict(single=12288), fit=dict(single=1024), dev=dict(prev.COUNTS["dev"], single=1024))
COUNT = dict(train=36864, fit=6144, dev=8064)
LIMIT = 1000000


def history(lab):
    """Add exactly the 20 signed spelling and rendering inventories of study 96."""
    root = Path(lab)
    pool, lists, pins = prev.history(root)
    private(root/"panel96", True)
    for stage in prev.PLANS:
        base = root/"panel96"/stage
        private(base, True)
        for tag in INVENTORY:
            path = base/(tag+".sha256")
            private(path)
            name = str(path.relative_to(root))
            digest = pins[name] = ink.digest(path)
            values = t.sy.exclusions([path], digest)[0]
            lists[name] = tag, values
            pool[tag].update(values)
    check(len(lists) == len(pins) == 204 and key(t.render.encode(pins)) == GUARD, "Historical drift")
    return pool, lists, pins


def controls(rng):
    """Use study 86 control factors, with fresh positions, letters and source seeds."""
    for f, s, c in product(range(4), range(4), range(2)):
        style = dict(face=FACES[f], size=SIZES["dev"][s], contrast=CONTRASTS["dev"][c])
        a, b, d = (f ^ s) & 1, (f ^ s) >> 1, (f ^ (s >> 1) ^ c) & 1
        for script in SCRIPTS:
            base = dict(style, script=script)
            first = script if script in SCRIPTS[:2] else SCRIPTS[d]
            yield dict(base, kind="pair", format="bare", length=8+2*a, leading=bool(b), first=first)
            for i in range(3):
                n = 10+2*(a ^ (i == 1))
                first = script if script in SCRIPTS[:2] else SCRIPTS[d ^ (i == 1)]
                letters = prev.lettered(rng, n, i == 0, (f+s+c+i) % 4)
                yield dict(base, kind="code", format=None, length=n, leading=bool(b ^ (i == 2)),
                           first=first, **letters)
        for lang in ("bn", "en"):
            for _ in range(6):
                yield dict(style, kind=lang, **dict.fromkeys(FACTORS[3:]))
    for _ in range(64):
        yield dict(kind="blank", **dict.fromkeys(FACTORS))


def cells(split):
    return product(FACES, SIZES[split], CONTRASTS[split], SCRIPTS, FORMATS, (False, True))


def design(split):
    """Rotate positions independently of lengths. Do not use learner or image feedback."""
    check(split in PLANS, "Unknown panel split")
    rng = Random(f"{VERSION}/{split}/grid")
    grid = list(cells(split))
    rng.shuffle(grid)
    full, extra = divmod(COUNTS[split]["single"], len(ascii_letters))
    letters = list(ascii_letters)*full + rng.sample(ascii_lowercase, extra//2) + rng.sample(ascii_uppercase, extra//2)
    rng.shuffle(letters)
    interiors = defaultdict(list)
    rows = []
    for i, cell in enumerate(grid):
        base = dict(zip(FACTORS[:6], cell, strict=True))
        script = base["script"]
        flip = rng.randrange(2)
        order = [None, 52, None, 82]
        rng.shuffle(order)
        for j in range(REPEATS[split]):
            block, offset = divmod(j, 3)
            length = LENGTHS[(i+offset) % 3]
            position = POSITIONS[(i+i//3+offset+block) % 3]
            slot = 0 if position == "first" else length-1
            if position == "interior":
                if not interiors[length]:
                    interiors[length] = list(range(1, length-1))
                    rng.shuffle(interiors[length])
                slot = interiors[length].pop()
            first = script if script in SCRIPTS[:2] else SCRIPTS[(flip+j) % 2]
            row = dict(base, kind="single", first=first, length=length, slot=slot, letter=letters.pop())
            if split == "train":
                row["quality"] = order[block]
            rows.append(row)
    check(not letters, "Unassigned letters")
    if split == "dev":
        rows.extend(controls(rng))
    rng.shuffle(rows)
    return [dict(r, group=key(f"{VERSION}/{split}/group/{i}")) for i, r in enumerate(rows)]


def views(row):
    """Keep the other digits in the original script, including after the replacement."""
    yield from old.views(row)
    if row["kind"] == "single":
        digits = "".join(c for c in row["texts"][0] if c.isdecimal())
        i = row["slot"]
        yield "letter", [digits[:i]+row["letter"]+digits[i+1:]]


def in_band(split, raw):
    """Check literal and zero-stripped ASCII keys. The fit band is separate."""
    band = BANDS[split]
    return (sha256(raw.encode()).digest()[0] in band
            and (not raw.startswith("0") or sha256((raw.lstrip("0") or "0").encode()).digest()[0] in band))


def proposal(row, split, rng):
    """Reject out-of-band decimal sequences before shaping or building other keys."""
    nums = []
    for n, leading, _ in old.specs(row):
        raw = str(rng.randrange(10**(n-1-leading), 10**(n-leading))).zfill(n)
        if not in_band(split, raw):
            return None
        nums.append(raw)
    if row["kind"] == "single":
        i = row["slot"]
        if not in_band(split, nums[0][:i]+nums[0][i+1:]):
            return None
    if len(nums) == 2 and not in_band(split, "".join(nums)):
        return None
    return [old.token(row, old.spell(raw, row["script"], first))
            for raw, (_, _, first) in zip(nums, old.specs(row), strict=True)]


def identities(row):
    """Unite all spellings of one source before checking for conflicts with others."""
    fresh = defaultdict(set)
    for view, words in views(row):
        if not words:
            continue
        joined = " ".join(words)
        fresh["labels"].add(key(joined))
        if view in ("bn", "en"):
            fresh["families"].add(t.spacing.family(joined))
            fresh["words"].update(map(key, t.cw.variants(joined)))
            continue
        for text in [*words, joined] if len(words) == 2 else words:
            digits = "".join(c for c in text if c.isdecimal())
            base = fields.keys(digits)
            for name in ("families", "values", "aliases", "words"):
                fresh[name].update(base[name])
            if view in ("code", "letter"):
                slots = [i for i, c in enumerate(text) if c in ascii_letters]
                check(len(slots) == (1 if view == "letter" else 2), "Wrong letter count")
                for cases in product((str.lower, str.upper), repeat=len(slots)):
                    variant = list(text)
                    for i, case in zip(slots, cases, strict=True):
                        variant[i] = case(variant[i])
                    fresh["words"].update(fields.keys("".join(variant))["words"])
            for word in (text, text.replace(" ", "")):
                for v in t.cw.variants(word):
                    fresh["words"].update(map(key, (v, v.translate(t.cw.TO_BN), v.translate(t.cw.TO_ASCII))))
    return fresh


def reserve(row, split, pool, used):
    """Apply study 96 exclusions with study 91 bands and an atomic within-source union."""
    fresh = identities(row)
    band = BANDS[split]
    if any(int(h[:2], 16) not in band for h in fresh["families" if row["kind"] in ("bn", "en") else "values"]):
        return False
    spellings = fresh["words"] | fresh["aliases"]
    for _, words in views(row):
        if row["kind"] in ("bn", "en", "blank"):
            continue
        for text in [*words, "".join(words)] if len(words) == 2 else words:
            spellings.update(key(v.translate(t.cw.TO_BN)) for v in panel.k.aliases(panel.k.digits(text)))
    for seen in (pool, used):
        if (any(keys & seen[tag] for tag, keys in fresh.items()) or fresh["aliases"] & seen["values"]
                or spellings & seen["labels"] or spellings & seen["words"] or fresh["words"] & seen["aliases"]):
            return False
    fields.merge(used, fresh)
    return True


def plan(split, pool):
    """Use a separate stream per group. The cap covers five digest constraints on paired amounts."""
    used = {name: set() for name in INVENTORY}
    decks = {lang: prev.compounds(split, pool, lang) for lang in ("bn", "en")} if split == "dev" else {}
    sources = []
    for row in design(split):
        prior.remember("groups", row["group"], pool, used)
        rng = Random(row["group"]+"/digits")
        for attempt in range(1, LIMIT+1):
            words = [decks[row["kind"]].pop()] if row["kind"] in decks else proposal(row, split, rng)
            if words is not None:
                source = dict(row, texts=words, attempts=attempt)
                if reserve(source, split, pool, used):
                    sources.append(source)
                    break
        else:
            raise ValueError("Source sampling exhausted")
    return sources, used


def balanced(counts, choices):
    return counts.keys() == set(choices) and max(counts.values())-min(counts.values()) <= 1


def coverage(split, sources):
    """Replay the fixed grid and check every source string and assignment."""
    groups, grid, quality, starts, slots = (Counter() for _ in range(5))
    letters, lengths, positions, cases = (Counter() for _ in range(4))
    inside = defaultdict(Counter)
    for row, expected in zip(sources, design(split), strict=True):
        kind, words = row["kind"], row["texts"]
        check(row.keys() == expected.keys() | {"texts", "attempts"}
              and all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items())
              and type(row["attempts"]) is int and 1 <= row["attempts"] <= LIMIT,
              "Changed source assignment")
        groups[kind] += 1
        check(type(words) is list and all(w and w == t.vocab.nfc(w) and set(w) <= set(t.vocab.ALPHABET)
              for w in words), "Invalid spelling")
        if kind in ("bn", "en"):
            check(len(words) == 1 and not panel.k.digits(words[0])
                  and all(c.isascii() == (kind == "en") for c in words[0])
                  and int(t.spacing.family(words[0])[:2], 16) in BANDS[split], "Invalid compound")
            continue
        for text, (n, leading, first) in zip(words, old.specs(row), strict=True):
            raw = panel.k.digits(text)
            check(len(raw) == n and raw.startswith("0") == leading and raw[int(leading)] != "0"
                  and in_band(split, raw) and text == old.token(row, old.spell(raw, row["script"], first)),
                  "Invalid digit spelling")
        if kind == "pair":
            check(in_band(split, "".join(map(panel.k.digits, words))), "Invalid concatenated number")
        if kind != "single":
            continue
        n, i, char = row["length"], row["slot"], row["letter"]
        items = dict(views(row))
        digits, code = items["digits"][0], items["letter"][0]
        check(0 <= i < n and len(digits) == len(code) == n and char in ascii_letters and code[i] == char
              and code[:i]+code[i+1:] == digits[:i]+digits[i+1:]
              and in_band(split, panel.k.digits(code)), "Invalid single-letter substitution")
        position = "first" if i == 0 else ("last" if i == n-1 else "interior")
        if position == "interior":
            inside[n][i] += 1
        cell = tuple(row[k] for k in FACTORS[:6])
        grid[cell] += 1
        quality[cell, row.get("quality")] += 1
        starts[cell, row["first"]] += 1
        slots[cell, n, position] += 1
        letters[char] += 1
        lengths[str(n)] += 1
        positions[position] += 1
        cases["upper" if char.isupper() else "lower"] += 1
    n, repeats = COUNTS[split]["single"], REPEATS[split]
    check(groups == COUNTS[split] and grid == {cell: repeats for cell in cells(split)}, "Incomplete source grid")
    captures = {None: 6, 52: 3, 82: 3} if split == "train" else {None: 2}
    for cell in grid:
        script = cell[3]
        check(all(quality[cell, q] == m for q, m in captures.items()), "Unbalanced capture schedule")
        check(all(starts[cell, s] == repeats//2 for s in SCRIPTS[:2]) if script in SCRIPTS[2:]
              else starts[cell, script] == repeats, "Unbalanced first scripts")
        check(balanced({s: sum(slots[cell, k, s] for k in LENGTHS) for s in POSITIONS}, POSITIONS)
              and balanced({k: sum(slots[cell, k, s] for s in POSITIONS) for k in LENGTHS}, LENGTHS),
              "Unbalanced cell")
    check(balanced(letters, ascii_letters) and balanced(lengths, map(str, LENGTHS))
          and balanced(positions, POSITIONS) and cases == {"upper": n//2, "lower": n//2}
          and all(balanced(inside[k], range(1, k-1)) for k in LENGTHS), "Unbalanced substitutions")
    total = len(sources)+2*n
    images = total if split == "train" else 2*total
    check(images == COUNT[split], "Wrong image count")
    return dict(groups=groups.total(), cells=len(grid), per_cell=repeats, views=total, captures=images,
                counts=dict(groups), letters=dict(letters), positions=dict(positions), lengths=dict(lengths),
                cases=dict(cases), proposals=sum(r["attempts"] for r in sources),
                max_attempts=max(r["attempts"] for r in sources))


def center_x(row, word):
    """Locate the letter from the renderer's run origins and advances, without finding ink in an image.

    Reuse stamp's maximal language runs. The left edge of the scaled union
    is the smallest scaled left edge of any run, since scaling is monotone.
    Account for kerning into the letter by measuring through its end.
    """
    text, index = word["text"], row["slot"]
    check(text[index] == row["letter"], "Wrong center target")
    runs = []
    cursor, offset, center = 0., 0, None
    for latin, chars in groupby(text, str.isascii):
        part, lang = "".join(chars), "en" if latin else "bn"
        font = prior.cr.font(lang, row["face"], row["size"])
        data, (x, _) = font.getmask2(part, mode="L", anchor="ls", language=lang)
        mask = Image.frombytes("L", data.size, bytes(data))
        runs.append((round(cursor)+x, mask))
        if offset <= index < offset+len(part):
            end = font.getlength(part[:index-offset+1], language=lang)
            center = round(cursor)+end-font.getlength(text[index], language=lang)/2
        cursor += font.getlength(part, language=lang)
        offset += len(part)
    peak = max(m.getextrema()[1] for _, m in runs)
    scale = [min(row["contrast"], round(i*row["contrast"]/peak)) for i in range(256)]
    trim = min(x+m.point(scale).getbbox()[0] for x, m in runs)
    left, _, right, _ = word["box"]
    result = left+center-trim
    check(left <= result < right and 1 <= int(result//4) <= 126, "Unusable letter center")
    return result


def render(row):
    """Render every view with unchanged group, style, paper and jitter."""
    outputs = prev.render(row)
    if row["kind"] == "single":
        # The two old views come from the same inherited amount renderer.
        letter = dict(row, kind="letter", texts=dict(views(row))["letter"])
        (proof, staged), = prev.render(letter)
        for ref, _ in staged:
            ref["kind"] = "single"
            if "quality" in row:
                ref["center_x"] = center_x(row, ref["words"][0])
        outputs.append((proof, staged))
    return outputs


def draw(store, sources, pool, used, run):
    """Write the source-side ledger separately from anonymous observations."""
    refs, ledger = [], []
    for start in range(0, len(sources), 384):
        for outputs in run(render, sources[start:start+384]):
            for proof, staged in outputs:
                if proof["ink"]:
                    for tag, digest in zip(("ink", "compact_ink"), proof["ink"], strict=True):
                        prior.remember(tag, digest, pool, used)
                for ref, raw in staged:
                    prior.remember("images", ref["id"], pool, used)
                    prior.remember("pixels", proof["captures"][ref["capture"]]["pixels"], pool, used)
                    check(store.save("inputs/"+ref["img"], raw) == ref["id"], "Changed PNG")
                    refs.append(ref)
                ledger.append(proof)
    return sorted(refs, key=lambda r: r["id"]), ledger


def inventories(split, counts, used):
    n = counts["views"]-counts["counts"].get("blank", 0)
    fixed = dict(train=(22528, 32852, 358520, 168960), fit=(1875, 2728, 29847, 14080),
                 dev=(3038, 3902, 41538, 21888))[split]
    expected = dict(groups=counts["groups"], labels=n, ink=n, compact_ink=n, images=counts["captures"],
                    pixels=counts["captures"], **dict(zip(("families", "values", "aliases", "words"), fixed)))
    check({k: len(v) for k, v in used.items()} == expected and used["values"] <= used["aliases"]
          and used["labels"] <= used["words"], "Incomplete inventory")
    return expected


def scripts():
    protocol = Path(__file__).resolve().parents[1]/"finetune/printed_words/LETTER100.md"
    return {**prev.scripts(), protocol.name: ink.digest(protocol), Path(__file__).name: ink.digest(Path(__file__))}


def make(lab, out, verify=False, workers=4):
    """Generate all three stages before any training. Verify mode compares bytes in place."""
    out = Path(out)
    check(type(workers) is int and 1 <= workers <= 4 and type(verify) is bool, "Invalid workers or mode")
    check(out.resolve() == out.absolute() and not any((p/".git").exists() for p in (out, *out.parents)),
          "Indirect or in-repository destination")
    private(out.parent, True)
    if verify:
        private(out, True)
    else:
        check(not os.path.lexists(out), "Expected an unused destination")
    code = scripts()
    pool, lists, pins = history(lab)
    rows, used, counts = {}, {}, {}
    for split in PLANS:
        rows[split], used[split] = plan(split, pool)
        counts[split] = coverage(split, rows[split])
        check(sha256(t.encoded(rows[split])).hexdigest() == PLANS[split], "Changed source roster")
    prev.history91.disjoint(used)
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
            check(len(ledger) == counts[s]["views"] and len(refs) == COUNT[s], "Incomplete source ledger")
            blind = [{k: ref[k] for k in ink.KEYS} for ref in refs]
            for name, data in (("manifest.jsonl", refs), ("hashes.jsonl", ledger),
                               ("inputs/manifest.jsonl", blind)):
                files[s][name] = store.save(name, t.encoded(data))
            for tag, values in used[s].items():
                name = tag+".sha256"
                files[s][name] = store.save(name, "".join(v+"\n" for v in sorted(values)).encode())
            check(ink.manifest(out/s/"inputs", files[s]["inputs/manifest.jsonl"]) == blind,
                  "Invalid blind inventory")
    prev.history91.disjoint(used)
    check(code == scripts(), "Generator changed during build")
    result = {}
    for s, store in stores.items():
        result[s] = dict(inputs_sha256=files[s]["inputs/manifest.jsonl"], manifest_sha256=files[s]["manifest.jsonl"],
                         counts=counts[s], keys=inventories(s, counts[s], used[s]))
        overlap = prev.exposure(used[s], lists)
        check(Counter(overlap.values()) == {0: 193, None: 11}, "Changed historical comparability")
        doc = dict(version=VERSION, split=s, plan=PLANS[s], guard=GUARD, exclusions=pins, overlap=overlap,
                   files=files[s], scripts=code, runtime=prior.runtime(), fonts=fonts, **result[s])
        result[s]["summary_sha256"] = store.save("summary.json", t.encoded([doc]))
        store.finish()
        prior.check_tree(out/s, files[s])
    return result


def align(root, sources, ledger, refs, blind):
    """Check every anonymous identity and join to one group, view, capture and target."""
    expected = {}
    cursor = iter(ledger)
    for row in sources:
        quality = row.get("quality")
        captures = (("original" if quality is None else f"jpeg{quality}"),) if "quality" in row else old.CAPTURES
        for view, texts in views(row):
            proof = next(cursor, None)
            check(proof and (proof["group"], proof["view"]) == (row["group"], view)
                  and set(proof["captures"]) == set(captures) and bool(proof["ink"]) == bool(texts),
                  "Misaligned source ledger")
            for name, record in proof["captures"].items():
                digest = record["png"]
                check(digest not in expected and (record["jpeg"] is None) == (name == "original"),
                      "Duplicate capture or wrong encoding")
                expected[digest] = row, view, texts, name, proof
    check(next(cursor, None) is None and len(expected) == len(blind) == len(refs)
          and [i["id"] for i in blind] == sorted(expected), "Unordered or missing capture")
    boxes = {}
    for ref, item in zip(refs, blind, strict=True):
        source, view, texts, name, proof = expected[item["id"]]
        training_letter = view == "letter" and "quality" in source
        keys = {*ink.KEYS, "kind", "group", *FACTORS, "view", "capture", "words"}
        if training_letter:
            keys.add("center_x")
        words, group = ref["words"], source["group"]
        check(ref.keys() == keys and {k: ref[k] for k in ink.KEYS} == item
              and (ref["view"], ref["capture"]) == (view, name)
              and all(type(ref[k]) is type(source[k]) and ref[k] == source[k] for k in ("kind", "group", *FACTORS))
              and [w["text"] for w in words] == texts and all(w.keys() == {"box", "text"} for w in words)
              and boxes.setdefault((group, view), words) == words, "Changed reference or identity")
        for word in words:
            x, y, u, v = word["box"]
            check(all(type(i) is int for i in word["box"]) and 10 <= x < u <= 502 and 10 <= y < v <= 70,
                  "Invalid word bounds")
        if training_letter:
            check(type(ref["center_x"]) is float and ref["center_x"] == center_x(source, words[0]),
                  "Changed training center")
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
    """Read only the requested split. Call on fit or development after sealing observations."""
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
          and len(doc["exclusions"]) == 204 and key(t.render.encode(doc["exclusions"])) == GUARD == doc["guard"]
          and doc["overlap"].keys() == doc["exclusions"].keys()
          and Counter(doc["overlap"].values()) == {None: 11, 0: 193}
          and doc["inputs_sha256"] == files["inputs/manifest.jsonl"]
          and doc["manifest_sha256"] == files["manifest.jsonl"], "Changed panel protocol")
    prior.check_tree(root, names)
    for name, digest in files.items():
        private(root/name)
        check(ink.digest(root/name) == digest, "Changed metadata")
    sources, ledger, refs = ([json.loads(line) for line in (root/name).read_bytes().splitlines()]
                             for name in ("sources.jsonl", "hashes.jsonl", "manifest.jsonl"))
    check(coverage(split, sources) == doc["counts"] and len(refs) == COUNT[split], "Changed source counts")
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
