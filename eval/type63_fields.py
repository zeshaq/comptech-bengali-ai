"""New #63 development fields. No model access or prior sample/label file reads."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import groupby, product
from pathlib import Path
from random import Random
from string import ascii_letters, digits
import sys

import numpy as np
from PIL import Image, ImageChops, features

if __package__:
    from . import print_spacing59_keys as prior
else:
    import print_spacing59_keys as prior

old = prior.prior.fields
ink, check, key, encode = old.ink, old.CHECK, old.key, old.encode
VERSION = "type63-dev-1"
PLAN = "eee92bcd9c7b1b9dd74cef408b8c6229abababa97ed3638207f640d4fb531feb"
BANDS = dict(train=range(112), dev=range(128, 240))
LATIN = ("NotoSans", "NotoSerif", "Lato", "LiberationSerif")
BENGALI = ("NotoSansBengali", "NotoSerifBengali")
WEIGHTS = ("Regular", "Bold")
VIEWS = ("number", "adjacent", "remote", "four")
WIDTHS = ("natural", "condensed")
ALPHABET = frozenset(ascii_letters+digits+old.vocabulary.BN_DIGITS)
EXTRA = {
    "spacing59-train/aliases.sha256": "069847f2bee3763f0b3e5035280a3865f7c57bd4829fa640df86bb58237c2435",
    "spacing59-train/families.sha256": "5313b4afe0b6f65f51a45d38f4cd9bc08cd30952b8fd9d518ba1921039e10aff",
    "spacing59-train/images.sha256": "451527cf2645939f52a550a8e4e6b33c0131ddcf30beddc316b56644050a4ed4",
    "spacing59-train/labels.sha256": "0b29359473b57ddf13fac62d6119cd03f0f7be7c080cb7a6bccdb95244166f9a",
    "spacing59-train/pixels.sha256": "3eb225fa1866df07b4dbf8e43d544ede24971578c7a03aa5a3935fcd5810b4f2",
    "spacing59-train/values.sha256": "eb7353daf38d925b613f040482b6a94bf09195ba30e7485b57930ea7f7b4818c",
    "spacing59-train/words.sha256": "3dde0c9f8b165444c2ab7e39a9766ad3db353cde78bf597cb7d8a42e536ca0d1",
    "spacing59-dev/aliases.sha256": "e5eee9cc8110b8893087d1ed095120bd0b3136377c48bba3be48934fe36f252d",
    "spacing59-dev/families.sha256": "0628907633ed1690ae34b940bfaecf8701daec2e9e000b50f5b94b169f318a4f",
    "spacing59-dev/images.sha256": "3a13cb1b13c934ba20847a417b6cb487bcb71b33265f14c79703a6aee79cc949",
    "spacing59-dev/labels.sha256": "2791e4244a663c65e9a97ddbaf16ad2a552e65dc8cdeb971ef9c63456592042d",
    "spacing59-dev/pixels.sha256": "263902da863f4c1664e0735ff9e929c22594ede8b260066c34a2f75f6ed97db3",
    "spacing59-dev/values.sha256": "c799545c4683e341d67b7c0571a4f4265115d7e8c0f97d7968432a06e8caa6f4",
    "spacing59-dev/words.sha256": "bf55ec87cf49f20d04e2c1c6720d3eaa186091867d2e54ac8a54521cae028c0c",
    "grid62/families.sha256": "2983f7913a28917471a10b71480df3fabc863a76e905a3810a7d0508a2ceb58e",
    "grid62/images.sha256": "426eb37545450bfd4f52622ec7919e3525fc5dd126b44f59cd683c9ca0bc87fd",
    "grid62/labels.sha256": "8a71386b86216ead0dd8666864a80b1d6eeddd5519529c98e03bcedb02aa5f12",
    "grid62/values.sha256": "2f3d412db3455514c02f3aec8b23a827335102f4a39884e27d7f6b7f652af78e",
    "grid62/words.sha256": "81e1bd5a819bf91aa3cce629808dd8a9a47fcda7bb78ade607d086bd0738f8a5"
}
GUARD = key(encode(dict(prior.PINS, **EXTRA)))


def history(lab):
    """Read only SHA-256 inventories. No previous plan or earlier rendering is required."""
    check(GUARD == "0ed50dc8258acc8a389edcf7b121128e22a877a16eed94d56f36804ce77929fd",
          "Changed historical inventories")
    lab = Path(lab)
    pool = prior.guards(lab)
    for name, pin in EXTRA.items():
        values, _ = prior.t.sy.exclusions([lab/name], pin)
        pool[Path(name).stem].update(values)
    pool.setdefault("crops", set())
    return pool


def keys(label):
    """Text inventory for one field. The family collapses case, letters and zero padding."""
    raw = old.numeric(label)
    check(0 < len(raw) <= 24 and set(label) <= ALPHABET, "Expected a digit-bearing alphanumeric label")
    token = "".join(c for c in label if c.isdecimal())
    words = {key(v) for base in (label, token)
             for form in (base, base.upper(), base.lower(), base.title())
             for v in (form, form.translate(old.ASCII), form.translate(old.BENGALI))}
    return dict(labels={key(label)}, words=words, families={old.family(label)},
                values=old.values(label), aliases={key(v) for v in prior.aliases(raw)})


def admissible(label, pool, split):
    """Require both literal and stripped decimal bands and reject zero-padded aliases."""
    band = BANDS[split]
    if type(label) is not str or not set(label) <= ALPHABET or not 0 < len(old.numeric(label)) <= 24:
        return False
    if any(int(v[:2], 16) not in band for v in old.values(label)):
        return False
    text = keys(label)
    if any(text["aliases"] & pool[k] for k in ("aliases", "values")) or text["families"] & pool["families"]:
        return False
    spellings = text["words"] | text["aliases"]
    spellings.update(key(v.translate(old.BENGALI)) for v in prior.aliases(old.numeric(label)))
    return not any(spellings & pool[k] for k in ("words", "labels"))


def inventory():
    return {k: set() for k in ("values", "aliases", "families", "words", "labels", "images", "pixels", "crops")}


def merge(dest, source):
    for name, values in source.items():
        dest[name].update(values)


def letters(rng):
    """A complete mixed-case alphabet each cycle, offset for each distinct edit."""
    pool = "".join("".join(pair) for pair in zip(*[rng.sample(ascii_letters[i:i+26], 26) for i in (0, 26)]))
    return ["".join(pool[(i+d) % 52] for d in (0, 7, 16, 35)) for i in range(480)]


def layout(rng, script, n, role, bn_focus):
    """Return the protected position, the four edited slots and per-position script."""
    flags = old.scripts(script, n, False)
    step = -1 if role == "left" else 1
    # Near a block boundary the preserved prefix may consume all same-script
    # remote slots. Sample only from positions permitting the paired edit.
    focus = rng.choice([p for p in range(3, n-1)
                        if any(abs(i-p) > 1 and flags[i] == flags[p+step] for i in range(2, n))])
    adjacent = focus + step
    if script in ("alternating", "block") and flags[focus] != bn_focus:
        flags = [not v for v in flags]
    eligible = [i for i in range(2, n) if abs(i-focus) > 1]
    remote = rng.choice([i for i in eligible if flags[i] == flags[adjacent]])
    common, extra = rng.sample([i for i in eligible if i != remote], 2)
    slots = [common, adjacent, remote, extra]
    check({v for j, v in enumerate(flags) if j not in slots} == set(flags), "Lost a numeric script")
    return focus, slots, flags


def design():
    rng = Random(VERSION+"/factors")
    deck = letters(rng)
    rng.shuffle(deck)
    rows = []
    for script, value, n in product(old.SCRIPTS, range(10), (11, 12, 13)):
        styles = list(product((25, 39), (24, 120)))
        leading = [True, False, False, False]
        sides = ["left", "right"]*2
        retained = ["adjacent", "remote"]*2
        focus_scripts = [True, False]*2
        for factors in (styles, leading, sides, retained, focus_scripts):
            rng.shuffle(factors)
        for latin, bengali in product(WEIGHTS, repeat=2):
            role = sides.pop()
            focus, slots, flags = layout(rng, script, n, role, focus_scripts.pop())
            size, tone = styles.pop()
            rows.append(dict(script=script, role=role, length=n, leading=leading.pop(), focus=focus,
                             protected=value, slots=slots, bengali=flags, letters=deck.pop(), size=size,
                             ink=tone, latin_weight=latin, bengali_weight=bengali, retained=retained.pop()))
    rng.shuffle(rows)
    return [dict(row, group=key(f"{VERSION}/{i}")) for i, row in enumerate(rows)]


def edits(row):
    common, near, far, extra = row["slots"]
    a, b, c, d = row["letters"]
    left, right = (b, c) if row["retained"] == "adjacent" else (c, b)
    return dict(number={}, adjacent={common: a, near: b}, remote={common: a, far: b},
                four={common: a, near: left, far: right, extra: d})


def variants(row, raw):
    original = [c.translate(old.BENGALI) if flag else c for c, flag in zip(raw, row["bengali"], strict=True)]
    return {view: "".join(changes.get(i, c) for i, c in enumerate(original))
            for view, changes in edits(row).items()}


def sample(row, pool, used, attempt=0):
    """Draw whole four-label groups. Test cheap decimal bands before checking aliases."""
    rng = Random(row["group"]+"/source/"+str(attempt))
    n = row["length"]
    omitted = list(edits(row).values())
    for trial in range(1, 100001):
        raw = list(("0" if row["leading"] else "") +
                   str(rng.randrange(10**(n-int(row["leading"])-1), 10**(n-int(row["leading"])))))
        raw[row["focus"]] = str(row["protected"])
        seen = set()
        for slots in omitted:
            seq = "".join(c for i, c in enumerate(raw) if i not in slots)
            nums = {key(seq), key(seq.lstrip("0"))}
            if (not all(int(d[:2], 16) in BANDS["dev"] for d in nums)
                    or nums & used["values"] or nums & seen):
                break
            seen.update(nums)
        else:
            labels = variants(row, raw)
            if all(admissible(s, pool, "dev") for s in labels.values()):
                for text in labels.values():
                    merge(used, keys(text))
                return dict(row, labels=labels, trial=trial, attempt=attempt)
    raise ValueError("Decimal sampling exhausted")


def plan(pool):
    used = inventory()
    rows = [sample(spec, pool, used) for spec in design()]
    check(len(rows) == 480 and len(used["labels"]) == len(used["families"]) == 1920
          and len(used["values"]) == 2400, "Unexpected group or numeric key counts")
    check(sha256(packed(rows)).hexdigest() == PLAN, "Development plan changed")
    return rows, used


def packed(rows):
    return "".join(encode(row)+"\n" for row in rows).encode()


def summary(rows):
    counts = Counter(groups=len(rows), proposals=sum(r["trial"] for r in rows))
    for r in rows:
        counts.update((r["script"], r["role"], "retained_"+r["retained"], "length_"+str(r["length"]),
                       "size_"+str(r["size"]), "ink_"+str(r["ink"]), "focal_"+str(r["protected"])))
        counts.update(leading=int(r["leading"]), bengali_focus=int(r["bengali"][r["focus"]]))
    return dict(counts)


class Redraw(Exception):
    """Only declared quality exclusions may replace a complete group."""


def faces(row, label):
    active = {c in old.vocabulary.BN_DIGITS for c in label}
    latin = [f"{f}-{row['latin_weight']}" for f in LATIN] if False in active else [None]
    bengali = [f"{f}-{row['bengali_weight']}" for f in BENGALI] if True in active else [None]
    return product(latin, bengali)


def shape(label, face, bengali_face, size):
    """RAQM within actual font runs. Keep fractional advances until placing each run."""
    cursor, start = 0., 0
    runs, pieces = [], []
    for bengali, chars in groupby(label, lambda c: c in old.vocabulary.BN_DIGITS):
        segment = "".join(chars)
        name = bengali_face if bengali else face
        f = old.font(name, size, bengali)
        lang = "bn" if bengali else "en"
        data, (x, y) = f.getmask2(segment, mode="L", anchor="ls", language=lang)
        mask = Image.frombytes("L", data.size, bytes(data))
        box = mask.getbbox()
        if not box or mask.getextrema()[1] < 128:
            raise Redraw("invisible_run")
        end = start+len(segment)
        runs.append(dict(start=start, end=end, font=name))
        pieces.append((mask.crop(box), round(cursor)+x+box[0], y+box[1]))
        cursor += f.getlength(segment, language=lang)
        start = end
    return runs, pieces


def measure(image, bg, label):
    """Observe from pixels exactly as a known field, independent of the reference box."""
    delta = ImageChops.difference(image, bg)
    box = delta.getbbox()
    if (not box or min(*box[:2], image.width-box[2], image.height-box[3]) < 4
            or delta.getextrema()[1] < 90):
        raise Redraw("faint_or_clipped")
    line = ink.Line.observe(np.asarray(image))
    if not line.extent or not old.located(line.extent, box):
        raise Redraw("extent")
    x, y, u, v = line.extent
    crop, frames = line.word(line.extent)
    width = round((u-x)*28/(v-y))
    normalized = min(248, max(16, width))
    check(frames == (normalized+11)//4, "Changed normalization")
    if frames < len(label)+sum(a == b for a, b in zip(label, label[1:])):
        raise Redraw("ctc_frames")
    return dict(words=[dict(text=label, box=list(box))], extent=list(line.extent), natural_width=width,
                normalized_width=normalized, frames=frames, crop_sha256=sha256(crop.tobytes()).hexdigest())


def render(row):
    """Keep paper, baseline, left origin and canvas common before horizontal condensation."""
    shapes = []
    shared = {k: row[k] for k in ("group", "script", "size", "ink", "latin_weight", "bengali_weight",
                                  "focus", "role", "leading", "retained")}
    for view, slots in edits(row).items():
        label = row["labels"][view]
        for face, bn_face in faces(row, label):
            runs, pieces = shape(label, face, bn_face, row["size"])
            meta = dict(shared, label=label, view=view, neighbor=row["slots"][1], slots=list(slots),
                        face=face, bengali_face=bn_face, runs=runs, kind="code", blank=False)
            shapes.append((meta, pieces))
    pieces = [p for _, runs in shapes for p in runs]
    rng = Random(row["group"])
    x0 = rng.randint(9, 17)-min(x for _, x, _ in pieces)
    baseline = rng.randint(9, 17)-min(y for _, _, y in pieces)
    w = x0+max(x+m.width for m, x, _ in pieces)+rng.randint(9, 17)
    h = baseline+max(y+m.height for m, _, y in pieces)+rng.randint(9, 17)
    check(w <= 2048 and h <= 256, "Unexpected page dimensions")
    bg = Image.new("L", (w, h), rng.randint(231, 253))
    fields = []
    for meta, runs in shapes:
        image = bg.copy()
        for mask, x, y in runs:
            left, top = x0+x, baseline+y
            image.paste(row["ink"], (left, top, left+mask.width, top+mask.height), mask)
        fields.append((meta, image, measure(image, bg, meta["label"])))
    target = round(.85*min(info["normalized_width"] for _, _, info in fields))
    for meta, image, info in fields:
        x, y, u, v = info["extent"]
        scaled = round(w*target*(v-y)/(28*(u-x)))
        check(0 < scaled < w, "Invalid compression")
        condensed = bg.copy()
        condensed.paste(image.resize((scaled, h), Image.Resampling.BILINEAR), ((w-scaled)//2, 0))
        reduced = measure(condensed, bg, meta["label"])
        if 20*reduced["normalized_width"] > 19*info["normalized_width"]:
            raise Redraw("width")
        for mode, field, metrics, strip in zip(WIDTHS, (image, condensed), (info, reduced), (w, scaled), strict=True):
            data = BytesIO()
            field.save(data, format="PNG")
            raw = data.getvalue()
            digest = sha256(raw).hexdigest()
            pixels = sha256(f"{w}x{h}\0".encode()+field.tobytes()).hexdigest()
            ref = dict(meta, **metrics, width_mode=mode, target_width=target, strip_width=strip,
                       width=w, height=h, baseline=baseline, pixel_sha256=pixels,
                       id=digest, image_sha256=digest, img=digest+".png")
            yield ref, raw


def accept(row, pool, used):
    """Atomic reservation. Check all four edited values and every rendered setting."""
    seen = inventory()
    for label in row["labels"].values():
        check(admissible(label, pool, "dev") and not admissible(label, pool, "train"),
              "Changed decimal ownership")
        merge(seen, keys(label))
    check(len(seen["labels"]) == len(seen["families"]) == 4
          and all(not seen[k] & used[k] for k in seen), "Repeated decimal value or spelling")
    output = []
    for ref, raw in render(row):
        for k, prop in (("images", "image_sha256"), ("pixels", "pixel_sha256"), ("crops", "crop_sha256")):
            pin = ref[prop]
            if pin in pool[k] or pin in seen[k] or pin in used[k]:
                raise Redraw(k)
            seen[k].add(pin)
        output.append((ref, raw))
    expected = {"ascii": 32, "bengali": 52, "alternating": 64, "block": 64}
    check(len(output) == expected[row["script"]], "Incomplete typography group")
    merge(used, seen)
    return output


def accepted(requested, pool, reserved, used, rejected):
    """Redraw the digits only. Never reuse even a failed source's planned decimal keys."""
    for attempt in range(32):
        row = requested if not attempt else sample(requested, pool, reserved, attempt)
        try:
            return row, accept(row, pool, used)
        except Redraw as why:
            rejected.append(dict(source=row, reason=str(why)))
    raise ValueError("Quality exclusions exhausted a group")


def coverage(rows, refs):
    counts = summary(rows)
    counts["digits"] = dict(Counter(str(int(c)) for r in rows for c in r["labels"]["number"]))
    counts["letters"] = dict(Counter(c for r in rows for c in r["letters"]))
    for column in ("face", "bengali_face", "view", "script"):
        counts[column] = dict(Counter(r[column] or "absent" for r in refs))
    for mode in WIDTHS:
        group = [r for r in refs if r["width_mode"] == mode]
        widths = [r["normalized_width"] for r in group]
        counts[mode] = dict(count=len(group), min_width=min(widths), max_width=max(widths),
                            above_cap=sum(r["natural_width"] > 248 for r in group),
                            min_frames=min(r["frames"] for r in group))
    return counts


def stage(lab, root, verify=None):
    """Use the same private, exclusive write or full byte-for-byte replay as study 59."""
    if __package__:
        from . import print_spacing59 as staging
    else:
        import print_spacing59 as staging
    if verify is not None:
        old.private(root)
        check(sha256(old.read(root/"summary.json")).hexdigest() == verify, "Changed summary")
    hb = old.preflight()
    pool = history(lab)
    requested, reserved = plan(pool)
    store = staging.Storage(root, "inputs", verify is not None)
    used = inventory()
    realized, rejected, refs = [], [], []
    for row in requested:
        source, records = accepted(row, pool, reserved, used, rejected)
        realized.append(source)
        for ref, raw in records:
            store.save("inputs/"+ref["img"], raw)
            refs.append(ref)
    refs.sort(key=lambda r: r["id"])
    check(len(refs) == 25440 and len(used["families"]) == len(used["labels"]) == 1920
          and all(not (v & pool[k]) for k, v in used.items()), "Stage overlap or incomplete coverage")
    blind = [{k: r[k] for k in ink.KEYS} for r in refs]
    files = {name: store.save(name, packed(data)) for name, data in (
        ("sources.jsonl", requested), ("realized.jsonl", realized), ("rejected.jsonl", rejected),
        ("manifest.jsonl", refs), ("inputs/manifest.jsonl", blind))}
    check(ink.manifest(root/"inputs", files["inputs/manifest.jsonl"]) == blind, "Blind order changed")
    lists = {k: store.save(k+".sha256", old.lines(sorted(v))) for k, v in used.items()}
    modules = (prior, prior.prior, old, prior.t, prior.t.sy, old.vocabulary, ink, staging, staging.previous)
    sources = [Path(__file__), *(Path(m.__file__) for m in modules)]
    doc = dict(version=VERSION, split="dev", count=len(refs), groups=len(realized), guard=GUARD,
               coverage=coverage(realized, refs), redraws=dict(Counter(r["reason"] for r in rejected)),
               python=sys.version.split()[0], pillow=old.pillow, numpy=np.__version__, harfbuzz=hb,
               raqm=features.version("raqm"), freetype=features.version("freetype2"),
               fonts=old.FONTS, notices=old.NOTICES, scripts={p.name: ink.digest(p) for p in sources},
               plan_sha256=PLAN, inputs_sha256=files["inputs/manifest.jsonl"],
               manifest_sha256=files["manifest.jsonl"], files=files, lists=lists,
               counts={k: len(v) for k, v in used.items()})
    pin = store.save("summary.json", packed([doc]))
    store.finish()
    return dict(count=len(refs), summary_sha256=pin, inputs_sha256=doc["inputs_sha256"],
                manifest_sha256=doc["manifest_sha256"], redraws=doc["redraws"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", metavar="SUMMARY_SHA256")
    args = parser.parse_args()
    print(encode(stage(args.lab, args.root, args.verify)))
