"""New #63 development fields. No model access or prior sample/label file reads."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import groupby, product
import json
import os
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
