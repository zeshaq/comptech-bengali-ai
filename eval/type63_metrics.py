"""Paired development comparisons for study 63. No inference or training.

score(root, pin, paths, *, pins, arms) accepts a frozen type63-dev folder
and two {arm: {integer seed: path / SHA-256}} maps. The caller binds the
models, generation settings and runtime receipts. Output is aggregate only.

Primary = natural/multi. Within each source, average literal located
correctness across adjacent, remote and four, all active faces and three
readers. Average these means equally across sources, with paired percentile
intervals from the same 2,000 whole-source draws throughout. Counts of
gains and losses use individual matched readings. For subsets use only
represented sources, retaining the original draws and counting nonempty
draws. These intervals condition on the three fixed readers and generator.

Each source_width stratum uses the *natural counterpart's* measured 28 px
projection before the 248 px clamp. Actual face and font weight are active
only when their glyphs occur. Weights vary between sources. Other matched
contrasts hold the remaining settings fixed. The moved letter changes two
positions. Font swaps and letter changes can affect measured crop widths.

Extent changes compare observed boxes to the known-field ink rectangle.
Leading exact/value inspect the initial character even on short answers.
Digit and letter position counts mark unequal-length answers unaligned.
Equal length cannot exclude offsetting insertions and deletions. Focal exact
uses all opportunities, counting unaligned positions as failures. Whole-field
script_only preserves all other characters. High uses the raw whole-field
CTC score at or above .99. No prediction is corrected, dropped or routed.
"""
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from . import type63_fields as panel
else:
    import type63_fields as panel

old, check = panel.old, panel.check
PACK = "36175306e4e73f48d1ac49a5ca0805b18b1c4ce1237c89524ec4d1f3363570b0"
ARMS = ("noto", "diverse")
SEEDS = (1217, 1218, 1219)
DRAWS, PCG = 2000, 6301
PRIMARY = "natural/multi"
HIGH = Decimal(".99")
FEATURES = (
    "exact", "located", "misplaced", "no_box", "empty", "wrong_length", "extent_changed", "script_only",
    "letter_to_digit", "digit_to_letter",
    "digits_exact", "digits_value", "script_change", "leading", "leading_exact", "leading_value",
    "dropped_zero_only", "focal_exact", "focal_value", "focal_crossed", "focal_unaligned",
    "letters", "letters_unaligned", "letters_exact", "case_changes", "letters_to_digit",
    "single_letter_change", "single_case_change", "single_letter_to_digit", "single_digit_change",
    "high", "high_wrong", "high_script_only",
    *(s+"_"+k for s in ("ascii", "bengali") for k in
      ("digits", "unaligned", "exact", "crossed", "crossed_value_error", "same_script_wrong", "nondigit")),
)
EXACT, FOCAL = FEATURES.index("exact"), FEATURES.index("focal_exact")


def crossed(a, b):
    return a.isdecimal() and b.isdecimal() and a.isascii() != b.isascii()


def digits(text):
    return "".join(c for c in text if c.isdecimal())


def events(ref, words):
    """Use the field path's one-box validation, half-IoU rule and literal endpoint."""
    base = old.events(ref, words)
    gold = ref["label"]
    text = words[0]["text"] if base["located"] else ""
    high = bool(words) and words[0]["score"] >= HIGH
    aligned = len(text) == len(gold)
    p = ref["focus"]
    a, b = gold[p], text[p] if aligned else ""
    want, got = digits(gold), digits(text)
    zero = ref["leading"]
    c = dict.fromkeys(FEATURES, 0)
    for name in ("exact", "located", "misplaced", "no_box", "empty", "wrong_length", "script_only",
                 "letter_to_digit", "digit_to_letter"):
        c[name] = base[name]
    c.update(extent_changed=bool(words) and words[0]["box"] != ref["extent"],
             digits_exact=want == got, digits_value=want.translate(old.ASCII) == got.translate(old.ASCII),
             leading=zero, leading_exact=zero and text[:1] == gold[0],
             leading_value=zero and text[:1] in ("0", "০"), dropped_zero_only=zero and text == gold[1:],
             focal_exact=a == b, focal_value=a.translate(old.ASCII) == b.translate(old.ASCII),
             focal_crossed=crossed(a, b), focal_unaligned=not aligned,
             high=high, high_wrong=high and not base["exact"], high_script_only=high and base["script_only"])
    lone = aligned and sum(a != b for a, b in zip(gold, text)) == 1
    for i, a in enumerate(gold):
        b = text[i] if aligned else ""
        if a.isalpha():
            c["letters"] += 1
            c["letters_unaligned"] += not aligned
            c["letters_exact"] += a == b
            c["letters_to_digit"] += b.isdecimal()
            case = a != b and a.lower() == b.lower()
            c["case_changes"] += case
            if lone and a != b:
                c.update(single_letter_change=1, single_case_change=case, single_letter_to_digit=b.isdecimal())
            continue
        script = "ascii_" if a.isascii() else "bengali_"
        c[script+"digits"] += 1
        if not aligned:
            c[script+"unaligned"] += 1
        elif a == b:
            c[script+"exact"] += 1
        elif not b.isdecimal():
            c[script+"nondigit"] += 1
        elif crossed(a, b):
            c["script_change"] = 1
            c[script+"crossed"] += 1
            c[script+"crossed_value_error"] += int(a) != int(b)
        else:
            c[script+"same_script_wrong"] += 1
        if lone and a != b:
            c["single_digit_change"] = 1
    return c


def pinned(path, expected):
    raw = old.read(Path(path))
    check(sha256(raw).hexdigest() == expected, "Unexpected evidence hash")
    return raw


def references(root, pin):
    root = Path(root)
    check(pin == PACK and not root.is_symlink() and not (root/"inputs").is_symlink(), "Unexpected panel")
    summary = old.parse(pinned(root/"summary.json", pin))
    check(summary["version"] == panel.VERSION and summary["split"] == "dev", "Unexpected source version")
    refs = list(map(old.parse, pinned(root/"manifest.jsonl", summary["manifest_sha256"]).splitlines()))
    blind = pinned(root/"inputs/manifest.jsonl", summary["inputs_sha256"]).splitlines()
    check(len(refs) == summary["count"] == 25440 and len({r["group"] for r in refs}) == 480
          and all(old.parse(raw) == {k: r[k] for k in panel.ink.KEYS} for raw, r in zip(blind, refs, strict=True)),
          "Unexpected band identities or groups")
    return refs


def outcomes(refs, path, pin):
    """Return one integer matrix, with no predictions or reference text in the output."""
    lines = pinned(path, pin).splitlines()
    check(len(lines) == len(refs), "Changed field count")
    values = np.empty((len(refs), len(FEATURES)), dtype=np.int16)
    for i, (ref, raw) in enumerate(zip(refs, lines, strict=True)):
        row = old.parse(raw)
        check(type(row) is dict and row.keys() == panel.ink.KEYS | {"words"}
              and all(type(row[k]) is type(ref[k]) and row[k] == ref[k] for k in panel.ink.KEYS),
              "Changed prediction schema or order")
        counts = events(ref, row["words"])
        values[i] = [counts[k] for k in FEATURES]
    return values


class Bootstrap:
    """One draw matrix shared across models, seeds, conditions and endpoints."""

    def __init__(self, refs):
        groups = sorted({r["group"] for r in refs})
        m = len(groups)
        index = {g: i for i, g in enumerate(groups)}
        self.ids = np.array([index[r["group"]] for r in refs])
        rng = np.random.Generator(np.random.PCG64(PCG))
        draws = rng.integers(0, m, size=(DRAWS, m))
        self.weights = np.array([np.bincount(row, minlength=m) for row in draws])

    def compare(self, indices, before, after):
        """Each input is fields × readers. No resampling or weighting of readers."""
        ids = self.ids[indices]
        check(before.shape == after.shape and before.ndim == 2 and len(ids) == len(before) > 0
              and before.shape[1] >= 1, "Unpaired fields or readers")
        size = self.weights.shape[1]
        total = np.bincount(ids, minlength=size)*before.shape[1]
        present = total > 0

        def counts(x):
            return np.bincount(ids, weights=x.sum(axis=1), minlength=size)[present]

        a, b = counts(before), counts(after)
        n = total[present]
        diff = (b-a)/n
        weights = self.weights[:, present]
        denom = weights.sum(axis=1)
        valid = denom > 0
        samples = (weights*diff).sum(axis=1)[valid]/denom[valid]
        low, high = np.percentile(100*samples, (2.5, 97.5))
        return dict(groups=len(n), n=before.size, before=int(a.sum()), after=int(b.sum()),
                    gained=int((before < after).sum()), lost=int((before > after).sum()),
                    group_up=int((b > a).sum()), group_down=int((a > b).sum()), group_tied=int((a == b).sum()),
                    before_pct=float(100*(a/n).mean()), after_pct=float(100*(b/n).mean()),
                    delta_pp=float(100*diff.mean()), interval_pp=[float(low), float(high)], draws=len(samples))


def categories(ref, natural):
    """Nested under the width mode and multi or number. Use actual, active fonts only."""
    yield "script/"+ref["script"]
    token = ref["label"][ref["focus"]]
    script = "ascii" if token.isascii() else "bengali"
    yield "focus/"+script
    yield "focus/"+script+"/"+str(int(token))
    yield "leading" if ref["leading"] else "no_leading"
    if ref["leading"]:
        yield "leading_script/"+("ascii" if ref["label"][0].isascii() else "bengali")
    yield "source_width/"+("above" if natural > 248 else "at" if natural == 248 else "below")
    for prop, tag in (("face", "latin"), ("bengali_face", "bengali")):
        face = ref[prop]
        if face:
            family, weight = face.split("-")
            yield "face/"+face
            yield "family/"+family
            yield tag+"_weight/"+weight
    if ref["face"] and ref["bengali_face"]:
        yield "faces/"+ref["face"]+"/"+ref["bengali_face"]
        yield "weights/"+ref["latin_weight"]+"/"+ref["bengali_weight"]


def layout(refs):
    """Build paired row indices without inspecting outputs or scores."""
    index = {(r["group"], r["view"], r["width_mode"], r["face"], r["bengali_face"]): i
             for i, r in enumerate(refs)}
    check(len(index) == len(refs), "Repeated font setting")
    scopes, paired, joint = (defaultdict(list) for _ in range(3))
    for (g, v, mode, face, bn), i in index.items():
        kind = "number" if v == "number" else "multi"
        root = mode+"/"+kind
        j = index[g, v, "natural", face, bn]
        natural = refs[j]["natural_width"]
        scopes[root].append(i)
        if kind == "multi":
            scopes[mode+"/"+v].append(i)
        for name in categories(refs[i], natural):
            scopes[root+"/"+name].append(i)
        if mode == "condensed":
            paired[kind+"/condensed-natural"].append((j, i))
        if v == "adjacent":
            remote = index[g, "remote", mode, face, bn]
            paired[mode+"/adjacent-remote"].append((remote, i))
            script = "ascii" if refs[i]["label"][refs[i]["focus"]].isascii() else "bengali"
            paired[mode+"/adjacent-remote/"+script].append((remote, i))
            joint[mode].append((i, remote, index[g, "four", mode, face, bn]))
        if face:
            family, weight = face.split("-")
            if family != "NotoSans":
                j = index[g, v, mode, "NotoSans-"+weight, bn]
                paired[root+"/"+family+"-NotoSans"].append((j, i))
        if bn and bn.startswith("NotoSerifBengali-"):
            j = index[g, v, mode, face, "NotoSansBengali-"+bn.split("-")[1]]
            paired[root+"/NotoSerifBengali-NotoSansBengali"].append((j, i))
    return scopes, paired, joint


def counts(values):
    """Aggregate counts include each observation with its own denominator."""
    v = values.reshape(-1, len(FEATURES))
    return dict(n=len(v), **{k: int(x) for k, x in zip(FEATURES, v.sum(axis=0), strict=True)})


def aggregate(refs, arrays):
    """Matrices have dimensions field × reader × event. Return no example-level data."""
    scopes, pairs, joint = layout(refs)
    sample = Bootstrap(refs)
    check(all(arrays[a].shape == (len(refs), len(SEEDS), len(FEATURES)) for a in ARMS), "Incomplete outcomes")
    included, contrasts, paired = {}, {}, {}
    for name, idx in scopes.items():
        a, b = (arrays[k][idx] for k in ARMS)
        result = dict(counts={ARMS[0]: counts(a), ARMS[1]: counts(b)},
                      exact=sample.compare(idx, a[:, :, EXACT], b[:, :, EXACT]),
                      focal=sample.compare(idx, a[:, :, FOCAL], b[:, :, FOCAL]))
        if name.count("/") == 1:
            result["seeds"] = {s: sample.compare(idx, a[:, j:j+1, EXACT], b[:, j:j+1, EXACT])
                               for j, s in enumerate(SEEDS)}
        included[name] = result
    for name, aligned in pairs.items():
        left, right = np.asarray(aligned).T
        contrasts[name] = {}
        for arm in ARMS:
            x = arrays[arm]
            contrasts[name][arm] = {k: sample.compare(left, x[left, :, col], x[right, :, col])
                                    for k, col in (("exact", EXACT), ("focal", FOCAL))}
    for mode, rows in joint.items():
        slots = np.asarray(rows)
        a, b = (arrays[k][slots, :, EXACT].all(axis=1) for k in ARMS)
        paired[mode] = sample.compare(slots[:, 0], a, b)
    return dict(primary=PRIMARY, arms=ARMS, seeds=SEEDS, draws=DRAWS, pcg64=PCG,
                scopes=included, within=contrasts, joint=paired)


def score(root, pin, paths, *, pins, arms):
    """Positive effects mean Diverse minus Noto. Within-arm keys read 'after-before'."""
    check(tuple(arms) == ARMS, "Unexpected comparison order")
    for mapping in (paths, pins):
        check(set(mapping) == set(ARMS) and all(set(v) == set(SEEDS) and all(type(s) is int for s in v)
              for v in mapping.values()), "Expected both arms and all paired reader seeds")
    refs = references(root, pin)
    arrays = {arm: np.stack([outcomes(refs, paths[arm][s], pins[arm][s]) for s in SEEDS], axis=1)
              for arm in ARMS}
    result = aggregate(refs, arrays)
    main = result["scopes"][PRIMARY]["exact"]
    check(main["n"] == 30240 and main["groups"] == 480 and main["draws"] == DRAWS,
          "Wrong primary denominator")
    return dict(result, stage_sha256=pin, predictions_sha256=pins)
