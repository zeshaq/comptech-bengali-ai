"""Aggregate-only scoring for the two frozen printed retention development panels.

score(dev_manifest, probe_manifest, dev, probe, old) accepts paths to JSONL.
Each new panel maps "parent" to one predictions file and each arm in ARMS
to {1217: path, 1218: path, 1219: path}. Old maps "mixed" (required) and
optionally "homogeneous" and "replay" to such triples for ordinary lines.
The caller separately authenticates checkpoints, runs and transfers.

Ordinary words use the original NFC, geometry-only IoU >= .5 assignment
and ordered complete-line rule. Digit values there ignore non-digits.
Probe answers are literal, including script. A value success requires an
entirely decimal prediction. All measurements include omissions. Counts
of gains and losses in comparisons follow SEEDS, including for errors.

The primary count is dev.runs[arm][str(seed)].retained out of parent_latin.
Probe position requires an equal-length reading with the designated character
correct. all_switches requires every designated edit. numeric counts eligible
decimal references. The "mixed" scope contains the two mixed number views.
Comparison names are right_minus_left and n counts distinct items, not seeds.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from . import printed_evidence as ev
else:
    import printed_evidence as ev

SEEDS = (1217, 1218, 1219)
GROUPS = 256
ARMS = ("control", "latin", "preserve", "both")
DEV = "9f847068d1ac85e4afc03cb011b51ed59bafb01904828fc9591181786dcada2c"
PROBE = "c4d408e95bb5ce20f1bc73cf98401780e4c1ea562e7c80279c868fec5e48ae23"
VIEWS = {"ordinary": ("a", "b"), "lookalike": ("letter", "alternate"),
         "substitution": ("letter", "alternate", "ascii", "bengali"),
         "number": ("ascii", "bengali", "ascii_mixed", "bengali_mixed")}


def references(path, pin):
    raw = ev.read(Path(path))
    ev.require(ev.digest(raw) == pin, "Changed retention references")
    return [ev.parse(line) for line in raw.splitlines()]


def predictions(refs, path, boxes, field):
    """Retain raw Unicode on the probe. An omitted region is distinct from a missing row."""
    rows = []
    for ref, line in zip(refs, ev.read(Path(path)).splitlines(), strict=True):
        item = ev.parse(line)
        ev.require(isinstance(item, dict) and item.keys() == {*ev.IDENTITY, "words"} and
                   all(type(item[k]) is type(ref[k]) and item[k] == ref[k] for k in ev.IDENTITY),
                   "Changed identity or row order")
        words = item["words"]
        ev.require(isinstance(words, list) and len(words) <= (1 if field else 256) and
                   all(ev.valid_word(w, ref["width"], ref["height"]) for w in words),
                   "Malformed or split prediction")
        rows.append(words)
    geometry = [[w["box"] for w in words] for words in rows]
    ev.require(boxes is None or boxes == geometry, "Changed frozen region geometry")
    return rows, geometry


def ordinary(refs, rows, parent=None):
    """Word and line event vectors. Keep the parent-correct Latin cohort fixed."""
    flags = defaultdict(list)
    extras = 0
    for ref, words in zip(refs, rows, strict=True):
        targets = ref["words"]
        if not targets:
            flags["blank_read"].append(bool(words))
            flags["blank_digits"].append(any(ev.digits(w["text"]) for w in words))
            continue
        pairs = ev.match(targets, words)
        assigned = {i: words[j] for j, i in pairs}
        extras += len(words) - len(assigned)
        correct = len(words) == len(targets) and list(assigned) == list(range(len(targets)))
        for i, target in enumerate(targets):
            actual = assigned.get(i)
            answer = ev.nfc(actual["text"]) if actual else ""
            text = target["text"]
            exact = text == answer
            correct &= exact
            latin = ev.script(text) in ("latin", "mixed")
            flags["located"].append(actual is not None)
            flags["word_exact"].append(exact)
            flags["latin_exact" if latin else "non_latin_exact"].append(exact)
            want, got = ev.digits(text), ev.digits(answer)
            if want:
                flags["digit_exact"].append(want == got)
                flags["digit_value"].append(ev.values(want) == ev.values(got))
            else:
                flags["digit_intrusion"].append(bool(got))
            if latin:
                flags["latin_intrusion"].append(not want and bool(got))
                flags["latin_bengali_intrusion"].append(not want and any("০" <= c <= "৯" for c in got))
                changes = [(a, b) for a, b in zip(text, answer) if a != b]
                flags["latin_letter_to_digit"].append(
                    len(text) == len(answer) and len(changes) == 1 and changes[0][0].isascii()
                    and changes[0][0].isalpha() and changes[0][1].isdecimal())
        flags["line_exact"].append(correct)
    arrays = {k: np.asarray(flags[k], dtype=bool) for k in (
        "located", "word_exact", "latin_exact", "non_latin_exact", "digit_exact", "digit_value",
        "digit_intrusion", "latin_intrusion", "latin_bengali_intrusion", "latin_letter_to_digit",
        "line_exact", "blank_read", "blank_digits")}
    selected = arrays["latin_exact"] if parent is None else parent["latin_exact"]
    arrays["retained"] = arrays["latin_exact"][selected]
    arrays["lost_to_digit"] = arrays["latin_intrusion"][selected]
    arrays["lost_to_bengali_digit"] = arrays["latin_bengali_intrusion"][selected]
    arrays["lost_one_letter_to_digit"] = arrays["latin_letter_to_digit"][selected]
    counts = {k: int(v.sum()) for k, v in arrays.items()}
    counts.update(words=len(arrays["word_exact"]), latin=len(selected), parent_latin=int(selected.sum()),
                  lost=int(selected.sum()) - counts["retained"], digits=len(arrays["digit_value"]),
                  non_latin=len(arrays["non_latin_exact"]), nonnumeric=len(arrays["digit_intrusion"]),
                  lines=len(arrays["line_exact"]), blanks=len(arrays["blank_read"]), positive_extras=extras)
    return counts, arrays


def field_events(ref, words):
    """A changed length invalidates every position. Never concatenate, strip or repair."""
    target, index = ref["label"], ref["index"]
    located = len(words) == 1 and 2 * ev.iou(ref["words"][0]["box"], words[0]["box"]) >= 1
    text = words[0]["text"] if located else ""
    aligned = len(text) == len(target)
    slot = text[index] if aligned else ""
    digit = target.isdecimal()
    value = digit and text.isdecimal() and ev.values(text) == ev.values(target)
    latin = ref["kind"] in ("ordinary", "lookalike")
    return dict(located=located, no_box=not words, misplaced=bool(words) and not located,
                empty=located and not text, missing=not text, wrong_length=not aligned,
                exact=text == target, position=slot == target[index],
                all_switches=aligned and all(text[i] == target[i] for i in ref["switches"]),
                digit_intrusion=latin and bool(ev.digits(text)),
                bengali_intrusion=latin and any("০" <= c <= "৯" for c in text),
                letter_to_digit=target[index].isalpha() and slot.isdecimal(),
                digit_to_letter=target[index].isdecimal() and slot.isascii() and slot.isalpha(),
                numeric=digit, value=value, script_only=value and text != target,
                latin_intrusion=digit and any(c.isascii() and c.isalpha() for c in text))


def probe_groups(refs):
    """One row per group in stable key order. Columns have the prespecified view order."""
    lookup = defaultdict(dict)
    for i, ref in enumerate(refs):
        group = lookup[ref["kind"], ref["group"]]
        ev.require(ref["view"] not in group, "Duplicate probe view")
        group[ref["view"]] = i
    grids = {}
    for kind, views in VIEWS.items():
        groups = [lookup[k] for k in sorted(lookup) if k[0] == kind]
        ev.require(len(groups) == GROUPS and all(set(g) == set(views) for g in groups),
                   "Incomplete probe groups")
        grids[kind] = np.array([[g[v] for v in views] for g in groups])
    ev.require(sum(m.size for m in grids.values()) == len(refs), "Unexpected probe kind")
    return grids


def probe_scores(refs, rows, grids):
    flags = defaultdict(list)
    for ref, words in zip(refs, rows, strict=True):
        for k, v in field_events(ref, words).items():
            flags[k].append(v)

    def count(items, selected):
        return dict(n=items["exact"][:, selected].size,
                    **{k: int(v[:, selected].sum()) for k, v in items.items()})

    indices = np.array([r["index"] for r in refs])
    scores, arrays = {}, {}
    for kind, grid in grids.items():
        items = {k: np.asarray(v, dtype=bool)[grid] for k, v in flags.items()}
        complete = items["exact"].all(axis=1, keepdims=True)
        scores[kind] = dict(all=count(items, slice(None)), groups=len(grid), complete=int(complete.sum()),
                            views={v: count(items, j) for j, v in enumerate(VIEWS[kind])})
        positions = indices[grid]
        scores[kind]["by_position"] = {
            str(i): dict(n=int((positions == i).sum()), position=int(items["position"][positions == i].sum()))
            for i in np.unique(positions)}
        if kind == "number":
            scores[kind]["mixed"] = count(items, slice(2, 4))
            arrays["mixed"] = {k: v[:, 2:4] for k, v in items.items()}
        arrays[kind] = dict(items, complete=complete)
    return scores, arrays


def paired(left, right, draws=None):
    """Matched seeds, then groups, then views. Keep the same seeds inside each group."""
    a, b = np.stack(left), np.stack(right)
    ev.require(a.shape == b.shape and len(a) == len(SEEDS), "Unpaired observations")
    diff = b.astype(np.int8) - a.astype(np.int8)
    per_seed = diff.reshape(len(SEEDS), -1)
    result = dict(n=per_seed.shape[1], added=(per_seed > 0).sum(axis=1).tolist(),
                  lost=(per_seed < 0).sum(axis=1).tolist(),
                  mean_pp=float(diff.mean() * 100) if diff.size else None)
    if draws is not None:
        ev.require(diff.ndim == 3 and draws.shape[1] == diff.shape[1], "Unpaired group draws")
        group_pp = diff.mean(axis=(0, 2)) * 100
        result["mean_pp"] = float(group_pp.mean())
        samples = group_pp[draws].mean(axis=1)
        result["paired_95_pp"] = np.percentile(samples, [2.5, 97.5]).tolist()
    return result


def probe_pairs(left, right, draws):
    comparisons = {}
    for scope in (*VIEWS, "mixed"):
        events = ["exact", "position"]
        if scope != "mixed":
            events.append("complete")
        if scope in ("ordinary", "lookalike"):
            events.append("digit_intrusion")
        if scope in ("number", "mixed"):
            events.extend(("value", "script_only", "latin_intrusion"))
        comparisons[scope] = {
            k: paired([run[scope][k] for run in left], [run[scope][k] for run in right], draws)
            for k in events}
    return comparisons


def panel(refs, paths, field):
    grids = probe_groups(refs) if field else None
    rows, boxes = predictions(refs, paths["parent"], None, field)
    base, frozen = probe_scores(refs, rows, grids) if field else ordinary(refs, rows)
    scores = dict(parent=base, runs={}, comparisons={})
    arrays = {"parent": [frozen] * len(SEEDS)}
    for arm, files in paths.items():
        if arm == "parent":
            continue
        ev.require(set(files) == set(SEEDS) and all(type(k) is int for k in files),
                   "Expected three paired seed paths")
        scores["runs"][arm], arrays[arm] = {}, []
        for seed in SEEDS:
            rows, _ = predictions(refs, files[seed], boxes, field)
            result, flags = (probe_scores(refs, rows, grids) if field else ordinary(refs, rows, frozen))
            scores["runs"][arm][str(seed)] = result
            arrays[arm].append(flags)

    # The parent contributes a single prediction per input, shared across seed pairs.
    draws = np.random.default_rng(1217).integers(GROUPS, size=(2000, GROUPS)) if field else None
    contrasts = [("parent", a) for a in arrays if a != "parent"]
    contrasts.extend(("control", a) for a in ARMS[1:])
    if not field:
        contrasts.extend(("mixed", a) for a in ARMS)
    for a, b in contrasts:
        left, right = arrays[a], arrays[b]
        scores["comparisons"][b + "_minus_" + a] = (
            probe_pairs(left, right, draws) if field else
            {k: paired([run[k] for run in left], [run[k] for run in right]) for k in frozen})
    return scores


def score(dev_manifest, probe_manifest, dev, probe, old):
    """Return JSON-ready counts and paired differences. No paths or observations leave the scorer."""
    ev.require(set(dev) == set(probe) == {"parent", *ARMS}
               and {"mixed"} <= set(old) <= {"mixed", "homogeneous", "replay"}, "Wrong arm inventory")
    return dict(seeds=list(SEEDS),
                dev=panel(references(dev_manifest, DEV), {**dev, **old}, False),
                probe=panel(references(probe_manifest, PROBE), probe, True))
