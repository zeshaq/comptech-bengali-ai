"""Retrospective, aggregate-only study 52/59 development diagnostic.

The full main panels include negative bands. The 32 ambiguous study 52
controls have no unique reference and are outside this audit. No model,
training data or earlier test set is used. 'unique' counts each band per
reader and 'placed' counts the same observation at every true placement.
'geometry' counts each distinct genuine pair once, independent of reader.
Each pair read can contain a join even when the joined box wins an IoU
match or either half also touches a second box. These stay errors under
the original isolation criterion. 'join_exact' compares the entire emitted
text with the concatenation, preserving script and zeros. 'join_digits'
compares just the decimal subsequence. 'join_values' further ignores script.
In 'paired', new and resolved joins count the geometry once. 'all_exact'
requires all three prior readers to be correct on the same pair. The
'exact_pair_to_*' counts use individual prior exact reads as denominator.
Threshold 0.99 is inclusive, fixed by the studies, and uncalibrated.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import print_spacing59_metrics as spacing
else:
    import print_spacing59_metrics as spacing

track = spacing.m
ev, ink, check, SEEDS = track.ev, track.ink, track.check, track.SEEDS
SCORES = {
    "track52": ("track52.json", "49eec26ef15282e461ad40d1f1c0aebc1649198e4587952072127ac211ee8e6a"),
    "spacing59": ("spacing59-verified.json", "c2e1fa1bc8710b3e5d5e2a6ac909763363a9f2716118f26a7110505f6f9824c8"),
}


def classify(gold, words, assignment):
    """One emitted region can be a matched error or an extra, never both."""
    c = Counter(bands=1, gold=len(gold), emitted=len(words), missed=len(gold)-len(assignment),
                correct=0, wrong_matched=0, extras=0, high=0, high_wrong=0,
                high_wrong_matched=0, high_extras=0, extra_digit_regions=0,
                high_extra_digit_regions=0, extra_digits=0, high_extra_digits=0)
    correct = set()
    for j, word in enumerate(words):
        high = word["score"] >= track.HIGH
        c["high"] += int(high)
        if j in assignment:
            i = assignment[j]
            if ev.nfc(word["text"]) == gold[i]["text"]:
                c["correct"] += 1
                correct.add(i)
                continue
            c.update(wrong_matched=1, high_wrong_matched=int(high))
        else:
            n = len(ev.digits(word["text"]))
            c.update(extras=1, high_extras=int(high), extra_digit_regions=int(n > 0),
                     high_extra_digit_regions=int(high and n > 0), extra_digits=n,
                     high_extra_digits=n if high else 0)
        c["high_wrong"] += int(high)
    return c, correct


def band(gold, pair, delta, rows):
    """Text-free assignment. Real foreground contacts decide joins and isolation."""
    words = rows[SEEDS[0]]
    boxes = [w["box"] for w in words]
    check(all([w["box"] for w in rows[s]] == boxes for s in SEEDS)
          and all(a[2] <= b[0] for a, b in zip(boxes, boxes[1:])), "Changed reader geometry or order")
    assignment = dict(ev.match(gold, words))
    geometry, readings = Counter(), {}
    if pair:
        a, b = pair
        check(b == a+1 and all(gold[i]["text"].isdecimal() for i in pair), "Invalid code pair")
        goal = gold[a]["text"] + gold[b]["text"]
        area, touches = track.contacts(gold, boxes, delta)
        both = touches[a] & touches[b]
        # Disjoint, ordered regions can span this one boundary at most once.
        check(len(both) <= 1, "Overlapping joins")
        others = set().union(*(v for i, v in enumerate(touches) if i not in pair))
        isolated = all(len(touches[i]) == 1 and assignment.get(next(iter(touches[i]))) == i
                       and not touches[i] & others for i in pair) and not both
        geometry.update(pairs=1, pair_separate=int(isolated), joined=len(both),
                        box_joined=int(bool(area[a] & area[b])),
                        joined_with_split=int(bool(both) and any(len(touches[i]) > 1 for i in pair)),
                        joined_with_flank=int(bool(both & others)),
                        joined_word_contacts=sum(len(v & both) for v in touches))
    for s in SEEDS:
        counts, correct = classify(gold, rows[s], assignment)
        readings[s] = counts
        if not pair:
            continue
        counts.update(pairs=1, joined=len(both), pair_exact=int(isolated and set(pair) <= correct),
                      join_extra=0, join_high_extra=0, join_high=0, join_exact=0, join_high_exact=0,
                      join_digits=0, join_high_digits=0, join_values=0, join_high_values=0)
        for j in both:
            w = rows[s][j]
            high = w["score"] >= track.HIGH
            full, digits = w["text"], ev.digits(w["text"])
            for key, ok in (("extra", j not in assignment), ("exact", full == goal),
                            ("digits", digits == goal), ("values", ev.values(digits) == ev.values(goal))):
                counts["join_"+key] += int(ok)
                counts["join_high_"+key] += int(high and ok)
            counts["join_high"] += int(high)
    return geometry, readings


def transitions(before, after):
    """Transitions use distinct pairs. Exactness also has a per-reader denominator."""
    old, left = before
    new, right = after
    previous = sum(left[s]["pair_exact"] for s in SEEDS)
    return Counter(pairs=1, new_join=int(new["joined"] and not old["joined"]),
                   resolved_join=int(old["joined"] and not new["joined"]),
                   prior_exact_all=int(previous == len(SEEDS)),
                   all_exact_to_join=int(previous == len(SEEDS) and new["joined"]),
                   prior_exact_reads=previous, exact_pair_to_join=previous*new["joined"],
                   exact_pair_to_high_concat=sum(left[s]["pair_exact"] * right[s]["join_high_exact"]
                                                 for s in SEEDS))


def report(lab, name):
    filename, pin = SCORES[name]
    path = lab/"scores"/filename
    check(not path.is_symlink(), "Symlinked score")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "Unexpected score")
    data = json.loads(raw)
    source = data["scoring" if name == "track52" else "sources_sha256"]
    for module in ((track,) if name == "track52" else (track, spacing)):
        script = Path(module.__file__)
        check(ink.digest(script) == source[script.name], "Changed scoring implementation")
    return data


def observations(lab, name, data, arms, n):
    """Bind each file both to the scored digest and to the recorded runtime receipt."""
    first = name == "track52"
    paths, pins = {}, {}
    for arm in arms:
        paths[arm], pins[arm] = {}, {}
        for seed in SEEDS:
            s = str(seed)
            raw = lab/name/"reads"/s
            run = data["runs"][s]["panels"]["main"] if first else data["runtime"][s]
            receipt = run["receipts"][arm]
            scored = data["predictions_sha256"]
            pin = (scored["main"] if first else scored)[arm][s]
            check(receipt["sha256"] == pin and receipt["n"] == n
                  and receipt["regions"] == data["methods"][arm]["seeds"][s]["unique"]["emitted"],
                  "Runtime and score disagree")
            paths[arm][seed] = (raw/"main" if first else raw)/(arm+".jsonl")
            pins[arm][seed] = pin
    return (track.files(paths, n, pins) if first else spacing.files(paths, pins, n))[0]


def panel(root, first, pin):
    if first:
        check(pin == track.PACK, "Unexpected study 52 panel")
        info, refs = track.panel.load(root, pin)
        check(info["split"] == "dev" and len(refs) == 2048, "Changed main panel")
        for module in (track.panel, track.panel.keys, ink):
            script = Path(module.__file__)
            check(ink.digest(script) == info["scripts"][script.name], "Changed study 52 renderer")
        source = {r["group"]: r for r in map(json.loads, (root/"sources.jsonl").read_bytes().splitlines())}
    else:
        groups, _ = spacing.load(root, pin)
        refs = [r for _, r, _ in sorted(item for group in groups.values() for item in group)]
    pages = map(json.loads, (root/"pages.jsonl").read_bytes().splitlines())
    seen = Counter(line["id"] for page in pages for line in page["lines"])
    check(len(seen) == len(refs), "Unexpected band reuse")
    for ref in refs:
        expected = dict((track.scopes if first else spacing.line_scopes)(ref))["placed"]
        weight = seen[ref["id"]]
        check(weight == expected, "Incorrect placement count")
        item = {k: ref[k] for k in ink.KEYS}
        pair, delta = (), None
        if ref["kind"] == "target" and ref["view"].endswith("_two"):
            pair = (2, 3) if first else ref["code_indices"]
            check(len(pair) == 2, "Missing pair positions")
            pixels = ink.load_image(root/"inputs", item)
            cfg = source[ref["group"]] if first else dict(ref, dimensions=pixels.shape[::-1])
            image, _ = (track if first else spacing).panel.canvas(cfg, "target")
            delta = pixels != np.asarray(image)
        yield ref["words"], item, weight, pair, delta


def audit(lab, name):
    first = name == "track52"
    arms = track.METHODS if first else spacing.ARMS
    data = report(lab, name)
    streams = observations(lab, name, data, arms, 2048 if first else 5376)
    geometry = {a: Counter() for a in arms}
    reads = track.tables(arms)
    changes = {key: Counter() for key in data["paired"]}
    for i, (gold, item, weight, pair, delta) in enumerate(panel(lab/(name+"-dev"), first, data["stage_sha256"])):
        here = {}
        for arm in arms:
            rows = {s: track.decode(streams[arm][s][i], item) for s in SEEDS}
            here[arm] = band(gold, pair, delta, rows)
            geom, counts = here[arm]
            geometry[arm].update(geom)
            for s in SEEDS:
                track.add(reads[arm][s], [("unique", 1), ("placed", weight)], counts[s])
        if pair:
            for label, table in changes.items():
                new, old = label.split("-")
                table.update(transitions(here[old], here[new]))
    methods = {}
    for arm in arms:
        original = data["methods"][arm]
        for s, scopes in reads[arm].items():
            for scope, counts in scopes.items():
                baseline = original["seeds"][str(s)][scope]
                check(all(counts[k] == baseline[k] for k in (
                    "bands", "emitted", "gold", "correct", "missed", "wrong_matched", "high",
                    "high_wrong", "extras", "pairs", "pair_exact")), "Reading totals changed")
                check(counts["high_wrong"] == counts["high_extras"] + counts["high_wrong_matched"],
                      "Incomplete high-score accounting")
                if first:
                    check(counts["extra_digit_regions"] == baseline["extra_digit_regions"],
                          "Changed extra digit count")
        methods[arm] = dict(geometry=geometry[arm], **track.pooled(reads[arm])["pooled"])
        origin = original["seeds"][str(SEEDS[0])] if first else original["geometry"]
        check(all(geometry[arm][k] == origin["unique"][k] for k in ("pairs", "pair_separate", "joined")),
              "Changed pair contacts")
    for label, totals in changes.items():
        prev = data["paired"][label]
        check(totals["exact_pair_to_join"] == prev["pooled"]["unique"]["exact_pair_to_join"],
              "Changed pair losses")
        transitions_record = prev["seeds"][str(SEEDS[0])] if first else prev["geometry"]
        keys = ("new_join", "resolved_join") if first else ("joined_gained", "joined_lost")
        check([totals["new_join"], totals["resolved_join"]] == [transitions_record["unique"][k] for k in keys],
              "Changed join transitions")
    return dict(score_sha256=SCORES[name][1], methods=methods, paired=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    args = parser.parse_args()
    result = {name: audit(args.lab, name) for name in SCORES}
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
