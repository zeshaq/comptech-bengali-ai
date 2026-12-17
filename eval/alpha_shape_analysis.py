"""Post hoc description of script changes on the frozen #54b development code fields.

Run python3 -B eval/alpha_shape_analysis.py "$LAB" for aggregate JSON.
Use the matched Number and Alpha fits only. Exclude letter-only groups and all
other panels. "n" in fields counts readings. "total" in digit tables counts
reference positions including unaligned readings. Divide a crossed count by
"aligned" for its incidence among equal-length references or by "digit_output"
for its incidence conditional on both characters being decimal. "different_length"
is always explicit. Equal length cannot exclude compensating insertions and
deletions. Neighbor identities come only from immediately adjacent reference
positions. Each variant repeats across three reader seeds.

The two focal directions were identified after counting all script changes.
Do not apply the resulting associations as corrections. Each font sees different
strings. The Lato and NotoSans settings share Noto Sans Bengali glyphs. The
score is the whole greedy transcript's raw CTC probability, never a per-digit
confidence. No new thresholds, predictions, rendering, training or calibration.
"""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import alpha_digit_errors as previous
else:
    import alpha_digit_errors as previous

study = previous.study
check, ink = study.check, study.fields.old.ink
ARMS = ("number", "alpha")
FOCUS = {"ascii8": "bengali4", "bengali4": "ascii8"}
HIGH = Decimal(".99")


def load(lab):
    report = lab/"scores"/"alpha54.json"
    root = lab/"alpha54b-dev"
    check(study.runs.digest(report) == previous.RESULT and study.runs.digest(root/"summary.json") == study.DATA,
          "Expected frozen study and panel")
    meta = json.loads(study.ev.read(report))
    panel = json.loads(study.ev.read(root/"summary.json"))
    refs = study.metrics.references(root/"manifest.jsonl", panel["manifest_sha256"])
    check(len(refs) == 5616, "Incomplete reference set")
    boxes, outputs = None, {}
    for arm in ARMS:
        for tag in study.tags(arm):
            path = lab/"alpha54"/"reads"/tag/"fields.jsonl"
            pin = meta["inventory"][tag]["panels"]["fields"]["predictions_sha256"]
            check(study.runs.digest(path) == pin, "Changed field predictions")
            rows, boxes = study.metrics.predictions(refs, path, boxes, True)
            check(all(len(w) == 1 and w[0]["text"] and study.fields.old.located(r["words"][0]["box"], w[0]["box"])
                      for r, w in zip(refs, rows, strict=True)), "Expected one located field per row")
            outputs[tag] = [w[0] for w in rows]
    return root, refs, outputs


def width(box):
    x, y, u, v = box
    natural = round((u-x)*28/(v-y))
    applied = min(248, max(16, natural))
    return natural, applied, (applied+11)//4


def symbol(c):
    if not c.isdecimal():
        return "letter"
    check(c.isascii() or 0x9e6 <= ord(c) <= 0x9ef, "Unexpected decimal script")
    return ("ascii" if c.isascii() else "bengali")+str(int(c))


def face_for(token, assigned):
    family, weight = assigned.split("-")
    if token.startswith("bengali"):
        family = "NotoSerifBengali" if "Serif" in family else "NotoSansBengali"
    return family+"-"+weight


def changed(want, got):
    return want.isdecimal() and got.isdecimal() and want.isascii() != got.isascii()


def outcome(want, text):
    if len(want) != len(text):
        return "length"
    if want == text:
        return "exact"
    if any(changed(x, y) for x, y in zip(want, text)):
        return "script"
    return "other"


def opportunity(want, text, i):
    """Use ordinal positions only on equal-length outputs. Keep every exposure."""
    token = want[i]
    check(token.isdecimal(), "Expected a reference digit")
    equal = len(text) == len(want)
    got = text[i] if equal else ""
    cross = changed(token, got)
    focal = cross and FOCUS.get(symbol(token)) == symbol(got)
    return Counter(total=1, aligned=int(equal), different_length=int(not equal),
                   digit_output=int(got.isdecimal()), letter_output=int(equal and not got.isdecimal()),
                   exact=int(token == got), crossed=int(cross), focal=int(focal),
                   isolated_focal=int(focal and sum(a != b for a, b in zip(want, text)) == 1),
                   changed_value=int(cross and int(token) != int(got)),
                   same_script_wrong=int(got.isdecimal() and not cross and token != got))


def neighbors(want, i):
    a = symbol(want[i-1]) if i else "edge"
    b = symbol(want[i+1]) if i+1 < len(want) else "edge"
    def script(name):
        return name.rstrip("0123456789")
    return ("left/"+a, "right/"+b, "context/"+script(a)+"-"+script(b),
            "repeated/"+("yes" if symbol(want[i]) in (a, b) else "no"))


def scopes(ref, natural, seed):
    family, weight = ref["face"].split("-")
    cap = "compressed" if natural > 248 else "native"
    return ("all", "view/"+ref["view"], "script/"+ref["script"], "family/"+family,
            "face/"+ref["face"], "weight/"+weight, "size/"+str(ref["size"]), "ink/"+str(ref["ink"]),
            "length/"+str(len(ref["label"])), "width/"+cap, "seed/"+str(seed),
            "family_script/"+family+"/"+ref["script"], "family_width/"+family+"/"+cap)


def update(table, keys, counts):
    for key in keys:
        table[key].update(counts)


class Distribution:
    def __init__(self):
        self.rows = defaultdict(lambda: defaultdict(list))

    def add(self, scope, **values):
        for key, val in values.items():
            self.rows[scope][key].append(float(val))

    def result(self):
        def describe(seq):
            lo, mid, hi = np.percentile(seq, [10, 50, 90]).tolist()
            return dict(n=len(seq), mean=float(np.mean(seq)), p10=lo, median=mid, p90=hi)
        return {scope: {k: describe(v) for k, v in data.items()} for scope, data in self.rows.items()}


def morphology(root, refs, predictions):
    """Measure only digit-only rasters whose ordered empty columns permit one run per digit.

    These projected runs are a descriptive proxy. They have no character-level
    ground truth. Record coverage before measuring widths, including the uniform
    effect of capping the whole word. No inferred geometry reaches a reader.
    """
    counts, profiles = defaultdict(Counter), Distribution()
    for r, pred in zip(refs, predictions, strict=True):
        if r["kind"] != "code" or r["view"] != "number":
            continue
        item = {key: r[key] for key in ink.KEYS}
        line = ink.Line.observe(ink.load_image(root/"inputs", item))
        check(list(line.extent) == pred["box"], "Changed observation bounds")
        text = r["label"]
        ok = len(line.gaps)+1 == len(text)
        update(counts, ("all", r["face"]), Counter(n=1, covered=int(ok)))
        if not ok:
            continue
        x, y, u, v = line.extent
        _, applied, _ = width(pred["box"])
        for char, (l, t, a, b) in zip(text, line.regions([True]*len(line.gaps)), strict=True):
            token = symbol(char)
            if token in FOCUS:
                profiles.add(r["face"]+"/"+token, aspect=(a-l)/(b-t), height_fraction=(b-t)/(v-y),
                             ink_fraction=line.ink[t:b, l:a].mean(), normalized_width=(a-l)*applied/(u-x),
                             normalized_aspect=(a-l)*applied*(v-y)/((u-x)*(b-t)*28))
    return dict(coverage=dict(counts), projected=profiles.result())


class Arm:
    def __init__(self):
        self.fields, self.positions = defaultdict(Counter), defaultdict(Counter)
        self.transitions = Counter()
        self.details, self.scores = defaultdict(Counter), Distribution()
        self.errors = defaultdict(Counter)
        self.origins = defaultdict(Counter)

    def add(self, ref, word, seed):
        want, text, score = ref["label"], word["text"], word["score"]
        natural, applied, frames = width(word["box"])
        labels = scopes(ref, natural, seed)
        family = ref["face"].split("-")[0]
        outcome_name = outcome(want, text)
        flags = previous.events(want, text)
        c = Counter(n=1, exact=int(want == text), high=int(score >= HIGH),
                    high_wrong=int(score >= HIGH and want != text),
                    high_crossed=int(score >= HIGH and outcome_name == "script"))
        c.update(flags)
        if outcome_name == "script":
            self.errors[ref["group"]][ref["view"]] += 1
            c["one_difference"] = int(sum(x != y for x, y in zip(want, text)) == 1)
        update(self.fields, labels, c)
        affected = set()
        for i, char in enumerate(want):
            if not char.isdecimal():
                continue
            token = symbol(char)
            entry = opportunity(want, text, i)
            self.positions[token].update(entry)
            if entry["crossed"]:
                self.transitions[token+"_to_"+symbol(text[i])] += 1
            if token not in FOCUS:
                continue
            context = neighbors(want, i)
            keys = (*labels, *context, "glyph_face/"+face_for(token, ref["face"]),
                    *("family_context/"+family+"/"+side for side in context))
            for name in keys:
                scope = token+"/"+name
                self.details[scope].update(entry)
                # Collapse repeated seeds and later views of the same original slot.
                self.origins[scope][ref["group"], i] |= 1 + 2*entry["aligned"] + 4*entry["focal"]
            if entry["focal"]:
                affected.add(token)
        for scope in ("all", "view/"+ref["view"], "family/"+family):
            for category in (outcome_name, *sorted(affected)):
                self.scores.add(scope+"/"+category, ctc=score, natural_width=natural,
                                effective_width=applied, frames=frames)

    def result(self):
        for scope, origins in self.origins.items():
            entry = self.details[scope]
            entry["source_positions"] = len(origins)
            entry["aligned_positions"] = sum(bool(v & 2) for v in origins.values())
            entry["affected_positions"] = sum(bool(v & 4) for v in origins.values())
            entry["affected_sources"] = len({g for (g, _), v in origins.items() if v & 4})
        by_count = Counter(n for counts in self.errors.values() for n in counts.values())
        counts = dict(groups=len(self.errors), fields=sum(by_count.values()),
                      fields_by_affected_seeds={i: by_count[i] for i in (1, 2, 3)})
        check(sum(k*v for k, v in by_count.items()) == self.fields["all"]["script_change"]
              and sum(self.transitions.values()) == sum(v["crossed"] for v in self.positions.values()),
              "Inconsistent script-change totals")
        return dict(fields=dict(self.fields), persistence=counts, digit_positions=dict(self.positions),
                    crossed_positions=self.transitions, focal=dict(self.details), field_scores=self.scores.result())


def paired_events(want, before, after):
    left, right = outcome(want, before), outcome(want, after)
    c = Counter(n=1)
    c[left+"_to_"+right] += 1
    c.update(gained=int(left != "exact" and right == "exact"), lost=int(left == "exact" and right != "exact"))
    if want.isdecimal() and left == "exact" and right != "exact":
        c["lost_to_letter"] += int(any(char.isalpha() for char in after))
        c["lost_to_length_with_letter"] += int(right == "length" and any(char.isalpha() for char in after))
    if len(before) == len(after) == len(want):
        c["both_equal"] += 1
        for x, y, z in zip(want, before, after, strict=True):
            if not x.isdecimal():
                continue
            old, new = changed(x, y), changed(x, z)
            c.update(shared_digit_positions=1, crossed_both=int(old and new),
                     crossed_resolved=int(old and not new), crossed_new=int(new and not old),
                     crossed_both_same_output=int(old and new and y == z))
            token = symbol(x)
            if token in FOCUS:
                left_hit, right_hit = symbol(y) == FOCUS[token], symbol(z) == FOCUS[token]
                c[token+"_aligned"] += 1
                c[token+"_both"] += int(left_hit and right_hit)
                c[token+"_resolved"] += int(left_hit and not right_hit)
                c[token+"_new"] += int(right_hit and not left_hit)
                c[token+"_exact_lost"] += int(left == "exact" and right_hit)
                c[token+"_exact_gained"] += int(right == "exact" and left_hit)
    return c


def adjacent_effect(source, readings, table):
    """Within a matched study group, restrict to unchanged focal reference positions.

    Compare the numeric version with each later rendering. First or last positions
    have one neighbor. Editing can also alter kerning, extent and the measured scale.
    """
    original = source["number"]["label"]
    before = readings["number"]["text"]
    family = source["number"]["face"].split("-")[0]
    for view in ("one", "two", "four"):
        want = source[view]["label"]
        text = readings[view]["text"]
        check(len(original) == len(want), "Changed source length")
        for i, x in enumerate(original):
            if want[i] != x or symbol(x) not in FOCUS:
                continue
            edited = any(0 <= j < len(want) and want[j] != original[j] for j in (i-1, i+1))
            counts = Counter(total=1)
            if len(before) == len(text) == len(want):
                left, right = before[i], text[i]
                counts.update(both_aligned=1, both=int(changed(x, left) and changed(x, right)),
                              new=int(not changed(x, left) and changed(x, right)),
                              resolved=int(changed(x, left) and not changed(x, right)))
            category = "adjacent" if edited else "remote"
            for scope in (view, "all", "family/"+family):
                table[symbol(x)+"/"+scope+"/"+category].update(counts)


def audit(lab):
    root, refs, outputs = load(lab)
    groups = defaultdict(dict)
    for i, ref in enumerate(refs):
        if ref["kind"] == "code":
            groups[ref["group"]][ref["view"]] = i
    check(len(groups) == 1248 and all(set(g) == {"number", "one", "two", "four"} for g in groups.values()),
          "Unexpected source grouping")
    arms = {a: Arm() for a in ARMS}
    pairs, adjacent, confidence = defaultdict(Counter), {a: defaultdict(Counter) for a in ARMS}, Distribution()
    numeric = Counter()
    for ids in groups.values():
        source = {view: refs[i] for view, i in ids.items()}
        directions = Counter()
        for seed in study.SEEDS:
            observations = {a: {view: outputs[f"{a}-{seed}"][i] for view, i in ids.items()} for a in ARMS}
            for arm in ARMS:
                adjacent_effect(source, observations[arm], adjacent[arm])
            for view, ref in source.items():
                before, after = (observations[a][view] for a in ARMS)
                for arm in ARMS:
                    arms[arm].add(ref, observations[arm][view], seed)
                labels = scopes(ref, width(before["box"])[0], seed)
                c = paired_events(ref["label"], before["text"], after["text"])
                update(pairs, labels, c)
                if view != "number":
                    continue
                directions.update(c)
                update(pairs, ("numeric/"+key for key in labels), c)
                for endpoint in ("gained", "lost"):
                    if c[endpoint]:
                        confidence.add(endpoint, number_ctc=before["score"], alpha_ctc=after["score"],
                                       natural_width=width(before["box"])[0])
        for metric in ("gained", "lost"):
            numeric[metric+"_seeds_"+str(directions[metric])] += 1
    measurements = {a: arm.result() for a, arm in arms.items()}
    for arm, total in zip(ARMS, (711, 714), strict=True):
        all_codes = measurements[arm]["fields"]["all"]
        check(all_codes["n"] == 14976 and all_codes["script_change"] == total,
              "Unexpected study 54b alignment counts")
    check((pairs["view/number"]["gained"], pairs["view/number"]["lost"]) == (61, 45), "Numeric drift")
    first = outputs[study.tags("number")[0]]
    return dict(result_sha256=previous.RESULT, dev_sha256=study.DATA, arms=measurements,
                paired=dict(pairs), numeric_seed_counts=numeric, numeric_changes=confidence.result(),
                adjacent={a: dict(table) for a, table in adjacent.items()}, morphology=morphology(root, refs, first))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    print(json.dumps(audit(cli.parse_args().lab), sort_keys=True, separators=(",", ":"), allow_nan=False))
