"""Paired, aggregate-only scoring for the frozen study 83 capture experiment.

score(refs, predictions) takes the caller's validated records in prediction
order and {mode: {integer seed: [words per image]}}. The caller authenticates
the files and passes the lists returned by print_tracking_metrics.decode.
No access to files, models, pixels or score calibration is required here.

methods[mode][capture] and paired[contrast] each contain pooled, seeds and
agreement tables by scope. Pooled counts use source-seed pairs. Agreement
counts a source once. Its coverage and error_given_covered are fractions,
the latter None if no source qualified. Agreement requires a single answer,
so every covered blank or two-value control is a silent error.

A located exact reading requires a full ordered IoU >= 1/2 assignment and
NFC spelling with no empty, missing or extra regions. Blank success means
zero regions. Single-field digit checks require a located singleton, compare
the ordered decimal characters and retain all zeroes. digit_value ignores
script and digit_exact retains it. Neither implies correct punctuation.
The changed-mark flags require a nonempty located singleton. script_only
and punctuation_only preserve every other character. high_wrong includes
empty singleton regions. high_wrong_answer requires a nonempty reading.
overlaps_both means any positive-area intersection with each reference
from one box, even a sliver. It does not establish what that box read.

Paired names specify the later condition minus the baseline. For example
original/jpeg78-original is the compression contrast under the original
foreground. robust-original/jpeg78 changes the foreground on those same
JPEGs. In each paired table exact_gained and exact_lost count changes on
source-seed pairs. same_positions requires identical ordered, nonempty box
lists. same_box counts identical regions one to one, pairing duplicates in
input order, even when another region moved. changed_text is NFC and
changed_raw retains the original spelling.

estimates gives exact-field changes in percentage points on single sources
only. The pooled up, down and tied counts compare the number of successful
readers per source. The two control populations are reported descriptively.
"""
from collections import Counter, defaultdict, deque
from decimal import Decimal
from itertools import product
from unicodedata import category

if __package__:
    from . import printed_evidence as ev
else:
    import printed_evidence as ev


check = ev.require
MODES = ("original", "robust", "line")
CAPTURES = ("original", "jpeg78", "jpeg48")
SEEDS = (1217, 1218, 1219)
CELLS = tuple(product(MODES, CAPTURES))
CONTRASTS = {f"{m}/{c}-original": ((m, c), (m, "original"))
             for m in MODES for c in CAPTURES[1:]}
CONTRASTS.update({f"robust-original/{c}": (("robust", c), ("original", c)) for c in CAPTURES})
PRIMARY = "original/jpeg78-original"
HIGH = Decimal("0.99")
DRAWS, RNG = 5000, 8301
COUNTS = {"single": 2304, "pair": 192, "blank": 64}
DESIGN = dict(face=("Sans", "Serif", "Sans-Bold", "Serif-Bold"), size=(17, 21, 27, 33),
              contrast=(104, 200), script=("ascii", "bengali", "alternating"), format=("bare", "grouped"))
DIMENSIONS = (*DESIGN, "leading", "length", "first")
FIXED = ("kind", "words", *DIMENSIONS)
BINARY = ("exact", "positions", "detected", "nonempty", "has_missed", "has_extras",
          "high_answer", "high_wrong", "high_wrong_answer", "digit_exact", "digit_value",
          "digit_script_changed", "script_only", "dropped_zero", "punctuation_changed",
          "punctuation_only", "currency_changed", "overlaps_both")


def _streams(predictions, n):
    check(type(predictions) is dict and predictions.keys() == set(MODES), "Expected three processing modes")
    for values in predictions.values():
        check(type(values) is dict and all(type(seed) is int for seed in values)
              and values.keys() == set(SEEDS), "Expected three reader seeds per mode")
        for stream in values.values():
            check(type(stream) is list and len(stream) == n, "Changed observer denominator")
            for words in stream:
                check(type(words) is list, "Missing observation")
                for w in words:
                    check(type(w) is dict and "score" in w and
                          (type(w["score"]) is int or
                           (type(w["score"]) is Decimal and w["score"].is_finite()))
                          and ev.valid_word(w, 512, 80), "Expected decoded observations with exact scores")


def _groups(refs):
    """Bind all captures to the same spelling, source coordinates and strata."""
    groups = defaultdict(dict)
    seen = set()
    for i, r in enumerate(refs):
        check(type(r) is dict and {*FIXED, "group", "capture", "id", "width", "height"} <= r.keys()
              and type(r["group"]) is str and r["group"] and type(r["id"]) is str and r["id"] not in seen
              and (r["width"], r["height"]) == (512, 80) and r["capture"] in CAPTURES
              and r["kind"] in COUNTS and type(r["words"]) is list
              and len(r["words"]) == {"single": 1, "pair": 2, "blank": 0}[r["kind"]],
              "Invalid or duplicate capture")
        seen.add(r["id"])
        items = groups[r["group"]]
        check(r["capture"] not in items, "Repeated source capture")
        if items:
            other = refs[next(iter(items.values()))]
            check(all(type(r[k]) is type(other[k]) and r[k] == other[k] for k in FIXED),
                  "Different reference or strata within a source")
        for w in r["words"]:
            check(type(w) is dict and w.keys() == {"box", "text"} and ev.valid_word(dict(w, score=1), 512, 80)
                  and w["text"] == ev.nfc(w["text"]) and ev.digits(w["text"]), "Invalid source word")
        items[r["capture"]] = i
    check(all(v.keys() == set(CAPTURES) for v in groups.values()), "Incomplete capture triple")
    return dict(groups)


def _population(originals):
    check(Counter(r["kind"] for r in originals) == COUNTS, "Incomplete source roster")
    singles = [r for r in originals if r["kind"] == "single"]
    cells = Counter(tuple(r[k] for k in DESIGN) for r in singles)
    check(cells == Counter({key: 12 for key in product(*DESIGN.values())}), "Wrong single-value cross")
    check(Counter(r["leading"] for r in singles) == {True: 1152, False: 1152}
          and Counter(r["length"] for r in singles) == {n: 576 for n in range(7, 11)}
          and Counter(r["first"] for r in singles if r["script"] == "alternating")
          == {"ascii": 384, "bengali": 384}, "Changed length, zero or script balance")
    for r in singles:
        digits = ev.digits(r["words"][0]["text"])
        check(type(r["leading"]) is bool and r["leading"] == (int(digits[0]) == 0)
              and len(digits) == r["length"], "Incorrect leading-zero or length stratum")
    pairs = [r for r in originals if r["kind"] == "pair"]
    check(Counter(r["script"] for r in pairs) == {s: 64 for s in DESIGN["script"]}
          and all(r["words"][0]["box"][2] < r["words"][1]["box"][0] for r in pairs),
          "Changed two-value controls")


def scopes(r):
    yield r["kind"]
    if r["kind"] == "pair":
        yield "pair/script/" + r["script"]
    if r["kind"] == "single":
        for k in DESIGN:
            yield f"single/{k}/{r[k]}"
        yield "single/leading/" + ("yes" if r["leading"] else "no")
        yield f"single/length/{r['length']}"
        if r["script"] == "alternating":
            yield "single/first/" + r["first"]


def _marks(text, prefix):
    """Count decimal places from the right for punctuation, from the left for currency.

    This detects displaced decimal points without flagging loss of a currency
    prefix or the first zero of an otherwise unchanged number as punctuation.
    """
    n, marks = 0, []
    for ch in (reversed(text) if prefix == "P" else text):
        if ch.isdecimal():
            n += 1
        elif category(ch).startswith(prefix):
            marks.append((n, ch))
    return marks


def _field(want, got, located):
    digits = ev.digit_counts(want, got)

    def fold(s):
        return "".join(str(int(ch)) if ch.isdecimal() else ch for ch in s)

    def strip(s):
        return "".join(ch for ch in s if not category(ch).startswith("P"))

    read = located and bool(got)
    return Counter(digit_exact=located * digits["digit_exact"], digit_value=located * digits["digit_value"],
                   digit_script_changed=located * digits["digit_script_only"],
                   dropped_zero=located * digits["dropped_zero"],
                   script_only=int(read and got != want and fold(got) == fold(want)),
                   punctuation_changed=int(read and _marks(want, "P") != _marks(got, "P")),
                   punctuation_only=int(read and got != want and strip(got) == strip(want)),
                   currency_changed=int(read and _marks(want, "Sc") != _marks(got, "Sc")))


def measure(ref, words):
    """One observation. Never concatenate regions or repair digits."""
    gold = ref["words"]
    pairs = ev.match(gold, words)
    texts = [ev.nfc(w["text"]) for w in words]
    aligned = len(words) == len(gold) == len(pairs) and all(j == i for j, i in pairs)
    spelling = texts == [w["text"] for w in gold]
    exact = aligned and spelling
    one = len(words) == 1
    high = one and words[0]["score"] >= HIGH
    answer = high and bool(texts[0])
    c = Counter(n=1, exact=int(exact), positions=int(aligned), text_exact=int(spelling),
                gold=len(gold), emitted=len(words), matched=len(pairs),
                missed=len(gold)-len(pairs), extras=len(words)-len(pairs),
                has_missed=int(len(gold) > len(pairs)), has_extras=int(len(words) > len(pairs)),
                detected=int(bool(words)), nonempty=int(any(texts)), empty_regions=texts.count(""),
                singleton=int(one), multiple=int(len(words) > 1),
                high_singleton=int(high), high_wrong=int(high and not exact),
                high_answer=int(answer), high_wrong_answer=int(answer and not exact),
                high_wrong_text=int(answer and not spelling), high_mislocated=int(answer and not aligned))
    if ref["kind"] == "single":
        c.update(_field(gold[0]["text"], texts[0] if one else "", aligned))
    elif ref["kind"] == "pair":
        spans = any(all(ev.iou(w["box"], v["box"]) > 0 for v in gold) for w in words)
        c.update(overlaps_both=int(spans), singleton_overlaps_both=int(one and spans))
    return c


def agrees(readers):
    """A label-free diagnostic. Every reader must emit exactly one region."""
    check(len(readers) == len(SEEDS), "Missing reader")
    if any(len(words) != 1 for words in readers):
        return False
    answers = [words[0] for words in readers]
    return (all(w["text"] and w["score"] >= HIGH for w in answers)
            and len({(ev.nfc(w["text"]), tuple(w["box"])) for w in answers}) == 1)


def agreement(readers, counts):
    covered = agrees(readers)
    if covered:
        check(len({c["exact"] for c in counts}) == 1, "Identical answers disagree on correctness")
    return Counter(n=1, covered=int(covered), correct=int(covered and counts[0]["exact"]),
                   errors=int(covered and not counts[0]["exact"]),
                   wrong_text=int(covered and not counts[0]["text_exact"]),
                   wrong_position=int(covered and not counts[0]["positions"]))


def _moves(before, after, fields):
    c = Counter(n=1)
    for key in fields:
        if key in before:
            c[key+"_gained"] = int(after[key] > before[key])
            c[key+"_lost"] = int(before[key] > after[key])
    return c


def compare(left, right, before, after):
    """Use exact integer coordinates for a separate one-to-one unchanged-box audit."""
    c = _moves(before, after, BINARY)
    same = bool(left) and [w["box"] for w in left] == [w["box"] for w in right]
    c.update(same_positions=int(same), gained_same_positions=same*c["exact_gained"],
             lost_same_positions=same*c["exact_lost"],
             both_correct=before["exact"]*after["exact"],
             both_wrong=int(not before["exact"] and not after["exact"]))
    prior = defaultdict(deque)
    for w in left:
        prior[tuple(w["box"])].append(w)
    for w in right:
        available = prior.get(tuple(w["box"]))
        if available:
            prev = available.popleft()
            c.update(same_box=1, changed_text=int(ev.nfc(prev["text"]) != ev.nfc(w["text"])),
                     changed_raw=int(prev["text"] != w["text"]), changed_score=int(prev["score"] != w["score"]))
    for key in ("same_box", "changed_text", "changed_raw", "changed_score"):
        c.setdefault(key, 0)
    return c


def _table():
    return dict(seeds={s: defaultdict(Counter) for s in SEEDS}, agreement=defaultdict(Counter))


def _add(table, labels, scores, rule):
    for label in labels:
        table["agreement"][label].update(rule)
        for seed, row in zip(SEEDS, scores, strict=True):
            table["seeds"][seed][label].update(row)


def _finish(table, *, paired=False):
    pooled = defaultdict(Counter)
    for scores in table["seeds"].values():
        for name, values in scores.items():
            pooled[name].update(values)
    rules = dict(table["agreement"])
    for name, c in rules.items():
        v = pooled[name]
        check(v["n"] == len(SEEDS)*c["n"] > 0, "Unbalanced reader and source counts")
        if not paired:
            check(0 <= c["errors"] + c["correct"] == c["covered"] <= c["n"]
                  and v["gold"] == v["matched"] + v["missed"]
                  and v["emitted"] == v["matched"] + v["extras"]
                  and v["exact"] <= min(v["positions"], v["text_exact"]), "Invalid outcome totals")
            rules[name] = dict(c, coverage=c["covered"]/c["n"], error_fraction=c["errors"]/c["n"],
                               error_given_covered=c["errors"]/c["covered"] if c["covered"] else None)
    return dict(pooled=dict(pooled), seeds={s: dict(v) for s, v in table["seeds"].items()}, agreement=rules)


def _collect(refs, groups, predictions):
    tables = {cell: _table() for cell in CELLS}
    comparisons = {name: _table() for name in CONTRASTS}
    singles = {}
    for key, indices in groups.items():
        ref = refs[indices["original"]]
        labels = tuple(scopes(ref))
        outputs, scores, rules = {}, {}, {}
        for cell in CELLS:
            mode, capture = cell
            words = outputs[cell] = [predictions[mode][s][indices[capture]] for s in SEEDS]
            readings = scores[cell] = [measure(ref, w) for w in words]
            rules[cell] = agreement(words, readings)
            _add(tables[cell], labels, readings, rules[cell])
        for name, (new, old) in CONTRASTS.items():
            moves = [compare(a, b, x, y) for a, b, x, y in
                     zip(outputs[old], outputs[new], scores[old], scores[new], strict=True)]
            shifts = _moves(rules[old], rules[new], ("covered", "correct", "errors"))
            _add(comparisons[name], labels, moves, shifts)
        if ref["kind"] == "single":
            singles[key] = (labels, [[r["exact"] for r in scores[cell]] for cell in CELLS])
    methods = {m: {c: _finish(tables[m, c]) for c in CAPTURES} for m in MODES}
    paired = {k: _finish(t, paired=True) for k, t in comparisons.items()}
    return methods, paired, singles


def estimate(singles, *, draws=DRAWS):
    """One matrix of source multiplicities, never independent draws of seeds or captures.

    singles maps a group key to (scopes, exact indicators in CELLS by SEEDS
    order). Restrict the SAME draws to each stratum and pool before division.
    Only whole sources enter this procedure. Controls have no bootstrap.
    """
    import numpy as np

    keys = sorted(singles)
    n = len(keys)
    check(1 <= n <= 65535 and type(draws) is int and draws >= 2, "Invalid bootstrap size")
    cells = np.asarray([singles[k][1] for k in keys])
    check(cells.shape == (n, len(CELLS), len(SEEDS)) and ((cells == 0) | (cells == 1)).all(),
          "Expected binary source and reader outcomes")
    cells = cells.astype(np.int64)
    by = defaultdict(list)
    for j, k in enumerate(keys):
        names = singles[k][0]
        check("single" in names and len(set(names)) == len(names), "Invalid single-field strata")
        for label in names:
            by[label].append(j)

    # Generate one row at a time to avoid a second 5000 x 2304 index buffer.
    rng = np.random.Generator(np.random.PCG64(RNG))
    weights = np.empty((draws, n), np.uint16)
    for i in range(draws):
        weights[i] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    results = {k: dict(pooled={}, seeds={s: {} for s in SEEDS}) for k in CONTRASTS}
    for scope, ids in by.items():
        counts, x = weights[:, ids], cells[ids]
        den = counts.sum(axis=1)
        check((den > 0).all(), "Empty stratum in shared bootstrap")
        # Sums of these small nonnegative integers are exact in FP64.
        sampled = (counts @ x.reshape(len(ids), -1).astype(np.float64)).reshape(draws, *x.shape[1:])
        for name, (new, old) in CONTRASTS.items():
            a, b = CELLS.index(old), CELLS.index(new)
            z = sampled[:, b] - sampled[:, a]
            pooled = z.sum(axis=1, keepdims=True)
            changes = np.column_stack((z, pooled))
            scale = den[:, None] * np.array([1]*len(SEEDS) + [len(SEEDS)])
            limits = np.percentile(100*changes/scale, [2.5, 97.5], axis=0, method="linear")
            for j, seed in enumerate((*SEEDS, None)):
                take = slice(j, j+1) if seed else slice(None)
                before, after = x[:, a, take], x[:, b, take]
                diff = after-before
                net = diff.sum(axis=1)
                size, delta = before.size, int(net.sum())
                output = results[name]["seeds"][seed] if seed else results[name]["pooled"]
                output[scope] = dict(sources=len(ids), n=size, before=int(before.sum()), after=int(after.sum()),
                                     gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                                     up=int((net > 0).sum()), down=int((net < 0).sum()),
                                     tied=int((net == 0).sum()), delta=delta, delta_pp=100*delta/size,
                                     interval_pp=limits[:, j].tolist())
    return results


def reconcile(methods, paired):
    """Check paired identities and denominators separately for every scope and reader."""
    for m, c in CELLS:
        for kind, n in COUNTS.items():
            check(methods[m][c]["agreement"][kind]["n"] == n, "Lost a control or single source")
    for name, ((m, c), (base, original)) in CONTRASTS.items():
        prev, new, moves = methods[base][original], methods[m][c], paired[name]
        for s in (*SEEDS, None):
            def subset(data):
                return data["seeds"][s] if s else data["pooled"]
            points = subset(moves["estimates"])
            for label, row in subset(moves).items():
                a, b = subset(prev)[label], subset(new)[label]
                check(a["n"] == b["n"] == row["n"]
                      and row["both_correct"] + row["exact_lost"] == a["exact"]
                      and row["both_correct"] + row["exact_gained"] == b["exact"]
                      and row["both_wrong"] + row["exact_gained"] == a["n"]-a["exact"]
                      and all(row[k+"_gained"]-row[k+"_lost"] == b[k]-a[k] for k in BINARY if k in a),
                      "Unbalanced paired outcomes")
                if label.split("/")[0] == "single":
                    p = points[label]
                    check(p["n"] == a["n"] and p["sources"] == p["up"]+p["down"]+p["tied"]
                          and p["before"] == a["exact"] and p["after"] == b["exact"]
                          and p["gained"] == row["exact_gained"] and p["lost"] == row["exact_lost"]
                          and p["delta"] == b["exact"]-a["exact"], "Unpaired exact-field estimate")
        for label, row in moves["agreement"].items():
            a, b = prev["agreement"][label], new["agreement"][label]
            check(a["n"] == b["n"] == row["n"]
                  and all(row[k+"_gained"]-row[k+"_lost"] == b[k]-a[k] for k in ("covered", "correct", "errors")),
                  "Unpaired agreement events")


def score(refs, predictions):
    """Return only aggregate measurements. The sole primary is Original field at JPEG 78 vs original."""
    check(type(refs) is list and len(refs) == sum(COUNTS.values())*len(CAPTURES), "Expected all 7,680 captures")
    groups = _groups(refs)
    _population([refs[ix["original"]] for ix in groups.values()])
    _streams(predictions, len(refs))
    methods, paired, singles = _collect(refs, groups, predictions)
    for name, estimates in estimate(singles).items():
        paired[name]["estimates"] = estimates
    reconcile(methods, paired)
    point = paired[PRIMARY]["estimates"]["pooled"]["single"]
    primary = dict(point, contrast=PRIMARY, compression_loss=point["interval_pp"][1] < 0)
    return dict(primary=primary, sources=dict(COUNTS), captures=len(refs), methods=methods, paired=paired,
                bootstrap=dict(seed=RNG, draws=DRAWS, generator="PCG64", percentile="linear",
                               sources=len(singles), unit="single", group_order="sorted"))
