"""Score study 86 from the caller's sealed, digest-ordered references and decoded lists.

The caller authenticates the files, value exclusions and original ink region
projection, and uses print_tracking_metrics.decode to bind each row in order.
Here every region counts. No output is joined, normalized beyond NFC,
thresholded away, or corrected. As in study 83, digit diagnostics require
one located region. Digit value ignores script but keeps leading zeroes.
Changed punctuation counts digits from the right and currency from the left.
marks_exact requires a located nonempty answer with both mark tests intact.
It does not require the right digits. A pair overlap can be a mere sliver.

methods[arm][capture] follows study 83's pooled, seeds and agreement
tables. across[arm] adds those counts over the two separate captures.
The amount and digits scopes share all factors including the
format of the paired amount. Agreement counts each image once. high_wrong
includes empty singleton regions, high_wrong_answer excludes them.

both[arm] and paired[contrast] require exactness in BOTH captures of each
view for each seed, except explicit /original and /jpeg65 contrasts.
Pooled gains and losses count source-seed transitions. up/down/tied refer
to the net change per source. Only the amount and digits views enter the
shared source bootstrap. No individual source or prediction is returned.
"""
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import product
import re

if __package__:
    from . import print_captures83_metrics as old
else:
    import print_captures83_metrics as old

check, ev, SEEDS = old.check, old.ev, old.SEEDS
ARMS = ("digits", "marks", "jpeg", "joint")
CAPTURES = ("original", "jpeg65")
SINGLE = ("amount", "digits")
COUNTS = dict(single=1536, code=384, bn=192, en=192, pair=128, blank=64)
DESIGN = dict(face=old.DESIGN["face"], size=(17, 23, 29, 35), contrast=(96, 182),
              script=("ascii", "bengali", "alternating", "block"), format=("bare", "grouped"))
FACTORS = old.DIMENSIONS
KEYS = {*ev.IDENTITY, *FACTORS, "group", "kind", "view", "capture", "words"}
PAIRS = (("marks", "digits"), ("joint", "marks"), ("jpeg", "digits"), ("joint", "jpeg"))
PLAN = {a+"-"+b: tuple(int(k == a)-int(k == b) for k in ARMS) for a, b in PAIRS}
PLAN["interaction"] = (1, -1, -1, 1)
PRIMARY = "marks-digits"
DRAWS, RNG = 5000, 8601


def _number(text, n, leading, pattern, first, fmt):
    digits = ev.digits(text)
    check(len(digits) == n and set(digits) <= set("0123456789০১২৩৪৫৬৭৮৯")
          and (int(digits[0]) == 0) == leading and int(digits[int(leading)]) != 0,
          "Invalid length or leading zero")
    for j, ch in enumerate(digits):
        flip = (pattern == "alternating" and j % 2 == 1) or (pattern == "block" and j >= n//2)
        check(ch.isascii() == ((first == "ascii") ^ flip), "Incorrect digit script")
    if fmt is not None:
        whole = digits[:-2]
        if fmt == "grouped":
            front, tail = whole[:-3], whole[-3:]
            while front:
                front, tail = front[:-2], front[-2:]+","+tail
            whole = "৳"+tail
        check(text == whole+"."+digits[-2:], "Incorrect amount marks")
    return digits


def _source(row, paired_digits):
    """Validate only fixed metadata and labels. Never select on detected ink or readings."""
    kind = row["kind"]
    if kind == "blank":
        check(all(row[k] is None for k in FACTORS), "Unexpected paper factors")
        return
    check(all(type(row[k]) is type(DESIGN[k][0]) and row[k] in DESIGN[k]
              for k in ("face", "size", "contrast")), "Unexpected typography")
    words = row["words"]
    text = words[0]["text"]
    if kind in ("bn", "en"):
        check(all(row[k] is None for k in FACTORS[3:]) and not ev.digits(text)
              and ev.script(text) == ("bengali" if kind == "bn" else "latin"), "Changed word control")
        return
    n, leading, first, pattern, fmt = (row[k] for k in ("length", "leading", "first", "script", "format"))
    check(type(n) is int and type(leading) is bool and pattern in DESIGN["script"]
          and first in DESIGN["script"][:2] and (pattern == first or pattern in DESIGN["script"][2:]),
          "Unexpected numeric factors")
    if kind == "code":
        letters = [i for i, c in enumerate(text) if c.isascii() and c.isalpha()]
        check(fmt is None and len(text) == n and n in (10, 12) and len(letters) == 2
              and 2 <= letters[0] < letters[1] < n-1, "Changed code control")
        _number(text, n-2, leading, pattern, first, None)
    elif kind == "pair":
        check(fmt == "bare" and n in (8, 10) and words[0]["box"][2] < words[1]["box"][0],
              "Changed two-value control")
        _number(text, n, leading, pattern, first, fmt)
        other = "ascii" if first == "bengali" else "bengali"
        _number(words[1]["text"], 18-n, not leading, pattern, other if pattern != first else first, fmt)
    else:
        check(n in (8, 10, 12) and fmt in DESIGN["format"]
              and _number(text, n, leading, pattern, first, fmt) == paired_digits,
              "Unpaired amount and digit spellings")


def _population(originals):
    check(Counter(r["kind"] for r in originals) == COUNTS, "Unbalanced source roster")
    singles = [r for r in originals if r["kind"] == "single"]
    cells = tuple(product(*DESIGN.values()))

    def factors(r):
        return tuple(r[k] for k in DESIGN)

    check(Counter((factors(r), r["length"], r["leading"]) for r in singles)
          == {k: 1 for k in product(cells, (8, 10, 12), (True, False))}, "Wrong amount grid")
    mixed = [c for c in cells if c[3] in DESIGN["script"][2:]]
    check(Counter((factors(r), r["first"]) for r in singles if r["script"] != r["first"])
          == {k: 3 for k in product(mixed, DESIGN["script"][:2])}, "Unbalanced mixed first script")


def _groups(refs):
    check(type(refs) is list and len(refs) == 2*(sum(COUNTS.values()) + COUNTS["single"]),
          "Expected every capture")
    groups, previous = defaultdict(dict), ""
    for i, r in enumerate(refs):
        check(type(r) is dict and r.keys() == KEYS and all(type(r[k]) is str for k in
              ("id", "group", "kind", "view", "capture")) and r["kind"] in COUNTS
              and r["view"] in (SINGLE if r["kind"] == "single" else (r["kind"],))
              and r["capture"] in CAPTURES and type(r["width"]) is type(r["height"]) is int
              and (r["width"], r["height"]) == (512, 80) and r["id"] > previous
              and all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("id", "group"))
              and r["id"] == r["image_sha256"] and r["img"] == r["id"]+".png", "Invalid image roster")
        previous = r["id"]
        words = r["words"]
        check(type(words) is list and len(words) == {"pair": 2, "blank": 0}.get(r["kind"], 1)
              and all(type(w) is dict and w.keys() == {"box", "text"} and w["text"]
                      and ev.valid_word(dict(w, score=1), 512, 80) and w["text"] == ev.nfc(w["text"])
                      for w in words), "Invalid source words")
        group = groups[r["group"]]
        key = r["view"], r["capture"]
        check(key not in group, "Repeated source view or capture")
        group[key] = i

    originals = []
    for slots in groups.values():
        first = refs[next(iter(slots.values()))]
        single = first["kind"] == "single"
        views = SINGLE if single else (first["kind"],)
        check(slots.keys() == set(product(views, CAPTURES)), "Missing or extra source view or capture")
        for (v, _), i in slots.items():
            row = refs[i]
            check(all(type(row[k]) is type(first[k]) and row[k] == first[k] for k in ("kind", *FACTORS))
                  and row["words"] == refs[slots[v, "original"]]["words"], "Reference changed within a source")
        original = refs[slots[views[0], "original"]]
        _source(original, refs[slots["digits", "original"]]["words"][0]["text"] if single else None)
        originals.append(original)
    _population(originals)
    return groups


def _streams(predictions, n):
    check(type(predictions) is dict and predictions.keys() == set(ARMS), "Expected all four arms")
    for streams in predictions.values():
        check(type(streams) is dict and streams.keys() == set(SEEDS)
              and all(type(s) is int for s in streams), "Missing or unexpected reader")
        for stream in streams.values():
            check(type(stream) is list and len(stream) == n, "Incomplete observation stream")
            for words in stream:
                check(type(words) is list and all(type(w) is dict and "score" in w
                      and (type(w["score"]) is int or
                           (type(w["score"]) is Decimal and w["score"].is_finite()))
                      and ev.valid_word(w, 512, 80) for w in words), "Invalid decoded observation")


def _scopes(r):
    view = r["view"]
    yield view
    if view in SINGLE:
        for k in DESIGN:
            yield f"{view}/{k}/{r[k]}"
        yield view+"/style/"+("bold" if r["face"].endswith("-Bold") else "regular")
    if view in (*SINGLE, "code"):
        if view == "code":
            yield "code/script/"+r["script"]
        yield view+"/leading/"+("yes" if r["leading"] else "no")
        yield f"{view}/length/{r['length']}"
        if r["first"] != r["script"]:
            yield view+"/first/"+r["first"]
    if view == "pair":
        yield "pair/script/"+r["script"]


def measure(ref, words):
    """Reuse the study 83 exact region, punctuation, digit script and score rules."""
    c = old.measure(dict(ref, kind="single") if ref["kind"] == "code" else ref, words)
    if ref["kind"] == "single":
        c["marks_exact"] = int(c["positions"] and c["nonempty"]
                               and not (c["punctuation_changed"] or c["currency_changed"]))
    return c


def _collect(refs, groups, predictions):
    tables = {a: {c: old._table() for c in CAPTURES} for a in ARMS}
    across = {a: old._table() for a in ARMS}
    exact = defaultdict(dict)
    for group, slots in groups.items():
        for view, capture in slots:
            if capture != "original":
                continue
            ref = refs[slots[view, capture]]
            labels = tuple(_scopes(ref))
            rows = []
            for cap in CAPTURES:
                i = slots[view, cap]
                matrix = []
                for arm in ARMS:
                    readers = [predictions[arm][s][i] for s in SEEDS]
                    counts = [measure(ref, w) for w in readers]
                    rule = old.agreement(readers, counts)
                    old._add(tables[arm][cap], labels, counts, rule)
                    old._add(across[arm], [view], counts, rule)
                    matrix.append([c["exact"] for c in counts])
                rows.append(matrix)
            exact[view][group] = labels, rows
    methods = {a: {c: old._finish(t) for c, t in captures.items()} for a, captures in tables.items()}
    return methods, {a: old._finish(t) for a, t in across.items()}, exact


def _table():
    return dict(pooled={}, seeds={s: {} for s in SEEDS})


def _tables(t):
    return (*(t["seeds"][s] for s in SEEDS), t["pooled"])


def _contrast(paired, label, x, weights=None):
    """x is source × arm × reader. Keep all three readers of any drawn source."""
    import numpy as np

    n = len(x)
    if weights is not None:
        # All sums of these small integer counts are exact in double precision.
        sampled = (weights @ x.reshape(n, -1).astype(np.float64)).reshape(len(weights), *x.shape[1:])
    for name, coef in PLAN.items():
        diff = coef @ x
        if weights is not None:
            changes = coef @ sampled
            rates = np.column_stack((changes, changes.sum(axis=1)))
            denom = n * np.array([1]*len(SEEDS) + [len(SEEDS)])
            limits = np.percentile(100*rates/denom, [2.5, 97.5], axis=0, method="linear")
        for j, output in enumerate(_tables(paired[name])):
            take = slice(j, j+1) if j < len(SEEDS) else slice(None)
            step = diff[:, take]
            net = step.sum(axis=1)
            delta = int(net.sum())
            p = output[label] = dict(sources=n, n=step.size, delta=delta, delta_pp=100*delta/step.size,
                                     up=int((net > 0).sum()), down=int((net < 0).sum()), tied=int((net == 0).sum()))
            if weights is not None:
                p["interval_pp"] = limits[:, j].tolist()
            if name == "interaction":
                # A difference of two binary transitions can have either magnitude.
                p.update(plus_one=int((step == 1).sum()), minus_one=int((step == -1).sum()),
                         plus_two=int((step == 2).sum()), minus_two=int((step == -2).sum()))
            else:
                p.update(before=int(x[:, coef.index(-1), take].sum()), after=int(x[:, coef.index(1), take].sum()),
                         gained=int((step > 0).sum()), lost=int((step < 0).sum()))


def estimate(exact, *, draws=DRAWS):
    """One joint source draw for both views, uncompressed, JPEG and their conjunction.

    Input maps each view and group to (scope names, capture × arm × seed
    exact flags). Strata and non-amount controls are descriptive only.
    """
    import numpy as np

    n = len(exact["amount"])
    check(0 < n <= 65535 and type(draws) is int and draws >= 2
          and exact["digits"].keys() == exact["amount"].keys(), "Incomplete paired views")
    rng = np.random.Generator(np.random.PCG64(RNG))
    weights = np.empty((draws, n), dtype=np.uint16)
    for i in range(draws):
        weights[i] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    paired = {name: _table() for name in PLAN}
    both = {arm: _table() for arm in ARMS}
    for view, groups in exact.items():
        keys = sorted(groups)
        x = np.asarray([groups[g][1] for g in keys])
        check(x.shape == (len(keys), 2, len(ARMS), len(SEEDS)) and ((x == 0) | (x == 1)).all(),
              "Expected binary exact readings")
        x = x.astype(np.int64)
        w = weights if view in SINGLE else None
        for i, capture in enumerate(CAPTURES):
            _contrast(paired, view+"/"+capture, x[:, i], w)
        scopes = defaultdict(list)
        for i, g in enumerate(keys):
            labels = groups[g][0]
            check(view in labels and len(set(labels)) == len(labels), "Unexpected source scopes")
            for label in labels:
                scopes[label].append(i)
        for label, ids in scopes.items():
            joint = x[ids, 0] * x[ids, 1]
            _contrast(paired, label, joint, w if view == label else None)
            for k, arm in enumerate(ARMS):
                for j, output in enumerate(_tables(both[arm])):
                    take = slice(j, j+1) if j < len(SEEDS) else slice(None)
                    hits = int(joint[:, k, take].sum())
                    size = joint[:, k, take].size
                    a, b = (int(v)-hits for v in x[ids, :, k, take].sum(axis=(0, 2)))
                    output[label] = dict(n=size, exact=hits, original_only=a, jpeg65_only=b, neither=size-hits-a-b)
    return both, paired


def reconcile(methods, across, both, paired):
    """Cross-check the paired arithmetic against the two independent capture tables."""
    for arm in ARMS:
        orig, jpeg = [methods[arm][c] for c in CAPTURES]
        for view, total in across[arm]["agreement"].items():
            left, right = orig["agreement"][view], jpeg["agreement"][view]
            n = COUNTS["single" if view in SINGLE else view]
            check(left["n"] == right["n"] == n and all(total[k] == left[k]+right[k] for k in
                  ("n", "covered", "correct", "errors")), "Unbalanced agreement")
        for a, b, together in zip(_tables(orig), _tables(jpeg), _tables(both[arm]), strict=True):
            for scope, c in together.items():
                check(a[scope]["n"] == b[scope]["n"] == c["n"] and min(c.values()) >= 0
                      and c["exact"]+c["original_only"] == a[scope]["exact"]
                      and c["exact"]+c["jpeg65_only"] == b[scope]["exact"]
                      and c["neither"] == c["n"]-a[scope]["exact"]-c["jpeg65_only"],
                      "Changed both-capture denominator")
    for j, interactions in enumerate(_tables(paired["interaction"])):
        for scope, item in interactions.items():
            view, _, capture = scope.partition("/")
            tables, key = (({a: methods[a][capture] for a in ARMS}, view)
                           if capture in CAPTURES else (both, scope))
            changes = {}
            for new, old_arm in PAIRS:
                p = _tables(paired[new+"-"+old_arm])[j][scope]
                a, b = [_tables(tables[k])[j][key] for k in (old_arm, new)]
                check(a["n"] == b["n"] == p["n"] == item["n"]
                      and p["before"] == a["exact"] and p["after"] == b["exact"]
                      and p["delta"] == b["exact"]-a["exact"] == p["gained"]-p["lost"],
                      "Unpaired exact readings")
                changes[new+"-"+old_arm] = p["delta"]
            check(item["delta"] == changes["joint-marks"]-changes["jpeg-digits"]
                  == changes["joint-jpeg"]-changes["marks-digits"]
                  == item["plus_one"]-item["minus_one"]+2*(item["plus_two"]-item["minus_two"]),
                  "Unbalanced interaction")


def decision(paired, across):
    """Only Marks minus Digits can qualify for a new research test."""
    comparison = paired[PRIMARY]
    pooled = comparison["pooled"]
    seeds = {s: comparison["seeds"][s]["amount"]["delta"] for s in SEEDS}
    controls = {v: pooled[v]["delta"] for v in ("digits", "code", "bn", "en")}
    errors = {a: across[a]["agreement"]["amount"]["errors"] for a in ("digits", "marks")}
    checks = dict(positive_lower=pooled["amount"]["interval_pp"][0] > 0,
                  all_seeds_positive=min(seeds.values()) > 0,
                  **{"preserve_"+v: delta >= 0 for v, delta in controls.items()},
                  wrong_agreement=errors["marks"] <= errors["digits"])
    failed = [name for name, passed in checks.items() if not passed]
    return dict(checks=checks, failed=failed, advance_marks=not failed, seed_changes=seeds,
                both_capture_changes=controls, wrong_agreement=errors,
                agreement_captures=across["digits"]["agreement"]["amount"]["n"])


def score(refs, predictions):
    """Primary is both-capture amount exactness, pooled over source-seed pairs."""
    groups = _groups(refs)
    _streams(predictions, len(refs))
    methods, across, exact = _collect(refs, groups, predictions)
    both, paired = estimate(exact)
    reconcile(methods, across, both, paired)
    primary = dict(paired[PRIMARY]["pooled"]["amount"], contrast=PRIMARY, endpoint="both/amount")
    return dict(primary=primary, decision=decision(paired, across), methods=methods, across=across, both=both,
                paired=paired, sources=dict(COUNTS), views=len(refs)//2, captures=len(refs),
                bootstrap=dict(seed=RNG, draws=DRAWS, generator="PCG64", percentile="linear",
                               sources=COUNTS["single"], unit="single", group_order="sorted"))
