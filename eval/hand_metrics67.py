"""Study 67, CPU-only geometry and transcription metrics on verified records.

prepare() needs only hand_page67.verify and hand_layout67.verify outputs. Keep
the plan private. Its geometry counts all rectangles in annotation order,
including those with no text. matches[route][page] holds zero-based
(detection, rectangle) pairs sorted by detection position.

score() consumes line_pilot.reference, unique (bucket, slot) readings and
the aligned JPEG outputs. Every line cut retains failed detections. Misses
and unsupported crops use empty hypotheses and cannot earn exact credit.
A genuine empty prediction follows line_pilot. Joined pages require complete
references and preserve every detection, including extras and any empty
placeholder for unsupported geometry. Exact page text and ordered geometry
are separate outcomes. Joined strings use a single ASCII space and the
same normalization as a single line, applied only after joining.

Only plan.geometry and score() are reportable. Each cut has pooled total
and eight folder counters in the original rank order for paired intervals.
Route comparisons are later minus earlier. An increase in an error event
is a gain of that event. No decoder, image or source scan is loaded here.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import math
from unicodedata import normalize

if __package__:
    from . import line_pilot as pilot
    from . import grid_recognition as grid
else:
    import line_pilot as pilot
    import grid_recognition as grid

check = pilot.check
METHODS = ("direct", "v3", "v5")
ROUTES = ("jpeg", *METHODS)
CUTS = ("pages", "all", "strict")
FOLDERS = 8


@dataclass(frozen=True, repr=False)
class Plan:
    geometry: dict
    matches: dict
    pages: tuple
    membership: tuple
    slots: frozenset


def _quads(lines):
    out = []
    for i, row in enumerate(lines, 1):
        q = row["quad"]
        check(type(row["ordinal"]) is int and row["ordinal"] == i and len(q) == 4 and
              all(len(p) == 2 and all(math.isfinite(x) for x in p) for p in q) and
              all(grid.spotting.side(q[j-2], q[j-1], q[j]) > 0 for j in range(4)),
              "Invalid occurrence order or footprint")
        out.append(q)
    return out


def _slot(crop):
    b, s = crop["bucket"], crop["slot"]
    check(type(crop["unsupported"]) is bool, "Invalid width flag")
    if crop["unsupported"]:
        check(b is None and s is None, "Unsupported crop linked to output")
        return None
    check(type(b) is type(s) is int and b > 0 and s >= 0, "Invalid crop location")
    return b, s


def prepare(pages, layouts):
    """Pair by polygon only. Direct boxes are a known-location control."""
    counts = {m: Counter() for m in METHODS}
    matches = {m: [] for m in METHODS}
    overlaps = {m: [] for m in METHODS}
    members, pages_out, slots = {}, [], set()
    check(pages and len(pages) == len({p["id"] for p in pages}), "Missing or repeated pages")
    for page, record in zip(pages, layouts, strict=True):
        group = page["group"]
        check(page["id"] == record["id"] and set(record["routes"]) == set(METHODS)
              and type(group) is int and 0 <= group < FOLDERS, "Changed page linkage")
        targets = page["lines"]
        rects = _quads(targets)
        labels = tuple(row.get("index") for row in targets)
        check(targets and page["complete"] is (None not in labels), "Incorrect page coverage")
        for row, j in zip(targets, labels, strict=True):
            if j is None:
                check("strict" not in row and "index" not in row, "Unexpected unlabelled flags")
            else:
                check(type(j) is int and j not in members and type(row["strict"]) is bool, "Bad line linkage")
                members[j] = group, row["strict"]
        inputs = {}
        for method in METHODS:
            crops = record["routes"][method]["crops"]
            boxes = _quads(crops)
            keys = inputs[method] = tuple(map(_slot, crops))
            slots.update(k for k in keys if k is not None)
            # Never clip the actual raster footprint to the page.
            matrix = [[grid.spotting.iou(c, r) for r in rects] for c in boxes]
            pairs = grid.match(matrix)
            matches[method].append(pairs)
            overlaps[method].extend(matrix[i][j] for i, j in pairs)
            order = [j for _, j in pairs]
            if method == "direct":
                check(boxes == rects and order == list(range(len(targets))), "Changed direct crops")
            n = counts[method]
            n.update(pages=1, ref=len(rects), crops=len(boxes), matched=len(pairs),
                     missed=len(rects)-len(pairs), extra=len(boxes)-len(pairs),
                     unsupported=keys.count(None), unsupported_matched=sum(keys[i] is None for i, _ in pairs),
                     order_pairs=len(pairs)*(len(pairs)-1)//2,
                     inversions=sum(a > b for a, b in combinations(order, 2)),
                     ordered_pages=int(len(boxes) == len(rects) and order == list(range(len(rects)))),
                     outside=sum(any(not (0 <= x <= page["width"] and 0 <= y <= page["height"])
                                     for x, y in q) for q in boxes))
            for label, domain in (
                    ("labelled", {j for j, k in enumerate(labels) if k is not None}),
                    ("unlabelled", {j for j, k in enumerate(labels) if k is None}),
                    ("strict", {j for j, r in enumerate(targets) if r.get("strict")})):
                hits = len(domain.intersection(order))
                n[label+"_ref"] += len(domain)
                n[label+"_matched"] += hits
                n[label+"_missed"] += len(domain)-hits
        pages_out.append((group, labels, inputs))
    check(set(members) == set(range(len(members))), "Noncontiguous reference indices")
    for m, values in overlaps.items():
        total = math.fsum(values)
        counts[m] = dict(counts[m], iou_sum=total, mean_iou=total/len(values) if values else None,
                         min_iou=min(values, default=None))
    return Plan(counts, {m: tuple(parts) for m, parts in matches.items()}, tuple(pages_out),
                tuple(members[j] for j in range(len(members))), frozenset(slots))


def edits(ref, hyp, *, align=False):
    """Myers bit vectors over reference prefixes. Optional gcer-compatible traceback.

    A bit in plus/minus means +1/-1 for the distance change down one row.
    The prefix cost at row i thus starts at the column index and adds the
    signed bit counts through row i. Prefer diagonal, deletion, insertion
    in that order, including on ties with repeated clusters.
    """
    n = len(ref)
    if n == 0:
        return len(hyp), []
    masks = {}
    for i, symbol in enumerate(ref):
        masks[symbol] = masks.get(symbol, 0) | (1 << i)
    last, full = 1 << (n-1), (1 << n)-1
    plus, minus, distance = full, 0, n
    columns = [(plus, minus)]
    for symbol in hyp:
        eq = masks.get(symbol, 0)
        same = eq | minus
        carry = (((eq & plus) + plus) ^ plus) | eq
        inc = minus | ~(carry | plus)
        dec = plus & carry
        distance += bool(inc & last) - bool(dec & last)
        inc = (inc << 1) | 1
        plus = ((dec << 1) | ~(same | inc)) & full
        minus = same & inc
        if align:
            columns.append((plus, minus))
    if not align:
        return distance, []

    def cost(i, j):
        pos, neg = columns[j]
        mask = (1 << i)-1
        return j + (pos & mask).bit_count() - (neg & mask).bit_count()

    ok = [False]*n
    i, j, value = n, len(hyp), distance
    while i and j:
        diff = ref[i-1] != hyp[j-1]
        if value == cost(i-1, j-1) + diff:
            ok[i-1] = not diff
            i, j, value = i-1, j-1, value-diff
        elif value == cost(i-1, j) + 1:
            i, value = i-1, value-1
        else:
            j, value = j-1, value-1
    return distance, ok


@dataclass(frozen=True, repr=False)
class _Text:
    raw: str
    norm: str
    digits: tuple
    values: tuple


def _parse(raw):
    digits = pilot.digits(raw)
    return _Text(raw, pilot.normalized(raw), digits, tuple(map(int, digits)))


def measure(ref, hyp, chars):
    """Equivalent to line_pilot.measure for actual observations, including unseen code points."""
    g = pilot.gcer
    units = g.seg(ref.norm)
    ge, aligned = edits(units, g.seg(hyp.norm), align=True)
    ce, _ = edits(ref.norm, hyp.norm)
    words = ref.norm.split()
    we, _ = edits(words, hyp.norm.split())
    nfc = normalize("NFC", hyp.raw)
    unseen = [j for j, c in enumerate(ref.raw) if c not in chars]
    matched = edits(ref.raw, nfc, align=True)[1] if unseen else []
    has_digits = bool(ref.digits)
    c = Counter(n=1, g_err=ge, g_ref=len(units), cp_err=ce, cp_ref=len(ref.norm), w_err=we, w_ref=len(words),
                literal=ref.raw == hyp.raw, nfc=ref.raw == nfc, exact=ref.norm == hyp.norm,
                empty_ids=not hyp.raw, empty_output=not hyp.norm, empty_ref=not ref.norm,
                nonempty_on_empty=not ref.norm and bool(hyp.norm), empty_on_nonempty=bool(ref.norm) and not hyp.norm,
                digit_refs=has_digits, no_digit_refs=not has_digits, digits_ok=has_digits and ref.digits == hyp.digits,
                value_ok=has_digits and ref.values == hyp.values, invented_digits=not has_digits and bool(hyp.digits),
                script_only=ref.values == hyp.values and ref.digits != hyp.digits,
                unseen_lines=bool(unseen), unseen_cp=len(unseen), unseen_cp_ok=sum(matched[j] for j in unseen),
                unseen_wrong=bool(unseen) and ref.norm != hyp.norm, conj_ref=0, conj_ok=0)
    for cluster, ok in zip(units, aligned, strict=True):
        if g.VIRAMA not in cluster:
            continue
        kind = g.conj_class(cluster)
        if kind:
            c.update(conj_ref=1, conj_ok=int(ok))
            c["conj_ref_" + kind] += 1
            c["conj_ok_" + kind] += int(ok)
    return c


def _changes(x, y, a, b):
    out = Counter(n=1, changed_raw=x.raw != y.raw, changed_normalized=x.norm != y.norm,
                  changed_values=x.values != y.values,
                  changed_script_only=x.digits != y.digits and x.values == y.values,
                  fewer_g=b["g_err"] < a["g_err"], more_g=b["g_err"] > a["g_err"],
                  tied_g=b["g_err"] == a["g_err"], g_delta=b["g_err"]-a["g_err"])
    for key in ("literal", "nfc", "exact", "value_ok", "digits_ok", "invented_digits", "empty_output"):
        out[key+"_gained"] = int(b[key] > a[key])
        out[key+"_lost"] = int(b[key] < a[key])
    return out


def _buckets():
    return {cut: dict(total=Counter(), folders=[Counter() for _ in range(FOLDERS)]) for cut in CUTS}


def _collect(report, group, cuts, text, outputs, chars):
    def add(target, counts):
        # Counter.update copies the first row as-is. Emit integer counts even for singleton groups.
        counts = {k: int(v) for k, v in counts.items()}
        for cut in cuts:
            target[cut]["total"].update(counts)
            target[cut]["folders"][group].update(counts)

    ref = _parse(text)
    cache, values, counts = {}, {}, {}
    for route, (raw, flags) in outputs.items():
        if raw not in cache:
            hyp = _parse(raw)
            cache[raw] = hyp, measure(ref, hyp, chars)
        values[route], base = cache[raw]
        row = counts[route] = base.copy()
        row.update(flags)
        if row["forced"]:
            row["literal"] = row["nfc"] = row["exact"] = 0
            row["unseen_wrong"] = row["unseen_lines"]
        add(report["routes"][route], row)
    for a, b in combinations(ROUTES, 2):
        add(report["paired"][b+"_minus_"+a], _changes(values[a], values[b], counts[a], counts[b]))


def score(plan, refs, observations, archive):
    """Return one decoder's aggregate report. Preserve all logical uses of shared slots."""
    check(len(refs.lines) == len(archive) == len(plan.membership)
          and all(type(s) is str for s in archive), "Incomplete archived predictions")
    indices = [(line.bucket, line.slot) for line in refs.lines]
    check(indices == sorted(set(indices))
          and plan.membership == tuple((line.folder, line.strict) for line in refs.lines)
          and all(type(line.text) is str and type(line.folder) is int and type(line.strict) is bool
                  for line in refs.lines), "Reference alignment changed")
    check(plan.slots == observations.keys()
          and all(type(b) is type(i) is int and type(raw) is str for (b, i), raw in observations.items()),
          "Missing, extra or invalid crop predictions")
    report = dict(routes={k: _buckets() for k in ROUTES},
                  paired={b+"_minus_"+a: _buckets() for a, b in combinations(ROUTES, 2)})
    chars = set(refs.characters)
    for pos, (group, labels, inputs) in enumerate(plan.pages):
        complete = None not in labels
        readings, by_ref = {}, {}
        for method in METHODS:
            readings[method] = ["" if k is None else observations[k] for k in inputs[method]]
            by_ref[method] = {j: i for i, j in plan.matches[method][pos]}

        for j, index in enumerate(labels):
            if index is None:
                continue
            ref = refs.lines[index]
            outputs = {}
            for route in ROUTES:
                i = j if route == "jpeg" else by_ref[route].get(j)
                missing = i is None
                unsupported = not missing and route != "jpeg" and inputs[route][i] is None
                raw = archive[index] if route == "jpeg" else "" if missing else readings[route][i]
                failed = missing or unsupported
                outputs[route] = raw, dict(missed=int(missing), unsupported=int(unsupported), forced=int(failed),
                                           matched_empty=int(not failed and not raw))
            _collect(report, group, ("all", "strict") if ref.strict else ("all",), ref.text, outputs, chars)

        if complete:
            text = " ".join(refs.lines[k].text for k in labels)
            outputs = {}
            for route in ROUTES:
                if route == "jpeg":
                    raw = [archive[k] for k in labels]
                    used = set(range(len(raw)))
                    unsupported = 0
                else:
                    raw = readings[route]
                    used = set(by_ref[route].values())
                    unsupported = inputs[route].count(None)
                extras = [s for i, s in enumerate(raw) if i not in used]
                outputs[route] = " ".join(raw), dict(
                    ref_lines=len(labels), crops=len(raw), missed=len(labels)-len(used),
                    extra=len(extras), extra_nonempty=sum(bool(s) for s in extras),
                    unsupported=unsupported, no_crops=int(not raw), all_empty=int(not any(raw)))
            _collect(report, group, ("pages",), text, outputs, chars)
    return report
