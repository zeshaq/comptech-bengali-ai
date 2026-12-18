"""Offline study 79 geometry. No pixels, transcripts, models or file access.

Both APIs take aligned page lists. Each record has width, height, folder_group,
image_sha256, boxes and links. A link is [bucket, slot] or None. The four
routes hold lists of pages of integer half-open [left, top, right, bottom]
boxes. Keep base proposal indices for median and learned, even on ties or
overlaps. Direct uses the reference order.

correspondence(records, routes) returns one tuple of zero-based
(proposal, reference) pairs per page, fixed using base at IoU >= 0.50.
It also supports small synthetic rosters. Keep these indices private.

measure(records, routes) enforces the full internal comparison and returns
aggregate counts and fractions only. routes contains the original study 74
independent assignments at each threshold. fixed retains every baseline
pair, including unlinked targets and any that no longer match. Its signed
errors are (target edge - route edge) / ORIGINAL proposal height. absolute
reports each edge's mean absolute error, mae averages all four. Direct
uses the matched reference itself. Empty means are None.

Each comparisons entry goes from the second named method to the first.
Fresh events count reference and proposal membership, pair identity and
complete and ordered pages separately. A gained pair can have previously
been eligible but unselected. fixed events measure crossing the threshold
on the same old pairs regardless of any reassignment. Slice membership is
always defined by the reference. Only the three prespecified fresh count
checks enter gates. Reading and crop support require separate assessment.
The gate requires no net loss of learned vs base matches at either threshold
or ordered pages at 0.50. Rank coverage and edge bounds cannot authenticate
the file bytes or prove proposal order. The caller must verify both.
"""
from collections import Counter
from fractions import Fraction
from math import fsum
import re

if __package__:
    from . import hand_measure74 as detector
else:
    import hand_measure74 as detector


METHODS = ("base", "median", "learned", "direct")
CONTRASTS = (("learned", "base"), ("learned", "median"), ("median", "base"))
SLICES = ("all", "linked", "unlinked", "portrait", "landscape", "edge", "interior", "close", "isolated")
FIELDS = ("width", "height", "folder_group", "boxes")
EDGES = ("left", "top", "right", "bottom")
THRESHOLDS = (50, 75)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _reachable(origin, box):
    """Clamp offsets first and round absolute pixel edges to even, as in margins79.correct.

    Since box is already on the page, clipping cannot add an admissible
    interior point. A degenerate update would retain origin, also admissible.
    """
    h = origin[3]-origin[1]
    for a, b, divisor in zip(origin, box, (2, 4, 2, 4), strict=True):
        delta = Fraction(h, divisor)
        if not round(a-delta) <= b <= round(a+delta):
            return False
    return True


def _validate(records, routes, *, full):
    _check(type(records) in (list, tuple) and records and type(routes) is dict
           and routes.keys() == set(METHODS) and all(type(v) in (list, tuple) and len(v) == len(records)
                                                   for v in routes.values()), "Incomplete route roster")
    images, slots, groups = set(), set(), set()
    n = 0
    for p, rec in enumerate(records):
        _check(type(rec) is dict and rec.keys() == {*FIELDS, "links", "image_sha256"}, "Unexpected metadata")
        w, h, group = rec["width"], rec["height"], rec["folder_group"]
        _check(type(w) is type(h) is int and min(w, h) > 0 and type(group) is int and group in range(41, 61),
               "Wrong dimensions or folder")
        groups.add(group)
        digest = rec["image_sha256"]
        _check(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) and digest not in images,
               "Invalid or repeated page")
        images.add(digest)
        refs = detector._rectangles(rec["boxes"], w, h)
        links = rec["links"]
        _check(refs and len(set(refs)) == len(refs) and type(links) in (list, tuple)
               and len(links) == len(refs), "Invalid references or link alignment")
        n += len(refs)
        for link in links:
            if link is not None:
                _check(type(link) in (list, tuple) and len(link) == 2 and all(type(x) is int for x in link)
                       and link[0] > 0 and link[1] >= 0 and tuple(link) not in slots, "Invalid or reused link")
                slots.add(tuple(link))
        _check(detector._rectangles(routes["direct"][p], w, h) == refs, "Direct must reproduce every reference")
        base = routes["base"][p]
        detector._rectangles(base, w, h)
        for name in ("median", "learned"):
            boxes = routes[name][p]
            detector._rectangles(boxes, w, h)
            _check(len(boxes) == len(base), "Proposal count changed")
            if full:
                _check(all(_reachable(a, b) for a, b in zip(base, boxes)), "Margin outside permitted range")
    if full:
        _check(len(images) == 80 and n == 1410 and len(slots) == 1405 and groups == set(range(41, 61)),
               "Incomplete comparison population")


def _matches(records, pages, threshold):
    return [detector.match(r["boxes"], boxes, r["width"], r["height"], threshold)
            for r, boxes in zip(records, pages, strict=True)]


def correspondence(records, routes):
    """Freeze geometry at base@50. Never use link presence to resolve an assignment."""
    _validate(records, routes, full=False)
    return _matches(records, routes["base"], 50)


def _strata(r):
    w, h, boxes = r["width"], r["height"], r["boxes"]
    slices = detector._strata(boxes, w, h)
    all_refs = set(range(len(boxes)))
    linked = {i for i, slot in enumerate(r["links"]) if slot is not None}
    slices.update(all=all_refs, linked=linked, unlinked=all_refs-linked,
                  landscape=all_refs if w > h else set(), portrait=all_refs if w <= h else set())
    return slices


def _iou(a, b):
    def area(rect):
        x, y, u, v = rect
        return (u-x)*(v-y)
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return Fraction(inter, area(a)+area(b)-inter)


def _fixed(records, routes, pairs, slices):
    """Each row stores method-specific (IoU, normalized edges, four-edge MAE)."""
    rows = {s: [] for s in SLICES}
    for p, matched in enumerate(pairs):
        for j, i in matched:
            target = records[p]["boxes"][i]
            origin = routes["base"][p][j]
            h = origin[3]-origin[1]
            row = {}
            for name in METHODS:
                box = routes[name][p][i if name == "direct" else j]
                edges = tuple(Fraction(a-b, h) for a, b in zip(target, box))
                row[name] = _iou(target, box), edges, sum(map(abs, edges))/4
            for s, refs in slices[p].items():
                if i in refs:
                    rows[s].append(row)
    return rows


def _errors(rows, name):
    values = [row[name] for row in rows]
    def avg(terms):
        return fsum(terms)/len(values) if values else None
    return dict(n=len(values), exact_boxes=sum(x == 1 for x, _, _ in values),
                mean_iou=avg(x for x, _, _ in values), mae=avg(e for _, _, e in values),
                signed={s: avg(d[j] for _, d, _ in values) for j, s in enumerate(EDGES)},
                absolute={s: avg(abs(d[j]) for _, d, _ in values) for j, s in enumerate(EDGES)},
                **{f"iou{t}": sum(x*100 >= t for x, _, _ in values) for t in THRESHOLDS})


def _events(n, old, new):
    return dict(n=n, before=len(old), after=len(new), gained=len(new-old), lost=len(old-new),
                retained=len(old & new), neither=n-len(old | new))


def _crossings(rows, after, before):
    out = dict(n=len(rows), iou_improved=sum(r[after][0] > r[before][0] for r in rows),
               iou_worse=sum(r[after][0] < r[before][0] for r in rows),
               mae_improved=sum(r[after][2] < r[before][2] for r in rows),
               mae_worse=sum(r[after][2] > r[before][2] for r in rows))
    for threshold in THRESHOLDS:
        old, new = ({i for i, r in enumerate(rows) if r[name][0]*100 >= threshold}
                    for name in (before, after))
        out[f"iou{threshold}"] = _events(len(rows), old, new)
    return out


def _pages(matches, records, boxes, ordered):
    return {p for p, pairs in enumerate(matches)
            if len(pairs) == len(records[p]["boxes"]) == len(boxes[p])
            and (not ordered or all(i == j for j, i in pairs))}


def _fresh(records, routes, after, before, threshold, assigned, slices):
    """Reoptimize the matching separately and account for changes of partner."""
    old, new = assigned[before], assigned[after]
    identities, proposals = Counter(), Counter()
    references = {s: Counter() for s in SLICES}
    for p, (a, b) in enumerate(zip(old, new, strict=True)):
        prev, curr = set(a), set(b)
        kept = prev & curr
        old_p, new_p = {j for j, _ in a}, {j for j, _ in b}
        old_r, new_r = {i for j, i in a}, {i for j, i in b}
        proposals.update(_events(len(routes["base"][p]), old_p, new_p))
        proposals["reassigned"] += len(old_p & new_p)-len(kept)
        for s, refs in slices[p].items():
            references[s].update(_events(len(refs), old_r & refs, new_r & refs))
            references[s]["reassigned"] += len((old_r & new_r) & refs)-sum(i in refs for _, i in kept)
        def eligible(pair, method):
            j, i = pair
            return _iou(records[p]["boxes"][i], routes[method][p][j])*100 >= threshold
        gained, lost = curr-prev, prev-curr
        previous_hits = sum(eligible(pair, before) for pair in gained)
        remaining_hits = sum(eligible(pair, after) for pair in lost)
        identities.update(retained=len(kept), gained=len(gained), lost=len(lost),
                          gained_already_eligible=previous_hits, gained_crossing=len(gained)-previous_hits,
                          lost_still_eligible=remaining_hits, lost_crossing=len(lost)-remaining_hits)
    pages = {}
    for ordered, field in ((False, "complete_pages"), (True, "ordered_pages")):
        pages[field] = _events(len(records), _pages(old, records, routes[before], ordered),
                               _pages(new, records, routes[after], ordered))
    overall = references.pop("all")
    return dict(references=dict(overall), proposals=dict(proposals), pairs=dict(identities),
                breakdown={s: dict(c) for s, c in references.items()}, **pages)


def _exposure(records, routes, pairs, fixed):
    linked = sum(link is not None for r in records for link in r["links"])
    folders = {r["folder_group"] for r in records}
    primary = {r["folder_group"] for r, assigned in zip(records, pairs)
               if any(r["links"][i] is not None for _, i in assigned)}
    references = sum(len(r["boxes"]) for r in records)
    proposals = sum(map(len, routes["base"]))
    changes = {}
    for name in ("median", "learned"):
        changed = [sum(tuple(a) != tuple(b) for a, b in zip(old, new))
                   for old, new in zip(routes["base"], routes[name])]
        changes[name] = dict(boxes=sum(changed), pages=sum(bool(n) for n in changed))
    return dict(pages=len(records), folders=len(folders), references=references, linked=linked,
                unlinked=references-linked, fully_linked_pages=sum(None not in r["links"] for r in records),
                proposals=proposals, no_proposal_pages=sum(not page for page in routes["base"]),
                baseline_matches=len(fixed["all"]), baseline_extras=proposals-len(fixed["all"]),
                baseline_linked_matches=len(fixed["linked"]), baseline_linked_misses=linked-len(fixed["linked"]),
                baseline_unlinked_matches=len(fixed["unlinked"]),
                baseline_unlinked_misses=references-linked-len(fixed["unlinked"]),
                primary_folders=len(primary), changed=changes)


def _gates(routes):
    base, learned = routes["base"], routes["learned"]
    checks = {f"matched_iou{t}": learned[f"iou{t}"]["tp"] >= base[f"iou{t}"]["tp"] for t in THRESHOLDS}
    checks["ordered_iou50"] = learned["iou50"]["ordered_pages"] >= base["iou50"]["ordered_pages"]
    return dict(checks, geometry_pass=all(checks.values()))


def _report(records, routes):
    refs = [{key: r[key] for key in FIELDS} for r in records]
    counts = {name: detector.measure(refs, routes[name]) for name in METHODS}
    matches = {t: {name: _matches(records, routes[name], t) for name in METHODS[:-1]} for t in THRESHOLDS}
    base = matches[50]["base"]
    slices = [_strata(r) for r in records]
    rows = _fixed(records, routes, base, slices)
    fixed = {name: {s: _errors(block, name) for s, block in rows.items()} for name in METHODS}
    comparisons = {}
    for after, before in CONTRASTS:
        changes = dict(fixed={s: _crossings(block, after, before) for s, block in rows.items()})
        for t in THRESHOLDS:
            key = f"iou{t}"
            result = _fresh(records, routes, after, before, t, matches[t], slices)
            a, b = counts[before][key], counts[after][key]
            for field, name in (("references", "tp"), ("proposals", "tp"),
                                ("complete_pages", "complete_pages"), ("ordered_pages", "ordered_pages")):
                events = result[field]
                _check((events["before"], events["after"]) == (a[name], b[name]),
                       "Inconsistent fresh assignment")
            changes[key] = result
        comparisons[after+"-"+before] = changes
    return dict(exposure=_exposure(records, routes, base, rows), routes=counts, fixed=fixed,
                comparisons=comparisons, gates=_gates(counts))


def measure(records, routes):
    """Return the full 20-folder report. See the module docstring for denominators."""
    _validate(records, routes, full=True)
    return _report(records, routes)
