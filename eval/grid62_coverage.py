"""Pre-recognition crop geometry for Grid 62, independent of OCR output.

score(records) takes the same complete sources and returns the same groups /
paired / axes organization as grid62_metrics. Only the method keys in lines
are checked. Neither readings nor nonemissions affect any measurement.
coverage(page, route, method) gives one page's counters and local pairing
sets. Never publish the pairing sets. Only score returns a public aggregate.

The caller verifies image, transform, source and crop receipts. Use continuous
pixel-edge coordinates on the original page (y down, clockwise convex quads).
Use the reference words and cells and the actual integer raster slice projected
by freeze_route, including its pixel-center to edge conversion. Detector poly
and rounded coordinates play no role.

* Full inclusion needs all four reference word corners in a crop. Missing,
  unique and multiple partition words by number of full inclusions. Missing
  divides into unreached and partial_only. A crop reaches a word by inclusion
  or by intersection deeper than 0.0001 px on every separating axis. Thus
  boundary contact and rotation roundoff do not manufacture fragments.
  The result measures polygon exposure. A mask can still hide ink.
* Line reach is the union of reaches of its words. A split has two or more
  reaching crops. split_separate has every word fully included somewhere
  but no common intact crop. split_clipped lacks a full inclusion for one
  or more words. split_intact still has a complete crop. A merged crop
  reaches at least two lines. Neither gap whitespace nor text is matched.
* An isolated line has just one reaching crop which contains all its words
  and reaches no other line. Clean geometry additionally requires that crop
  inside the correct physical anchor for a body line, or clear of every
  cell for exterior text. This is tag-independent. A routed line also
  requires a unique correct anchor, span and part or no exterior tags.
  An untagged body line lacks ownership evidence. Only an explicit
  contradictory declaration is a wrong tag.
* Ordered geometry needs every line clean, in order, no extra calls.
  Ordered route adds the routing conditions, correct table declaration
  and no contradictory inventory. Inventory proof is stricter. A blank
  has only absence-of-calls and false-alarm diagnostics. Suffix 16 gates
  page endpoints by logical calls, retaining all crops for every count.
  No geometry endpoint grants recognition credit.
"""
from collections import Counter, defaultdict
from itertools import combinations
import math

import grid62_metrics as study

METHODS, LIMIT = study.METHODS, study.LIMIT
inside, side, require = study.grid.inside, study.grid.spotting.side, study.require
TOLERANCE = 1e-4


def _overlap(first, second):
    """Separating axis test on both convex polygons using distances in pixels."""
    for q, other in ((first, second), (second, first)):
        for k, b in enumerate(q):
            a = q[k-1]
            # q is clockwise in image coordinates, minimum projection zero.
            hi = max(side(a, b, q[k-2]), side(a, b, q[(k+1) % 4]))
            projected = [side(a, b, point) for point in other]
            depth = min(hi, max(projected)) - max(0, min(projected))
            if depth <= TOLERANCE * math.dist(a, b):
                return False
    return True


def _relations(page, route):
    """Index every crop occurrence, including repeated image bytes."""
    crops = route["crops"]
    reach, full = {}, {}
    by_crop = [set() for _ in crops]
    complete = [set() for _ in crops]
    intact, hits = [], []
    for j, line in enumerate(page["lines"]):
        portions = []
        for k, poly in enumerate(line["words"]):
            included, seen = set(), set()
            for i, crop in enumerate(crops):
                q = crop["actual"]
                if inside(q, poly):
                    included.add(i)
                elif not _overlap(q, poly):
                    continue
                seen.add(i)
                by_crop[i].add(j)
            full[j, k], reach[j, k] = included, seen
            portions.append((j, k))
        hits.append(set.union(*(reach[pos] for pos in portions)))
        intact.append(set.intersection(*(full[pos] for pos in portions)))
        for i in intact[-1]:
            complete[i].add(j)
    return reach, full, hits, intact, by_crop, complete


def _claims(page, route, method, by_crop, anchors):
    """Check declared tags before comparing crop ownership to any readings.

    Slots are anchor + part, independent of declared spans. A collision is
    every declaration beyond the first on the same slot. duplicate_tags
    counts surplus identical complete tags, including span. Missing and extra
    use the exact expected multiset including spans. Invalid labels, repeated
    valid tags and partial declarations each consume a crop. wrong counts
    explicit contradictions, so its denominator differs from extra.
    """
    expected = {(tuple(r["cell"]), r["part"]): j for j, r in enumerate(page["lines"])
                if r["role"] == "cell"}
    tagged, wrong = set(), set()
    by_anchor, by_slot = defaultdict(set), defaultdict(set)
    targets, valid, labels = {}, set(), Counter()
    infer = method == "v5" or not route.get("active", False)
    facts = Counter(expected=len(expected), untagged_body=0, incomplete=0, unknown_anchor=0,
                    empty_anchor=0, wrong_anchor=0, wrong_part=0, wrong_span=0, outside_cell=0,
                    outside_tagged=0, no_reach=0, wrong_destination=0, off_target=0)
    for i, crop in enumerate(route["crops"]):
        body = {j for j in by_crop[i] if page["lines"][j]["role"] == "cell"}
        if not any(key in crop for key in ("cell", "span", "part")):
            facts["untagged_body"] += bool(body)
            continue
        tagged.add(i)
        key = tuple(crop["cell"]) if "cell" in crop else None
        part = crop.get("part", 0 if infer else None)
        span = crop.get("span", [1, 1] if infer else None)
        slot = (key, part)
        if key is not None:
            by_anchor[key].add(i)
            if part is not None:
                by_slot[slot].add(i)
        anchor = anchors.get(key)
        # Incomplete active tags earn no credit. Do not fill their gaps
        # using the older v5 defaults, even on a first part or unit span.
        incomplete = key is None or part is None or span is None
        if not incomplete:
            labels[key, part, tuple(span)] += 1
        bad = dict(
            unknown_anchor=key is not None and anchor is None,
            empty_anchor=anchor is not None and not anchor["count"],
            wrong_anchor=key is not None and any(tuple(page["lines"][j]["cell"]) != key for j in body),
            wrong_part=anchor is not None and part is not None and
            (part >= anchor["count"] or any(tuple(page["lines"][j]["cell"]) == key
                                            and page["lines"][j]["part"] != part for j in body)),
            wrong_span=anchor is not None and span is not None and span != anchor["span"],
            outside_cell=anchor is not None and not inside(anchor["quad"], crop["actual"]),
            outside_tagged=not page["table"] or bool(by_crop[i]-body),
            wrong_destination=any((key is not None and tuple(page["lines"][j]["cell"]) != key)
                                  or (part is not None and page["lines"][j]["part"] != part)
                                  for j in body),
            off_target=slot in expected and expected[slot] not in by_crop[i])
        facts.update(incomplete=int(incomplete), no_reach=int(not by_crop[i]), **bad)
        if any(bad.values()):
            wrong.add(i)
        if slot in expected and span == anchor["span"]:
            valid.add(slot)
            targets[i] = expected[slot]
    facts.update(tagged=len(tagged), wrong=len(wrong), present=len(valid),
                 missing=len(expected)-len(valid), extra=len(tagged)-len(valid),
                 repeated_tags=sum(v > 1 for v in labels.values()),
                 duplicate_tags=sum(v-1 for v in labels.values()),
                 repeated_slots=sum(len(v) > 1 for v in by_slot.values()),
                 collisions=sum(len(v)-1 for v in by_slot.values()))
    one = {i: j for i, j in targets.items()
           if len(by_slot[tuple(page["lines"][j]["cell"]), page["lines"][j]["part"]]) == 1}
    return facts, tagged, wrong, one, by_anchor


def _occupancy(crops, anchors):
    """Count physical intersections independently from declarations, including empty cells."""
    touched = defaultdict(set)
    contained = defaultdict(set)
    crossing = [set() for _ in crops]
    for key, c in anchors.items():
        for i, crop in enumerate(crops):
            q = crop["actual"]
            if inside(c["quad"], q):
                contained[key].add(i)
            elif not _overlap(q, c["quad"]):
                continue
            crossing[i].add(key)
            touched[key].add(i)
    return touched, contained, crossing


def _word_events(reach, full):
    """Per-word event sets in local line/word index space."""
    return dict(included={k for k, v in full.items() if v},
                missing={k for k, v in full.items() if not v},
                unique={k for k, v in full.items() if len(v) == 1},
                multiple={k for k, v in full.items() if len(v) > 1},
                unreached={k for k, v in reach.items() if not v},
                partial_only={k for k, v in reach.items() if v and not full[k]},
                shared_reach={k for k, v in reach.items() if len(v) > 1},
                one_clean={k for k, v in reach.items() if len(v) == 1 and full[k]})


def _line_events(page, hits, intact, by_crop, words, contained, crossing, tagged, wrong, one):
    events = {name: set() for name in (
        "unreached", "partial_only", "intact", "multiple_intact", "split", "split_intact",
        "split_separate", "split_clipped", "merged", "isolated", "escaped", "outside_intrusion",
        "untagged_body", "wrong_tag", "clean_geometry", "routed")}
    order = {}
    for j, r in enumerate(page["lines"]):
        reach = hits[j]
        parts = {(j, k) for k in range(len(r["words"]))}
        if not reach:
            events["unreached"].add(j)
        elif not parts & words["included"]:
            events["partial_only"].add(j)
        if intact[j]:
            events["intact"].add(j)
            if len(intact[j]) > 1:
                events["multiple_intact"].add(j)
        if len(reach) > 1:
            events["split"].add(j)
            if intact[j]:
                events["split_intact"].add(j)
            elif parts <= words["included"]:
                events["split_separate"].add(j)
            else:
                events["split_clipped"].add(j)
        if any(len(by_crop[i]) > 1 for i in reach):
            events["merged"].add(j)
        if reach & wrong:
            events["wrong_tag"].add(j)
        if r["cell"] is not None and reach and not reach & tagged:
            events["untagged_body"].add(j)
        if len(reach) != 1 or not intact[j] or j in events["merged"]:
            continue
        i, = reach
        events["isolated"].add(j)
        order[j] = i
        if r["cell"] is not None:
            if i not in contained[tuple(r["cell"])]:
                events["escaped"].add(j)
                continue
            correct = one.get(i) == j
        else:
            if crossing[i]:
                events["outside_intrusion"].add(j)
                continue
            correct = i not in tagged
        events["clean_geometry"].add(j)
        if correct:
            events["routed"].add(j)
    return events, order


def _cell_events(page, anchors, touched, contained, claimed, lines, order):
    """Count crop occurrences touching a cell, independent of pixel content.

    empty_clear means no overlapping crop or tag. Report any contradictory
    count in an explicit cell inventory separately, even without a crop.
    """
    empty = {key for key, c in anchors.items() if not c["count"]}
    occupied = set(anchors)-empty
    wanted = defaultdict(list)
    for j, r in enumerate(page["lines"]):
        if r["cell"] is not None:
            wanted[tuple(r["cell"])].append(j)
    clean, routed = set(), set()
    for key, js in wanted.items():
        if not lines["clean_geometry"].issuperset(js):
            continue
        actual = [order[j] for j in js]
        if actual != sorted(touched[key]):
            continue
        clean.add(key)
        if lines["routed"].issuperset(js) and actual == sorted(claimed[key]):
            routed.add(key)
    tagged = {k for k in empty if claimed[k]}
    intruded = {k for k in empty if touched[k]}
    counts = Counter(
        ref=len(anchors), occupied=len(occupied), empty=len(empty),
        occupied_unreached=sum(not touched[k] for k in occupied),
        occupied_untagged=sum(not claimed[k] for k in occupied),
        under_count=sum(len(touched[k]) < anchors[k]["count"] for k in occupied),
        over_count=sum(len(touched[k]) > anchors[k]["count"] for k in occupied),
        equal_count=sum(len(touched[k]) == anchors[k]["count"] for k in occupied),
        clean_geometry=len(clean), routed=len(routed), empty_tagged=len(tagged),
        empty_intruded=len(intruded), empty_containing_crop=sum(bool(contained[k]) for k in empty),
        empty_untagged_intrusion=len(intruded-tagged), empty_tag_without_intrusion=len(tagged-intruded))
    return counts, dict(clean_cells=(occupied, clean), routed_cells=(occupied, routed),
                        empty_clear=(empty, empty-intruded-tagged))


def _crop_events(page, by_crop, complete, full, crossing, anchors):
    n = len(by_crop)
    included = [set() for _ in range(n)]
    for (j, _), indices in full.items():
        for i in indices:
            included[i].add(j)
    roles = [{page["lines"][j]["role"] for j in js} for js in by_crop]
    keys = [{tuple(page["lines"][j]["cell"]) for j in js if page["lines"][j]["cell"] is not None}
            for js in by_crop]
    return Counter(
        calls=n, no_word=sum(not js for js in by_crop),
        partial_only=sum(bool(js) and not included[i] for i, js in enumerate(by_crop)),
        with_full_word=sum(bool(js) for js in included), with_intact_line=sum(bool(js) for js in complete),
        merged=sum(len(js) > 1 for js in by_crop),
        merged_full_words=sum(len(js) > 1 for js in included),
        merged_intact_lines=sum(len(js) > 1 for js in complete),
        crossed_roles=sum(len(v) > 1 for v in roles),
        crossed_anchors=sum(len(v) > 1 for v in keys),
        crossed_cells=sum(len(v) > 1 for v in crossing),
        empty_intrusion=sum(any(not anchors[k]["count"] for k in v) for v in crossing))


def _counts(domain, events):
    return Counter(ref=len(domain), **{k: len(domain & v) for k, v in events.items()})


def _subsets(page, anchors):
    seen = Counter(r["ref"] for r in page["lines"])
    roles, digits = defaultdict(set), set()
    for j, r in enumerate(page["lines"]):
        role = r["role"]
        roles[role].add(j)
        if role in ("title", "footer"):
            roles["surroundings"].add(j)
        if seen[r["ref"]] > 1:
            roles["repeated"].add(j)
        if role == "cell":
            c = anchors[tuple(r["cell"])]
            if c["count"] > 1:
                roles["wrapped"].add(j)
            if c["span"] != [1, 1]:
                roles["spanning"].add(j)
        digits.update((j, k) for k, token in enumerate(r["ref"].split()) if study.ink.digits(token))
    return roles, digits


def coverage(page, route, method):
    """Return page totals and private (eligible, hit) sets for paired comparisons."""
    require(method in METHODS, "Unknown method")
    study._validate(page, route, [])
    crops, refs = route["crops"], page["lines"]
    require(all(type(c.get("id")) is str and c["id"] for c in crops), "Absent crop identity")
    anchors = {tuple(c["cell"]): c for c in page["cells"]}
    n = len(crops)
    inventory = study._inventory(page, route, method)
    reach, full, hits, intact, by_crop, complete = _relations(page, route)
    tags, tagged, wrong, one, claimed = _claims(page, route, method, by_crop, anchors)
    touched, contained, crossing = _occupancy(crops, anchors)
    words = _word_events(reach, full)
    lines, order = _line_events(page, hits, intact, by_crop, words, contained, crossing, tagged, wrong, one)
    cells, points = _cell_events(page, anchors, touched, contained, claimed, lines, order)
    crop_counts = _crop_events(page, by_crop, complete, full, crossing, anchors)
    all_lines, all_words = set(range(len(refs))), set(full)
    wc, lc = _counts(all_words, words), _counts(all_lines, lines)
    wc.update(full_inclusions=sum(map(len, full.values())), partial_links=sum(
        len(seen)-len(full[k]) for k, seen in reach.items()))
    roles, digits = _subsets(page, anchors)
    lk = study._keys(page)
    wk = {(j, k): (*lk[j], k) for j, k in all_words}

    def paired(name, domain, hit, keys):
        points[name] = {keys[k] for k in domain}, {keys[k] for k in domain & hit}

    for name in ("included", "unique", "multiple", "partial_only", "one_clean"):
        paired(name+"_words", all_words, words[name], wk)
    paired("included_digits", digits, words["included"], wk)
    for name in ("intact", "split", "split_separate", "split_clipped", "merged", "clean_geometry", "routed"):
        paired(name+"_lines", all_lines, lines[name], lk)
    breakdown = {}
    for role, js in roles.items():
        ids = {key for key in all_words if key[0] in js}
        breakdown[role] = dict(words=_counts(ids, words), lines=_counts(js, lines),
                               digits=_counts(ids & digits, words))
        paired(role+"_included_words", ids, words["included"], wk)
        for name in ("intact", "clean_geometry", "routed"):
            paired(role+"_"+name+"_lines", js, lines[name], lk)

    table, blank = page["table"], page["blank"]
    declared = route["structural"]
    false = not table and bool(declared or tagged or inventory["supplied"])
    activity = Counter(
        pages=1, positive=int(not blank), tables=int(table), blank=int(blank),
        active=int(route.get("active", False)), declared=int(declared),
        false_declaration=int(not table and declared), false_tag_pages=int(not table and bool(tagged)),
        false_label_pages=int(false), calls=n, zero_calls=int(not n), blank_zero_calls=int(blank and not n),
        over_limit=int(n > LIMIT), excess_calls=max(n-LIMIT, 0),
        page_distinct_images=len({c["id"] for c in crops}))
    ordered = (not blank and n == len(refs) and lines["clean_geometry"] == all_lines
               and all(order[j] == j for j in all_lines))
    routed = (ordered and lines["routed"] == all_lines and declared == table
              and not inventory["contradiction"] and not false)
    pages = Counter()
    for key, eligible, success in (
            ("all_included", not blank, words["included"] == all_words),
            ("all_unique", not blank, words["unique"] == all_words),
            ("all_intact", not blank, lines["intact"] == all_lines),
            ("ordered_geometry", not blank, ordered),
            ("ordered_route", not blank, routed),
            ("inventory_proved", table, routed and inventory["geometry_complete"])):
        for suffix, ok in (("", success), ("16", success and n <= LIMIT)):
            pages[key+suffix] = int(bool(eligible and ok))
            points[key+suffix] = ({0} if eligible else set(), {0} if eligible and ok else set())
    points["blank_zero_calls"] = ({0} if blank else set(), {0} if blank and not n else set())
    points["control_clear"] = ({0} if not table else set(), {0} if not table and not false else set())
    counters = dict(activity=activity, calls_per_page=Counter({str(n): 1}), words=wc,
                    digits=_counts(digits, words), lines=lc, crops=crop_counts, tags=tags,
                    cells=cells, inventory=inventory, pages=pages, roles=breakdown)
    return counters, points


def score(records):
    """Preserve source pairing, all logical calls and the same frozen study scopes.

    Comparison directions and interaction follow grid62_metrics. A gained
    multiple, partial_only, split or merged event represents more exposure
    to that condition. Cost counts logical additions and savings per page.
    Distinct crop identities are counted across the entire method/scope,
    separate from the sum of per-page distinct identities.
    """
    sources = study._sources(records)
    groups = defaultdict(dict)
    ids = defaultdict(set)
    axes = {m: {} for m in METHODS}
    for source in sources.values():
        events = {m: {} for m in METHODS}
        for view, row in source.items():
            page, routes = row["page"], row["routes"]
            data, contrasts = {}, {}
            for m in METHODS:
                data[m], events[m][view] = coverage(page, routes[m], m)
            for a, b in combinations(METHODS, 2):
                pair = study._paired(events[a][view], events[b][view])
                delta = len(routes[b]["crops"])-len(routes[a]["crops"])
                pair["cost"] = Counter(added=max(delta, 0), saved=max(-delta, 0))
                contrasts[b+"-"+a] = pair
            for scope in study._slices(page):
                study._accumulate(groups[scope], dict(data, paired=contrasts))
                for method in METHODS:
                    ids[scope, method].update(crop["id"] for crop in routes[method]["crops"])
        for m, views in events.items():
            effects = {name: study._paired(views[a], views[b]) for name, (a, b) in study.AXES.items()}
            study._accumulate(axes[m], dict(effects, interaction=study._interaction(views)))
    for scope, totals in groups.items():
        for method in METHODS:
            totals[method]["activity"]["distinct_images"] = len(ids[scope, method])
    for effects in axes.values():
        for effect in effects["interaction"].values():
            effect["delta_pp"] = 100*effect["delta"]/effect["n"]
    return dict(sources=len(sources), limit=LIMIT, tolerance_px=TOLERANCE,
                views={k: list(v) for k, v in study.AXES.items()}, groups=dict(groups), axes=axes)
