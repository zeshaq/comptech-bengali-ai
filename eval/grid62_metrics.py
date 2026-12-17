"""Projected recognition on the six paired Grid 62 views. CPU aggregates only.

score(records) expects the caller to verify images, routes, occurrence IDs,
affines and the observer before scoring. Provide page, routes and lines as in
grid_recognition, with independent v5, small and closed keys. Call separately
for any all-or-nothing content view. An empty readings list still retains every
crop and reference. Blank safety is independent of false table declarations.

groups[scope][method] holds occurrence totals at full cost. The 16-crop limit
only gates page endpoints. groups[scope]["paired"][treatment-baseline] compares
hits on the same reference occurrence. axes[method] compares the second view
minus the first on shared occurrences within each source, including a factorial
interaction over the four table views. An extra surrounding line cannot shift
the identity of a body line. Complete-page endpoints always use the whole page.
The line_order and word_order pairs require both members located on both
sides. Interaction is both - surround - tilt + grid on common occurrences.
An increase in dropped_zero or unexpected_digit_words is adverse.

Structural completion requires every occupied anchor and row plus consistent
labels whenever an explicit cell inventory exists. inventory_proved also
requires a same-anchor polygon at IoU >= .5 for every cell, including empties.
body_ordered is joint recovery of all body lines in relative order independent
of other output. The whole-page endpoints additionally disallow extras and
require one emitted region per logical crop.
No reading, label, image ID, source key or per-page output is returned.
"""
from collections import Counter, defaultdict
from itertools import combinations
import math

import grid_recognition as grid

require, iou, ink = grid.require, grid.spotting.iou, grid.printed_evidence
METHODS = ("v5", "small", "closed")
VIEWS = ("grid", "tilt", "surround", "both", "control", "control_tilt")
AXES = dict(tilt=("grid", "tilt"), tilt_surrounded=("surround", "both"),
            surround=("grid", "surround"), surround_tilted=("tilt", "both"),
            control_tilt=("control", "control_tilt"))
LIMIT = 16


def _quad(q):
    require(isinstance(q, (list, tuple)) and len(q) == 4
            and all(isinstance(p, (list, tuple)) and len(p) == 2 and
                    all(type(v) in (int, float) and math.isfinite(v) for v in p) for p in q)
            and all(grid.spotting.side(q[i-2], q[i-1], q[i]) > 0 for i in range(4)),
            "Invalid clockwise quadrilateral")


def _pair(v, minimum=0):
    return isinstance(v, list) and len(v) == 2 and all(type(x) is int and x >= minimum for x in v)


def _validate(page, route, lines):
    """Reject lost occurrence identities. Wrong readings and wrong labels stay visible."""
    require(type(route["structural"]) is bool and type(route.get("active", False)) is bool
            and isinstance(route["crops"], list) and isinstance(lines, list), "Invalid route")
    for crop in route["crops"]:
        _quad(crop["actual"])
        require(("cell" not in crop or _pair(crop["cell"])) and _pair(crop.get("span", [1,1]), 1)
                and type(crop.get("part", 0)) is int and crop.get("part", 0) >= 0, "Malformed crop tag")
    previous = -1
    for line in lines:
        i = line["crop"]
        require(type(i) is int and previous < i < len(route["crops"]), "Invalid or repeated crop index")
        previous = i
        _quad(line["quad"])
        require(line["words"] and all(type(w["text"]) is str for w in line["words"])
                and line["text"] == " ".join(w["text"] for w in line["words"]), "Changed raw transcription")
        for word in line["words"]:
            _quad(word["quad"])
    require(page["blank"] == (not page["lines"]) and page["table"] == bool(page["cells"]), "Wrong page type")
    order = []
    anchors = set()
    for c in page["cells"]:
        _quad(c["quad"])
        require(_pair(c["cell"]) and _pair(c["span"], 1) and type(c["count"]) is int and c["count"] >= 0
                and tuple(c["cell"]) not in anchors, "Invalid physical cell")
        anchors.add(tuple(c["cell"]))
        order.extend((c["cell"], k) for k in range(c["count"]))
    require(order == [(r["cell"], r["part"]) for r in page["lines"] if r["role"] == "cell"],
            "Mismatched reference parts")
    for ref in page["lines"]:
        _quad(ref["quad"])
        require((ref["role"] == "cell") == (ref["cell"] is not None)
                and ref["role"] in (("cell","title","footer") if page["table"] else ("item",))
                and len(ref["ref"].split()) == len(ref["words"]) == 2, "Wrong reference line")
        for q in ref["words"]:
            _quad(q)


def _regions(refs, preds):
    """Use the frozen connected-component matcher. No string enters assignment."""
    overlaps = [[iou(p["quad"], r["quad"]) for r in refs] for p in preds]
    matches = dict(grid.match(overlaps))
    exact = {j for i,j in matches.items() if preds[i]["text"] == refs[j]["text"]}
    order = list(matches.values())
    flipped = [(a,b) for a,b in combinations(order, 2) if a > b]
    extras = [i for i in range(len(preds)) if i not in matches]
    placed = bool(refs) and len(refs) == len(preds) and order == list(range(len(refs)))
    counts = Counter(
        ref=len(refs), emitted=len(preds), located=len(matches), exact=len(exact),
        wrong=len(matches)-len(exact), missed=len(refs)-len(matches), extra=len(extras),
        duplicate=sum(max(overlaps[i], default=0) >= .5 for i in extras),
        split=sum(sum(row[j] > 0 for row in overlaps) > 1 for j in range(len(refs))),
        merged=sum(sum(v > 0 for v in row) > 1 for row in overlaps),
        empty_text=sum(not p["text"] for p in preds),
        order_pairs=len(order)*(len(order)-1)//2, inversions=len(flipped),
        inverted_items=len({j for pair in flipped for j in pair}),
        ordered_placed_pages=int(placed), ordered_exact_pages=int(placed and len(exact) == len(refs)))
    return counts, matches, exact


def _inventory(page, route, method):
    """A supplied inventory must agree even on empty anchors. Proving geometry is stricter."""
    cells = route.get("cells") or []
    supplied = bool(cells)
    required = method == "closed" and route.get("active", False)
    truth = {tuple(c["cell"]):c for c in page["cells"]}
    empty = {key for key,c in truth.items() if not c["count"]}
    found = defaultdict(list)
    for cell in cells:
        require(_pair(cell["cell"]) and _pair(cell["span"], 1) and type(cell["count"]) is int
                and cell["count"] >= 0, "Malformed inventory")
        _quad(cell["quad"])
        found[tuple(cell["cell"])].append(cell)
    same = {key for key,c in truth.items() if len(found.get(key, [])) == 1
            and all(found[key][0][k] == c[k] for k in ("span", "count"))}
    placed = {key for key in same if iou(found[key][0]["quad"], truth[key]["quad"]) >= .5}
    exact = bool(truth) and same == truth.keys() and len(cells) == len(truth)
    complete = exact and placed == truth.keys()
    counts = Counter(
        supplied=int(supplied), entries=len(cells), entries_exact=len(same), entries_positioned=len(placed),
        extra_anchors=len(found.keys()-truth.keys()), repeated_anchors=len(cells)-len(found),
        missing_on_table=int(page["table"] and not supplied),
        missing_required=int(required and not supplied), contradiction=int((supplied or required) and not exact),
        labels_complete=int(exact), geometry_complete=int(complete),
        empty_proved=len(placed & empty), empty_without_inventory=len(empty) if not supplied else 0,
        empty_declared_fills=sum(any(c["count"] for c in found.get(k, [])) for k in empty))
    return counts


def _ownership(page, route, method, located, joint, positioned):
    """Keep partial cell credits independent from success on surrounding text."""
    anchors = {tuple(c["cell"]):c for c in page["cells"]}
    tags = Counter(tagged=0, outside_tagged=0, unmatched_tagged=0, unknown_anchor=0, localized_cell_lines=0,
                   missing_tag=0, wrong_anchor=0, wrong_span=0, wrong_part=0, exact=0, escaped=0, clipped=0)
    allowed = set()
    seen = []
    for i,crop in enumerate(route["crops"]):
        tagged = any(k in crop for k in ("cell","span","part"))
        j = located.get(i)
        ref = page["lines"][j] if j is not None else None
        if tagged:
            tags["tagged"] += 1
            if not page["table"] or (ref and ref["cell"] is None):
                tags["outside_tagged"] += 1
            if not ref:
                tags["unmatched_tagged"] += 1
        if "cell" in crop:
            key = tuple(crop["cell"])
            seen.append((*key, crop.get("part", 0)))
            tags["unknown_anchor"] += int(key not in anchors)
        if not ref or ref["cell"] is None:
            continue
        anchor = anchors[tuple(ref["cell"])]
        # The unmodified v5 and its deferrals only encode single-slot first parts.
        infer_defaults = method == "v5" or not route.get("active", False)
        correct = (crop.get("cell") == ref["cell"],
                   crop.get("span", [1,1] if infer_defaults else None) == anchor["span"],
                   crop.get("part", 0 if infer_defaults else None) == ref["part"])
        tags.update(localized_cell_lines=1, missing_tag=int("cell" not in crop),
                    wrong_anchor=int(not correct[0]), wrong_span=int(not correct[1]), wrong_part=int(not correct[2]),
                    exact=int(all(correct)), escaped=int(not grid.inside(anchor["quad"],crop["actual"])),
                    clipped=int(not all(grid.inside(crop["actual"],q) for q in ref["words"])))
        if all(correct):
            allowed.add(j)
    tags["collisions"] = len(seen)-len(set(seen))
    counts, owned = grid.cells(page,route,located,joint & allowed)
    _, geo = grid.cells(page,route,located,positioned & allowed)
    inventory = _inventory(page,route,method)

    def valid(hits):
        return (page["table"] and route["structural"] and len(hits["owned"]) == counts["owner_lines"]
                and len(hits["cells"]) == counts["filled_cells"] and len(hits["rows"]) == counts["rows"]
                and not counts["empty_tagged"] and not tags["outside_tagged"] and not inventory["contradiction"])

    return counts, owned, tags, inventory, valid(geo), valid(owned), allowed


def _words(refs, words, matched, exact, positions, points):
    """Report digit sequences separately from literal correctness of the entire word."""
    located = {j:words[i]["text"] for i,j in matched.items()}
    totals = Counter(extra_digit_words=sum(bool(ink.digits(w["text"])) for i,w in enumerate(words)
                                           if i not in matched))
    scripts, targets, by_script = defaultdict(Counter), defaultdict(set), defaultdict(set)
    for j,ref in enumerate(refs):
        text, answer = ref["text"], located.get(j,"")
        numbers = ink.digits(text)
        counts = ink.digit_counts(text,answer)
        if numbers:
            require(text == numbers, "Expected a standalone numeric reference")
            script = "ascii" if numbers.isascii() else "mixed" if any(c.isascii() for c in numbers) else "bengali"
            counts.update(numeric_exact=int(j in exact), numeric_missed=int(j not in located),
                          numeric_clean_value=int(answer.isdecimal() and counts["digit_value"]),
                          digit_exact_with_other_text=int(counts["digit_exact"] and j not in exact))
            for metric in ("digit_words","digit_exact","digit_value","leading_words","leading_exact",
                           "leading_value","numeric_exact","numeric_clean_value","dropped_zero"):
                if counts[metric]:
                    targets[metric].add(positions[j])
            by_script[script].add(positions[j])
        else:
            script = ink.script(text)+"_label"
            targets["labels"].add(positions[j])
            if counts["unexpected_digit_words"]:
                targets["unexpected_digit_words"].add(positions[j])
        scripts[script].update(ref=1,located=int(j in located),exact=int(j in exact))
        scripts[script].update(counts)
        totals.update(counts)
    for metric in ("digit_exact","digit_value","leading_exact","leading_value","numeric_exact",
                   "numeric_clean_value","dropped_zero"):
        domain = "leading_words" if metric.startswith("leading") or metric == "dropped_zero" else "digit_words"
        points[metric] = targets[domain], targets[metric]
    points["unexpected_digit_words"] = targets["labels"],targets["unexpected_digit_words"]
    for script, ids in by_script.items():
        for metric in ("digit_exact","digit_value"):
            points[script+"_"+metric] = ids,ids & targets[metric]
    return totals, scripts


def _keys(page):
    """Private occurrence keys survive reversal of tilt and addition of a title."""
    keys = []
    for i,line in enumerate(page["lines"]):
        role = line["role"]
        if role == "cell":
            keys.append((role,*line["cell"],line["part"]))
        elif role == "item":
            keys.append((role,i))
        else:
            keys.append((role,))
    require(len(keys) == len(set(keys)), "Repeated reference slot")
    return keys


def _ordered_pairs(matches, keys):
    """Compare relative order only if both references were located."""
    eligible, correct = set(), set()
    for i,j in combinations(matches.values(),2):
        pair = keys[min(i,j)], keys[max(i,j)]
        eligible.add(pair)
        if i < j:
            correct.add(pair)
    return eligible, correct


def _roles(page, line_keys, word_keys, ranges, points):
    # Repeated text is a reference subgroup, never an assignment criterion.
    repeated = Counter(line["ref"] for line in page["lines"])
    cells = {tuple(c["cell"]):c for c in page["cells"]}
    sets = defaultdict(set)
    for i,line in enumerate(page["lines"]):
        role = line["role"]
        sets[role].add(i)
        if role in ("title","footer"):
            sets["surroundings"].add(i)
        if repeated[line["ref"]] > 1:
            sets["repeated"].add(i)
        if role == "cell":
            cell = cells[tuple(line["cell"])]
            if cell["count"] > 1:
                sets["wrapped"].add(i)
            if cell["span"] != [1,1]:
                sets["spanning"].add(i)
    totals = {}
    for role,indices in sets.items():
        line_ids = {line_keys[i] for i in indices}
        word_ids = {word_keys[j] for i in indices for j in ranges[i]}
        digits = word_ids & points["digit_exact"][0]
        counts = Counter(lines=len(line_ids), words=len(word_ids), digit_words=len(digits))
        for name, ids in (("located_lines",line_ids),("lines",line_ids),("joint",line_ids),
                          ("located_words",word_ids),("words",word_ids),("digit_exact",digits),
                          ("digit_value",digits)):
            hits = ids & points[name][1]
            counts[{"lines":"exact_lines","words":"exact_words"}.get(name,name)] = len(hits)
            if name in ("lines","words","joint"):
                points[role+"_"+name] = ids,hits
        totals[role] = counts
    return totals


def quality(page, route, lines, method=None):
    """Return occurrence counts and private (eligible, hit) pairs for within-source contrasts."""
    _validate(page,route,lines)
    refs = [dict(text=r["ref"],quad=r["quad"],
                 words=[dict(text=t,quad=q) for t,q in zip(r["ref"].split(),r["words"],strict=True)])
            for r in page["lines"]]
    gold, ref_groups = grid.flatten(refs)
    words, groups = grid.flatten(lines)
    lc, lp, le = _regions(refs,lines)
    wc, wp, we = _regions(gold,words)
    placed = {j for i,j in lp.items() if [wp.get(k) for k in groups[i]] == ref_groups[j]}
    joint = {j for j in placed & le if we.issuperset(ref_groups[j])}
    located = {lines[i]["crop"]:j for i,j in lp.items()}
    counts, owned, tags, inv, geo, structure, labeled = _ownership(page,route,method,located,joint,placed)
    lk = _keys(page)
    wk = [(key,j) for key,line in zip(lk,refs,strict=True) for j in range(len(line["words"]))]
    body = {j for j,key in enumerate(lk) if key[0] == "cell"}
    occupied = {tuple(c["cell"]) for c in page["cells"] if c["count"]}
    points = {k:(set(lk),{lk[j] for j in hits}) for k,hits in
              (("lines",le),("located_lines",lp.values()),("joint",joint),("placed",placed))}
    points.update({k:(set(wk),{wk[j] for j in hits}) for k,hits in
                   (("words",we),("located_words",wp.values()))})
    points.update(line_order=_ordered_pairs(lp,lk), word_order=_ordered_pairs(wp,wk),
                  exact_tag=({lk[j] for j in body},{lk[j] for j in labeled}),
                  owned=({lk[j] for j in body},{lk[j] for j in owned["owned"]}),
                  cells=(occupied,owned["cells"]),rows=({r for r,c in occupied},owned["rows"]))
    digits, scripts = _words(gold,words,wp,we,wk,points)
    roles = _roles(page,lk,wk,ref_groups,points)

    crops = route["crops"]
    full = bool(lc["ordered_placed_pages"] and wc["ordered_placed_pages"] and
                len(placed) == len(refs) and len(lines) == len(crops))
    complete = full and len(joint) == len(refs)
    structural = complete and structure
    proved = structural and bool(inv["geometry_complete"])
    blank = page["blank"]
    false_label = not page["table"] and bool(route["structural"] or tags["tagged"] or inv["supplied"])
    has_text = any(w["text"] for w in words)
    activity = Counter(
        pages=1, tables=int(page["table"]), positive=int(not blank), blank=int(blank), calls=len(crops),
        over_limit=int(len(crops) > LIMIT), excess_calls=max(0,len(crops)-LIMIT), zero_calls=int(not crops),
        no_regions=len(crops)-len(lines), blank_zero_calls=int(blank and not crops),
        blank_regions=int(blank and bool(lines)), blank_text=int(blank and has_text),
        blank_clean=int(blank and not lines), declared=int(route["structural"]),
        false_declaration=int(not page["table"] and route["structural"]),
        false_tag_pages=int(not page["table"] and tags["tagged"] > 0),
        false_label_pages=int(false_label))
    body_order = [j for j in lp.values() if j in body]
    counts.update(lines_exact_with_words=len(joint), lines_with_own_positions=len(placed),
                  body_joint=len(joint & body), body_ordered=int(bool(body) and joint >= body
                  and body_order == sorted(body)), structural_missing_inventory=int(structural and not inv["supplied"]),
                  structural_missing_empty_proof=int(structural and inv["empty_proved"] < counts["empty_cells"]))
    for metric, eligible, success in (
            ("positioned_complete",not blank,full), ("ordered_complete",not blank,complete),
            ("structural_positioned",page["table"],full and geo),
            ("structural_complete",page["table"],structural), ("inventory_proved",page["table"],proved)):
        for suffix, passed in (("",success), ("16",success and len(crops) <= LIMIT)):
            counts[metric+suffix] = int(passed)
            points[metric+suffix] = ({0} if eligible else set(), {0} if passed else set())
    for event, eligible, passed in (
            ("body_ordered",bool(body),counts["body_ordered"]),
            ("blank_clean",blank,blank and not lines),
            ("control_clear",not page["table"],not page["table"] and not false_label)):
        points[event] = ({0} if eligible else set(), {0} if passed else set())
    totals = dict(activity=activity,lines=lc,words=wc,digits=digits,joint=counts,labels=tags,inventory=inv,
                  roles=roles,scripts=scripts)
    return totals, points


def _paired(before, after):
    """Take each event on the common domain, never compare independent total counts."""
    result = {}
    for metric in sorted(before.keys() & after.keys()):
        left, a = before[metric]
        right, b = after[metric]
        common = left & right
        if not common:
            continue
        require(a <= left and b <= right, "Unbound hit")
        gained, lost = (b-a) & common, (a-b) & common
        pair = Counter(n=len(common),both=len(a & b),gained=len(gained),lost=len(lost),
                       neither=len(common-a-b))
        if metric in ("lines","words"):
            previously = before["located_"+metric][1]
            later = after["located_"+metric][1]
            pair.update(gained_from_miss=len(gained-previously), gained_from_wrong=len(gained & previously),
                        lost_to_miss=len(lost-later), lost_to_wrong=len(lost & later))
        result[metric] = pair
    return result


def _interaction(views):
    """Within-source differences of differences on unchanged targets only."""
    four = [views[k] for k in VIEWS[:4]]
    out = {}
    for metric in sorted(set.intersection(*(set(p) for p in four))):
        common = set.intersection(*(p[metric][0] for p in four))
        if common:
            flat, tilted, framed, both = [len(common & p[metric][1]) for p in four]
            diff = both-framed-tilted+flat
            out[metric] = Counter(n=len(common),groups=1,delta=diff,positive=int(diff > 0),
                                  negative=int(diff < 0),tied=int(not diff))
    return out


def _accumulate(total, incoming):
    for key, data in incoming.items():
        if isinstance(data, Counter):
            total.setdefault(key,Counter()).update(data)
        else:
            _accumulate(total.setdefault(key,{}),data)


def _slices(page):
    yield "all"
    yield page["view"]
    if page["table"]:
        yield "tables"
        for k in ("face", "size", "shade", "rule_width", "angle"):
            yield f"{k}/{page[k]}"
        yield "shape/%dx%d" % tuple(page["shape"])
        spans = [tuple(c["span"]) for c in page["cells"] if c["span"] != [1,1]]
        yield "span/"+("none" if not spans else "horizontal" if spans[0][0] == 1 else "vertical")
        yield "empty/"+str(int(any(not c["count"] for c in page["cells"])))
        yield "wrap/"+str(int(any(c["count"] > 1 for c in page["cells"])))
        yield "leading/"+str(int(any(ink.digits(r["ref"]).startswith(("0","০")) for r in page["lines"])))
    else:
        yield "controls"
        yield page["kind"]
        if page["blank"]:
            yield "blank/"+page["surface"]
        else:
            yield "ink_controls"


def _sources(records):
    """Require intact paired sources even when a method has zero returned regions."""
    groups, ids = defaultdict(dict), set()
    for record in records:
        p = record["page"]
        group, view = p["group"], p["view"]
        require(view in VIEWS and view not in groups[group] and p["id"] not in ids,
                "Missing or repeated source condition")
        ids.add(p["id"])
        require(record["routes"].keys() == record["lines"].keys() == set(METHODS), "Incomplete method panel")
        require(p["table"] == (view in VIEWS[:4]) and p["surrounded"] == (view in ("surround","both"))
                and p["kind"] in (("table",) if p["table"] else ("blank","columns","detached","ruled"))
                and p["blank"] == (p["kind"] == "blank"), "Changed source labels")
        groups[group][view] = record
    require(len(groups) == 32 and len(ids) == 192, "Expected 32 complete six-view sources")

    def labels(p):
        return [(r["ref"],r["role"],r["cell"],r["part"],r["box"],r["word_boxes"]) for r in p["lines"]]

    for source in groups.values():
        pages = {k:v["page"] for k,v in source.items()}
        require(all(len({page[k] for page in pages.values()}) == 1
                    for k in ("width","height","face","size","shade","rule_width")), "Changed source metadata")
        for a,b in zip(VIEWS[::2],VIEWS[1::2],strict=True):
            left, right = pages[a], pages[b]
            require(left["angle"] == 0 and right["angle"] == pages["tilt"]["angle"] != 0
                    and all(left[k] == right[k] for k in ("kind","surface","shape"))
                    and labels(left) == labels(right)
                    and [{k:v for k,v in c.items() if k != "quad"} for c in left["cells"]] ==
                        [{k:v for k,v in c.items() if k != "quad"} for c in right["cells"]], "Unpaired tilt")
        for a,b in (("grid","surround"),("tilt","both")):
            bare, framed = pages[a], pages[b]
            require(bare["cells"] == framed["cells"] and bare["lines"] == framed["lines"][1:-1]
                    and all(r["role"] == "cell" for r in bare["lines"])
                    and framed["lines"][0]["role"] == "title" and framed["lines"][-1]["role"] == "footer",
                    "Changed body or surrounding roles")
    return groups


def score(records):
    """Aggregate within each page and paired source before discarding all local identities."""
    sources = _sources(records)
    groups = defaultdict(dict)
    images = defaultdict(set)
    axes = {k:{} for k in METHODS}
    for source in sources.values():
        points = {m:{} for m in METHODS}
        for view,record in source.items():
            page, routes = record["page"],record["routes"]
            totals = {}
            for method in METHODS:
                totals[method],points[method][view] = quality(page,routes[method],record["lines"][method],method)
            comparisons = {}
            for baseline,method in combinations(METHODS,2):
                pair = _paired(points[baseline][view],points[method][view])
                delta = len(routes[method]["crops"])-len(routes[baseline]["crops"])
                pair["cost"] = Counter(added=max(0,delta),saved=max(0,-delta))
                comparisons[method+"-"+baseline] = pair
            for name in _slices(page):
                _accumulate(groups[name],dict(totals,paired=comparisons))
                for method in METHODS:
                    images[name,method].update(c["id"] for c in routes[method]["crops"])
        for method, views in points.items():
            effects = {key:_paired(views[a],views[b]) for key,(a,b) in AXES.items()}
            _accumulate(axes[method],dict(effects,interaction=_interaction(views)))
    for name,counts in groups.items():
        for method in METHODS:
            counts[method]["activity"]["distinct_images"] = len(images[name,method])
    for comparisons in axes.values():
        for effect in comparisons["interaction"].values():
            effect["delta_pp"] = 100*effect["delta"]/effect["n"]
    return dict(sources=len(sources),limit=LIMIT,views={k:list(v) for k,v in AXES.items()},
                groups=dict(groups),axes=axes)
