"""Private, aggregate-only reading comparison for study 79.

score(records, boxes, references, readings) expects the two inputs to
hand_margin_geometry79.measure, raw Unicode references keyed by each linked
(bucket, slot), and four aligned lists of pages of {text, bucket, markers}
per crop. An unsupported crop must have bucket=None, text="" and markers=0.
The caller authenticates the source, observer and decoder receipts.

Report structure:
  geometry: the separately rematched geometry report.
  routes[method][cut]: total, unlabelled folders, breakdown and percentages.
  paired[after-before][cut]: transitions, the same slices and paired rates.
  primary: learned-base lines GER in percentage points, with the paired interval.
  gates: research checks only. Retain the detector regardless of the outcome.

The anonymous, unlabelled folder counters are in ascending comparison rank
order and must stay inside private lab aggregates. Slice counts overlap.
Lines use only linked base matches at 0.50, with the proposal index held
fixed for all corrected methods. Direct uses the original reference index.
Pages join all detections, in order, on every fully linked page, even empty
or extra detections. Extra counts on pages use each route's fresh 0.50
assignment. Crops count every logical use, including unlinked rows, extras
and incomplete pages. Their digit changes describe raw readings only and
carry no correctness implication. Direct has no paired crop contrast.

Use study 67's raw digits, normalized text, bit-vector edits and conjunct
counts. No vocabulary is supplied, so no unseen-character results are
reported. Unsupported lines contribute empty text and cannot earn exact
credit. A valid empty output is scored normally. A gain of an error event
means more errors. All width-class changes include support transitions;
bucket_switch counts only moves between two supported widths.
"""
from collections import Counter

import numpy as np

if __package__:
    from . import hand_margin_geometry79 as geometry
    from . import hand_metrics67 as prior
else:
    import hand_margin_geometry79 as geometry
    import hand_metrics67 as prior

pilot = prior.pilot
check = pilot.check
METHODS = geometry.METHODS
CONTRASTS = (*geometry.CONTRASTS, ("direct", "base"))
FOLDERS, DRAWS, SEED = 20, 5000, 7901
BUCKETS = (512, 768, 1024, 1280, 1536)
CUTS = ("lines", "pages", "crops")
AXES = ("portrait", "landscape")
SLICES = dict(lines=(*AXES, "edge", "interior", "close", "isolated"), pages=AXES,
              crops=(*AXES, "fully_linked", "incomplete"))


def width(box):
    """Study 67 geometry for a half-open rectangle, without decoding any images."""
    x, y, u, v = box
    natural = max(1, round(48*(u-x)/(v-y)))
    return natural, next((w for w in BUCKETS if natural+16 <= w), None)


def _string(value):
    return type(value) is str and not any(0xd800 <= ord(c) <= 0xdfff for c in value)


def _validate(records, boxes, references, readings):
    keys = {tuple(x) for r in records for x in r["links"] if x is not None}
    check(type(references) is dict and references.keys() == keys and all(
        type(key) is tuple and len(key) == 2 and all(type(x) is int for x in key) and _string(value)
        for key, value in references.items()), "Invalid or incomplete reference links")
    check(type(readings) is dict and readings.keys() == set(METHODS), "Incomplete reading routes")
    for method, pages in readings.items():
        check(type(pages) is list and len(pages) == len(records), "Missing page readings")
        for page, rects in zip(pages, boxes[method], strict=True):
            check(type(page) is list and len(page) == len(rects), "Missing or extra crop reading")
            for row, box in zip(page, rects, strict=True):
                check(type(row) is dict and row.keys() == {"text", "bucket", "markers"}
                      and _string(row["text"]) and type(row["markers"]) is int
                      and 0 <= row["markers"] <= len(row["text"]), "Invalid logical reading")
                bucket = width(box)[1]
                if bucket is None:
                    check(row["bucket"] is None and not row["text"] and not row["markers"],
                          "Unsupported crop must have an empty observation")
                else:
                    check(type(row["bucket"]) is int and row["bucket"] == bucket and len(row["text"]) <= bucket//4,
                          "Wrong width bucket or impossible decoded length")


def _table(cut):
    return dict(total=Counter(n=0), folders=[Counter(n=0) for _ in range(FOLDERS)],
                breakdown={name: Counter(n=0) for name in SLICES[cut]})


def _add(table, folder, slices, counts):
    data = {k: int(v) for k, v in counts.items()}
    table["total"].update(data)
    table["folders"][folder].update(data)
    for name in slices:
        table["breakdown"][name].update(data)


def _crop(box, row):
    raw, bucket = row["text"], row["bucket"]
    return dict(n=1, natural_width_sum=width(box)[0], supported=bucket is not None,
                unsupported=bucket is None, markers=row["markers"], marker_crops=row["markers"] > 0,
                supported_empty=bucket is not None and not raw,
                **{f"bucket_{w}": bucket == w for w in BUCKETS})


def _movement(old, new, left, right):
    a, b = left["bucket"], right["bucket"]
    supported = a is not None and b is not None
    same = tuple(old) == tuple(new)
    return dict(n=1, same_box=same, moved=not same, changed_text=left["text"] != right["text"],
                same_box_text_change=same and left["text"] != right["text"],
                marker_delta=right["markers"]-left["markers"], bucket_changed=a != b,
                both_supported=supported, both_unsupported=a is None and b is None,
                bucket_switch=supported and a != b, wider_bucket=supported and b > a,
                narrower_bucket=supported and b < a, support_lost=a is not None and b is None,
                support_gained=a is None and b is not None)


def _observations(text, hypotheses, flags):
    ref = prior._parse(text)
    chars = set(text)
    parsed, counts, cache = {}, {}, {}
    for name, raw in hypotheses.items():
        if raw not in cache:
            value = prior._parse(raw)
            scores = prior.measure(ref, value, chars)
            cache[raw] = value, {k: v for k, v in scores.items() if not k.startswith("unseen_")}
        parsed[name], basic = cache[raw]
        row = counts[name] = Counter({**basic, **flags[name]})
        if row["forced"]:
            row["literal"] = row["nfc"] = row["exact"] = 0
    return parsed, counts


def _read(tables, paired, cut, folder, slices, text, raw, flags, changes=None):
    parsed, counts = _observations(text, raw, flags)
    for name, row in counts.items():
        _add(tables[name][cut], folder, slices, row)
    for after, before in CONTRASTS:
        a, b = parsed[before], parsed[after]
        values = prior._changes(a, b, counts[before], counts[after])
        values["changed_digits"] = a.digits != b.digits
        if changes is not None:
            # n is one occurrence for both reading and crop transitions.
            values = {**values, **changes[after+"-"+before]}
        _add(paired[after+"-"+before][cut], folder, slices, values)


def _crops(tables, paired, folder, slices, boxes, pages):
    for method in METHODS:
        for box, row in zip(boxes[method], pages[method], strict=True):
            _add(tables[method]["crops"], folder, slices, _crop(box, row))
    for after, before in geometry.CONTRASTS:
        for j, box in enumerate(boxes[before]):
            left, right = pages[before][j], pages[after][j]
            delta = _movement(box, boxes[after][j], left, right)
            x, y = pilot.digits(left["text"]), pilot.digits(right["text"])
            values = tuple(map(int, x)) != tuple(map(int, y))
            delta.update(changed_digits=x != y, changed_values=values, changed_script_only=x != y and not values)
            _add(paired[after+"-"+before]["crops"], folder, slices, delta)


def _lines(tables, paired, folder, record, pairs, boxes, pages, references):
    slices = geometry._strata(record)
    for j, i in pairs:
        key = record["links"][i]
        if key is None:
            continue
        selected = {m: i if m == "direct" else j for m in METHODS}
        rect = {m: boxes[m][pos] for m, pos in selected.items()}
        rows = {m: pages[m][pos] for m, pos in selected.items()}
        raw = {m: row["text"] for m, row in rows.items()}
        flags = {}
        for name, row in rows.items():
            iou = geometry._iou(record["boxes"][i], rect[name])
            flags[name] = dict(_crop(rect[name], row), forced=row["bucket"] is None,
                               below_iou50=2*iou < 1, below_iou75=4*iou < 3)
        changes = {b+"-"+a: _movement(rect[a], rect[b], rows[a], rows[b]) for b, a in CONTRASTS}
        groups = [name for name in SLICES["lines"] if i in slices[name]]
        _read(tables, paired, "lines", folder, groups, references[tuple(key)], raw, flags, changes)


def _page(tables, paired, folder, axis, record, boxes, pages, references):
    text = " ".join(references[tuple(link)] for link in record["links"])
    raw, flags = {}, {}
    for method, rows in pages.items():
        # Fresh matching here is for bookkeeping only, never a text filter.
        matched = geometry.detector.match(record["boxes"], boxes[method], record["width"], record["height"])
        used = {j for j, _ in matched}
        parts = [row["text"] for row in rows]
        raw[method] = " ".join(parts)
        flags[method] = dict(ref_lines=len(record["boxes"]), crops=len(rows),
                             missed=len(record["boxes"])-len(used), extra=len(rows)-len(used),
                             extra_nonempty=sum(bool(t) for j, t in enumerate(parts) if j not in used),
                             unsupported=sum(r["bucket"] is None for r in rows),
                             markers=sum(r["markers"] for r in rows),
                             no_crops=not rows, all_empty=not any(parts))
    _read(tables, paired, "pages", folder, (axis,), text, raw, flags)


def _weights():
    """One draw matrix, shared across every comparison and endpoint."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(0, FOLDERS, (DRAWS, FOLDERS))
    return np.array([np.bincount(ids, minlength=FOLDERS) for ids in indices])


def _paired_rates(old, new, measures, weights):
    """Pool raw edit and reference counts inside each draw, before division."""
    rates = {}
    for key, (field, denominator) in measures.items():
        rows = []
        for a, b in zip(old["folders"], new["folders"], strict=True):
            check(a[denominator] == b[denominator], "Reference denominator changed")
            rows.append((b[field]-a[field], a[denominator]))
        values = np.asarray(rows, dtype=np.int64)
        delta, n = map(int, values.sum(axis=0))
        sample = weights @ values
        good = sample[:, 1] > 0
        changes = 100*sample[good, 0]/sample[good, 1]
        interval = np.percentile(changes, (2.5, 97.5), method="linear").tolist() if len(changes) else None
        rates[key] = dict(n=n, before=old["total"][field], after=new["total"][field], delta=delta,
                          delta_pp=100*delta/n if n else None, interval_pp=interval,
                          undefined_draws=int((~good).sum()))
    return rates


def _summarize(tables, paired):
    weights = _weights()
    for report in (tables, paired):
        for cuts in report.values():
            for cut, table in cuts.items():
                total = table["total"]
                combined = Counter()
                for folder in table["folders"]:
                    combined.update(folder)
                check(total == combined, "Inconsistent folder aggregation")
                if report is tables:
                    rates = {"unsupported": ("unsupported", "n")} if cut == "crops" else pilot.RATES
                    table["percent"] = {k: 100*total[a]/total[b] if total[b] else None for k, (a, b) in rates.items()}
    for after, before in CONTRASTS:
        for cut, result in paired[after+"-"+before].items():
            old, new = tables[before][cut], tables[after][cut]
            a, b, events = old["total"], new["total"], result["total"]
            check(a["n"] == b["n"] == events["n"], "Unpaired measurement")
            check(events["changed_digits"] == events["changed_values"]+events["changed_script_only"],
                  "Inconsistent paired digits")
            if cut != "pages":
                check(b["unsupported"]-a["unsupported"] == events["support_lost"]-events["support_gained"]
                      and events["bucket_changed"] == events["support_lost"]+events["support_gained"]
                      + events["bucket_switch"], "Inconsistent support transitions")
            if cut != "crops":
                check(b["g_err"]-a["g_err"] == events["g_delta"]
                      and all(b[k]-a[k] == events[k+"_gained"]-events[k+"_lost"]
                              for k in ("literal", "nfc", "exact", "digits_ok", "value_ok")),
                      "Inconsistent paired reading transitions")
            rates = {"unsupported": ("unsupported", "n")} if cut == "crops" else pilot.RATES
            result["rates"] = _paired_rates(old, new, rates, weights)


def _gates(geom, tables, primary):
    base, learned = tables["base"], tables["learned"]
    upper = primary["interval_pp"]
    checks = dict(primary_supported=upper is not None and primary["undefined_draws"] == 0 and upper[1] < 0,
                  exact_lines=learned["lines"]["total"]["exact"] >= base["lines"]["total"]["exact"],
                  unsupported=learned["crops"]["total"]["unsupported"] <= base["crops"]["total"]["unsupported"],
                  page_errors=learned["pages"]["total"]["g_err"] <= base["pages"]["total"]["g_err"],
                  **{k: v for k, v in geom["gates"].items() if k != "geometry_pass"})
    return dict(checks, advance=all(checks.values()))


def score(records, boxes, references, readings):
    """Validate all four routes, then return private aggregates and the prespecified research checks."""
    geom = geometry.measure(records, boxes)
    matches = geometry.correspondence(records, boxes)
    _validate(records, boxes, references, readings)
    tables = {m: {cut: _table(cut) for cut in CUTS} for m in METHODS}
    paired = {b+"-"+a: {cut: _table(cut) for cut in CUTS if b != "direct" or cut != "crops"}
              for b, a in CONTRASTS}
    for p, record in enumerate(records):
        folder = record["folder_group"]-41
        axis = "landscape" if record["width"] > record["height"] else "portrait"
        complete = None not in record["links"]
        rects = {m: boxes[m][p] for m in METHODS}
        pages = {m: readings[m][p] for m in METHODS}
        _crops(tables, paired, folder, (axis, "fully_linked" if complete else "incomplete"), rects, pages)
        _lines(tables, paired, folder, record, matches[p], rects, pages, references)
        if complete:
            _page(tables, paired, folder, axis, record, rects, pages, references)
    _summarize(tables, paired)
    for m, cuts in tables.items():
        check(cuts["lines"]["total"]["n"] == geom["exposure"]["baseline_linked_matches"]
              and cuts["pages"]["total"]["n"] == geom["exposure"]["fully_linked_pages"]
              and cuts["crops"]["total"]["n"] == geom["exposure"]["references" if m == "direct" else "proposals"],
              "Population drift")
    primary = paired["learned-base"]["lines"]["rates"]["ger"]
    return dict(geometry=geom, routes=tables, paired=paired, primary=primary,
                bootstrap=dict(folders=FOLDERS, draws=DRAWS, seed=SEED, method="PCG64", percentile="linear"),
                gates=_gates(geom, tables, primary))
