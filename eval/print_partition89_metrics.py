"""Paired CPU outcomes for the whole-line partition trial.

Call score(root, pin, paths, pins) with the development pack and its digest,
and method -> integer seed -> prediction file and SHA-256, respectively.
The caller verifies model, execution and transfer receipts independently.
Count each band once for geometry and pool the three readers for text.
No confidence decisions, gap margins or reference cuts enter prediction.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import print_spacing78_metrics as prior
else:
    import print_spacing78_metrics as prior


metric, m, ink, check = prior.metric, prior.m, prior.ink, prior.check
ARMS = ("varied", "unary", "joint")
SEEDS = prior.SEEDS
PAIRS = (("joint", "varied"), ("unary", "varied"), ("joint", "unary"))
PLAN = {a+"-"+b: tuple(int(k == a)-int(k == b) for k in ARMS) for a, b in PAIRS}
PINS = {**prior.PINS,
        prior: "6363c9a281a7abab35a811028dfb42bfe80dd785a59be4855d5eb50f62780ea8",
        m.ev: "75b9d83b40c6702fc10a3a64f2ba2c36299db57574068e8f487c3eadc5a9ffd8",
        sys.modules[m.budget.__module__]: "c86ab027fbd2c56972b3fbbfe29eb9e4120139e28f93f6a7b33cc79a6c771c2e"}
PACK = "7bf7018494e97bbc3dc229344f1d09ae2e71119962faab3b2d8c8657924a0501"
GAPS = 104010
DRAWS = 2000
RATES = dict(prior.RATES,
             missed_cuts=("geometry", "unique", "missed_cuts", "spaces"),
             false_cuts=("geometry", "unique", "false_cuts", "non_boundary_gaps"))
WORD_CHANGES = ("literal", "script_only", "digit_script_only", "dropped_zero",
                "unexpected_digit_words", "high_wrong_matched")


def files(paths, pins):
    for obj in (paths, pins):
        check(type(obj) is dict and obj.keys() == set(ARMS) and
              all(type(row) is dict and row.keys() == set(SEEDS) and all(type(s) is int for s in row)
                  for row in obj.values()), "Expected three arms and three integer reader seeds")
    streams = {a: {} for a in ARMS}
    for a in ARMS:
        for s in SEEDS:
            path = Path(paths[a][s])
            prior.panel.private(path)
            raw = path.read_bytes()
            rows = raw.splitlines()
            check(sha256(raw).hexdigest() == pins[a][s] and len(rows) == 5376,
                  "Changed or incomplete predictions")
            streams[a][s] = rows
    return streams


def opportunities(gold, line):
    """Map each half-open candidate interval to at most one true space.

    Gaps are disjoint. A gap spanning several midpoints owns the first,
    irrespective of the method. Keeping that assignment fixed permits
    paired attribution of every cut. The oracle uses the same foreground
    and actual cropped rectangles, without hypothetical extra gaps.
    """
    check(all(a["box"][2] <= b["box"][0] for a, b in zip(gold, gold[1:]))
          and all(a < b for a, b in line.gaps)
          and all(a[1] <= b[0] for a, b in zip(line.gaps, line.gaps[1:])),
          "Expected ordered, disjoint words and ordered, disjoint gaps")
    centers = [a["box"][2] + b["box"][0] for a, b in zip(gold, gold[1:])]
    owners = {}
    collisions = covered = 0
    for a, b in line.gaps:
        inside = [i for i, x in enumerate(centers) if 2*a <= x < 2*b]
        if inside:
            owners[a, b] = inside[0]
            covered += len(inside)
            collisions += len(inside) > 1
    possible = bool(gold) and len(owners) == len(centers)
    exact = False
    if possible:
        boxes = line.regions([g in owners for g in line.gaps])
        exact = (len(boxes) == len(gold) and
                 m.ev.match(gold, [dict(box=b) for b in boxes]) == tuple((i, i) for i in range(len(gold))))
    return owners, dict(reachable_spaces=len(owners), unreachable_spaces=len(centers)-len(owners),
                        non_boundary_gaps=len(line.gaps)-len(owners),
                        collision_gaps=collisions, collision_misses=covered-len(owners),
                        spaces_without_gap=len(centers)-covered,
                        all_reachable=int(possible), oracle_partition=int(exact))


def observe(ref, rows, line, delta, available):
    boxes = [w["box"] for w in rows[SEEDS[0]]]
    check(all([w["box"] for w in rows[s]] == boxes for s in SEEDS), "Reader-dependent boxes")
    cuts = set(m.partition(line, boxes))
    shape = metric.geometry(ref, rows[SEEDS[0]], delta, line.gaps, cuts)
    geom, terms, match = shape
    # Replace every midpoint-dependent count before assigning credit or comparing arms.
    owners, ceiling = available
    hit = {owners[g] for g in cuts if g in owners}
    false = len(cuts)-len(hit)
    geom.update(ceiling)
    geom["correct_cuts"], geom["false_cuts"] = len(hit), false
    geom["missed_cuts"] = geom["spaces"]-len(hit)
    geom["unassigned_false_cuts"] = false-sum(t["false_cuts"] for t in terms)
    geom["partition_exact"] = int(len(match) == len(terms) == len(boxes)
                                  and not false and not geom["missed_cuts"])
    for i, t in enumerate(terms):
        t["left_missed"] = int(i > 0 and i-1 not in hit)
        t["right_missed"] = int(i < len(terms)-1 and i not in hit)
    if geom["pairs"]:
        geom["central_cut"] = int(ref["code_indices"][0] in hit)
    check(geom["unassigned_false_cuts"] >= 0 and geom["false_cuts"] <= geom["non_boundary_gaps"]
          and geom["unreachable_spaces"] <= geom["missed_cuts"]
          and (not terms or geom["partition_exact"] <= geom["oracle_partition"]), "Invalid cut accounting")
    reads, details = {}, {}
    assigned = set(match.values())
    for s in SEEDS:
        record, details[s] = metric.reading(ref, rows[s], shape)
        for i, item in enumerate(details[s]):
            item["high_wrong_matched"] = int(item["wrong_matched"] and rows[s][match[i]]["score"] >= m.HIGH)
        extra = [w for j, w in enumerate(rows[s]) if j not in assigned]
        record.update(high_extra=sum(w["score"] >= m.HIGH for w in extra),
                      extra_digits=sum(bool(m.ev.digits(w["text"])) for w in extra),
                      high_wrong_matched=sum(item["high_wrong_matched"] for item in details[s]))
        reads[s] = record
    return metric.Observation(geom, terms, cuts, rows, reads, details)


def compare(before, after):
    change = metric.compare(before, after)
    # Extra emissions have no matched reference. Keep those in the band totals.
    for s in SEEDS:
        for old, new, detail in zip(before.details[s], after.details[s], change.details[s], strict=True):
            shifts = metric.shifts(old, new, WORD_CHANGES)
            detail.update(shifts)
            change.reads[s].update(shifts)
    # A change on one reader vetoes the band even if a different reader recovers it.
    for kind in ("single_exact", "pair_exact"):
        for motion in ("gained", "lost"):
            key = kind+"_"+motion
            change.geometry[key+"_any"] = int(any(change.reads[s][key] for s in SEEDS))
    return change


def group(root, rows, pages, streams, differences):
    refs, pixels = {}, {}
    tables = {a: metric.Tables() for a in ARMS}
    records = {a: {} for a in ARMS}
    for j, ref, item in rows:
        i = ref["id"]
        check(i not in refs, "Repeated band")
        refs[i] = ref
        array = ink.load_image(root/"inputs", item)
        pixels[i] = array.tobytes()
        line = m.robust_ink.RobustLine.observe(array)
        cfg = dict(ref, dimensions=array.shape[::-1], ruled=ref["paper"] == "rule")
        bg, _ = metric.panel.canvas(cfg, ref["kind"])
        delta = array != np.asarray(bg)
        available = opportunities(ref["words"], line)
        for a in ARMS:
            words = {s: m.decode(streams[a][s][j], item) for s in SEEDS}
            obs = observe(ref, words, line, delta, available)
            records[a][i] = obs
            tables[a].line(ref, obs)
        for new, old in PAIRS:
            differences[new+"-"+old].line(ref, compare(records[old][i], records[new][i]))
    for page, ids in metric.page_ids(pages, refs, pixels):
        sp, code = page["spacing"], page["view"]
        scopes = [(s, 1) for s in ("pages", "pages/"+sp, "pages/"+code, "pages/"+sp+"/"+code)]
        values = {a: metric.page_counts(refs, ids, records[a]) for a in ARMS}
        for a in ARMS:
            tables[a].add(scopes, *values[a])
        for new, old in PAIRS:
            differences[new+"-"+old].add(scopes, *prior.page_change(values[old], values[new]))
    return {a: v.result() for a, v in tables.items()}


def rate_data(tables):
    rows = []
    for level, scope, key, total in RATES.values():
        v = [tables[a][level].get(scope, Counter()) for a in ARMS]
        n = v[0][total]
        check(all(x[total] == n and 0 <= x[key] <= n for x in v), "Unpaired denominator")
        rows.append([*(x[key] for x in v), n])
    return rows


def estimate(groups, *, draws=DRAWS):
    """Resample the same whole groups for all outcomes. Pool counts before division."""
    n = len(groups)
    data = np.asarray([groups[g] for g in sorted(groups)])
    check(data.shape == (n, len(RATES), len(ARMS)+1) and n > 0 and type(draws) is int and draws >= 2
          and data.dtype.kind in "iu" and (data >= 0).all() and (data[:, :, :-1] <= data[:, :, -1:]).all(),
          "Invalid population")
    data = data.astype(np.int64, copy=False)
    rng = np.random.Generator(np.random.PCG64(8901))
    weights = np.array([np.bincount(ids, minlength=n) for ids in rng.integers(0, n, (draws, n))])
    sampled = (weights @ data.reshape(n, -1)).reshape(draws, *data.shape[1:])
    check((sampled[:, :, -1] > 0).all(), "Empty resample")
    output = {}
    for name, contrast in PLAN.items():
        hits = data[:, :, :-1] @ contrast
        rates = 100*(sampled[:, :, :-1] @ contrast)/sampled[:, :, -1]
        limits = np.percentile(rates, [2.5, 97.5], axis=0, method="linear")
        output[name] = {}
        for j, rate in enumerate(RATES):
            diff = hits[:, j]
            den = int(data[:, j, -1].sum())
            output[name][rate] = dict(n=den, delta=int(diff.sum()), delta_pp=100*int(diff.sum())/den,
                interval_pp=limits[:, j].tolist(), up=int((diff > 0).sum()), down=int((diff < 0).sum()),
                tied=int((diff == 0).sum()))
    return output


def reconcile(tables, differences, estimates, gaps):
    for item in tables.values():
        g = item["geometry"]
        u = g["unique"]
        check(u["bands"] == 5376 and u["candidates"] == gaps and u["spaces"] == 16384
              and u["reachable_spaces"]+u["non_boundary_gaps"] == gaps
              and u["spaces_without_gap"]+u["collision_misses"] == u["unreachable_spaces"] <= u["missed_cuts"]
              and u["unreachable_spaces"]+u["reachable_spaces"] == u["spaces"]
              and u["correct_cuts"]+u["false_cuts"] == u["selected"]
              and u["correct_cuts"]+u["missed_cuts"] == u["spaces"]
              and u["oracle_partition"] <= u["all_reachable"] <= u["positive"] == 5120
              and g["ordinary"]["bands"] == g["pages"]["pages"] == 4096
              and all(g["spacing/"+v]["bands"] == 1024 for v in metric.panel.k.VIEWS)
              and g["target"]["pairs"] == g["target"]["singles"] == 512
              and g["ordinary/numeric"]["gold"] == g["role/code"]["gold"] == 1536
              and g["amount/ascii"]["gold"] == g["amount/bengali"]["gold"] == 512
              and g["negative/plain"]["bands"] == g["negative/rule"]["bands"] == 128,
              "Changed source population or inconsistent cut counts")
        for values in item["seeds"].values():
            for name, n in (("unique", 21504), ("placed", 86016)):
                c = values[name]
                check(c["gold"] == n == c["correct"]+c["wrong_matched"]+c["missed"]
                      and c["emitted"] == n-c["missed"]+c["extras"]
                      and 0 <= c["high_wrong_matched"] <= c["wrong_matched"]
                      and c["high_extra"] <= c["extras"]
                      and c["high_extra"]+c["high_wrong_matched"] == c["high_wrong"] <= c["high"]
                      and c["extra_digits"] <= c["extras"], "Unbalanced regions")
    for new, old in PAIRS:
        name = new+"-"+old
        change, before, after = differences[name], tables[old], tables[new]
        cuts = change["geometry"]["unique"]
        left, right = before["geometry"]["unique"], after["geometry"]["unique"]
        check(right["false_cuts"]-left["false_cuts"] == cuts["new_false"]-cuts["fixed_false"]
              and right["missed_cuts"]-left["missed_cuts"] == cuts["new_miss"]-cuts["fixed_miss"],
              "Cut movement mismatch")
        for field in ("single_exact", "pair_exact"):
            for motion in ("gained", "lost"):
                key = field+"_"+motion
                readers = [change["seeds"][s]["target"][key] for s in SEEDS]
                bands = change["geometry"]["target"][key+"_any"]
                check(max(readers) <= bands <= sum(readers) == change["pooled"]["target"][key],
                      "Inconsistent per-reader target transition")
        for s in SEEDS:
            changed = change["seeds"][s]["unique"]
            for field in WORD_CHANGES:
                delta = after["seeds"][s]["unique"][field]-before["seeds"][s]["unique"][field]
                check(changed[field+"_gained"]-changed[field+"_lost"] == delta, "Unbalanced word changes")
        for rate, (level, scope, field, total) in RATES.items():
            point = estimates[name][rate]
            c = change[level][scope]
            delta = after[level][scope][field]-before[level][scope][field]
            check(point["n"] == before[level][scope][total] == after[level][scope][total]
                  and delta == point["delta"] and point["up"]+point["down"]+point["tied"] == 256,
                  "Rate disagreement")
            if field+"_gained" in c:
                check(c[field+"_gained"]-c[field+"_lost"] == delta, "Unbalanced paired transitions")


def decision(estimates, differences):
    primary = "joint-varied"
    result = estimates[primary]
    supported = result["ordinary_partition"]["interval_pp"][0] > 0
    protections = {k: result[k]["delta"] >= 0 for k in ("partition_compact", "placed", "pages")}
    protections.update({k: result[k]["delta"] <= 0 for k in ("single_split", "pair_join")})
    protections.update({k: result[k]["delta"] < 0 for k in ("missed_cuts", "false_cuts")})
    targets = differences[primary]["geometry"]["target"]
    for kind in ("single", "pair"):
        key = kind+"_exact_lost_any"
        check(key in targets and type(targets[key]) is int and 0 <= targets[key] <= 512,
              "Missing or invalid exact target loss count")
        protections["preserve_"+kind+"_exact"] = targets[key] == 0
    return dict(primary_supported=supported, safeguards=protections, advance=supported and all(protections.values()))


def score(root, pin, paths, pins):
    check(pin == PACK, "Expected the frozen study 89 development panel")
    if __package__:
        from . import print_panel89 as panel
    else:
        import print_panel89 as panel
    check(all(ink.digest(Path(mod.__file__)) == sha for mod, sha in PINS.items()), "Changed scoring code")
    root = Path(root)
    groups, pages = panel.load(root, PACK)
    streams = files(paths, pins)
    distinct = {a: metric.Tables() for a in ARMS}
    differences = {name: metric.Tables() for name in PLAN}
    rates = {}
    for key in sorted(groups):
        result = group(root, groups[key], pages[key], streams, differences)
        rates[key] = rate_data(result)
        for a in ARMS:
            distinct[a].merge(result[a])
    estimates = estimate(rates)
    totals = {a: v.result() for a, v in distinct.items()}
    shifts = {a: v.result() for a, v in differences.items()}
    reconcile(totals, shifts, estimates, GAPS)
    return dict(stage=pin, predictions=pins, sources=len(groups), draws=DRAWS, methods=totals,
                paired=shifts, estimates=estimates, decision=decision(estimates, shifts))
