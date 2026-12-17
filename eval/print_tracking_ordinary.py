"""Post hoc geometry diagnostics for the frozen #52 main development panel only.

Run python3 -B eval/print_tracking_ordinary.py "$LAB" for aggregate JSON.
No inference, threshold search or routing. Unique ordinary geometry is counted
once, readings once per reader, pages once per variant and reader. An ordinary
band appears on four pages. All bounds condition on unchanged NFC readings of
identical boxes from the same robust mask, input and reader. The original
foreground changes the crops and is excluded. CTC batching could affect a
fresh reading. There is no claim about a replacement model's performance.

The ordinary required boxes come from true whitespace midpoints applied to
observed foreground. Gap widths are in pixels, relative to mask height,
the within-line median candidate width or the narrowest true space. The last
ratio requires labels. Interior first and last refer to ordered runs of
empty columns within the same word. Single interior gaps are counted as sole.
The generator fixes heading and compound positions, so a role difference is
confounded with position and wording. No character boundaries are inferred.

Page failed_correct counts ordinary-only failures where all required boxes
carry stable correct readings. The whole-partitions subset also requires an
observed complete partition per ordinary band. A stable wrong word rules
out recovery, while a missing or disputed read alone leaves it unknown.
Tags count observed regions with purely decimal text in a parent read.
Unlisted counts are zero. Every diagnostic uses the full main development set.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import print_tracking_metrics as m
else:
    import print_tracking_metrics as m

REPORT = "49eec26ef15282e461ad40d1f1c0aebc1649198e4587952072127ac211ee8e6a"
ROBUST = ("parent", "relative", "compact", "expanded")
ORDINARY = ("bn", "en", "mixed")
check = m.check


def tag(words):
    """Only parent observations. An empty region never counts as decimal."""
    numeric = sum(w["text"].isdecimal() for w in words)
    if not words:
        return "no_regions"
    if numeric == len(words):
        return "all_decimal"
    return "some_decimal" if numeric else "no_decimal"


def partition_geometry(line, gold):
    """Audit true spaces by midpoint. Interior runs do not identify individual glyphs."""
    centers = [a["box"][2] + b["box"][0] for a, b in zip(gold, gold[1:])]
    spaces, inside = {}, {}
    for g in line.gaps:
        l, r = g
        hits = [i for i, c in enumerate(centers) if 2*l <= c < 2*r]
        owners = [i for i, w in enumerate(gold) if w["box"][0] < l < r < w["box"][2]]
        check(len(hits) + len(owners) == 1, "Ambiguous or unowned gap")
        if hits:
            spaces[g] = hits[0]
        else:
            inside[g] = owners[0]
    check(list(spaces.values()) == list(range(len(gold)-1)), "Missing or duplicated space")
    boxes = line.regions([g in spaces for g in line.gaps])
    pairs = m.ev.match(gold, [{"box": b} for b in boxes])
    check(pairs == tuple((i, i) for i in range(len(gold))), "Required partition has incomplete geometry")
    return spaces, inside, boxes


def evidence(gold, boxes, histories):
    """Count stable observations. Never borrow text from another location or seed."""
    seen = defaultdict(set)
    whole = False
    for words in histories:
        whole |= [w["box"] for w in words] == boxes
        for w in words:
            seen[tuple(w["box"])].add(m.ev.nfc(w["text"]))
    counts = Counter(required=len(boxes), whole_seen=int(whole))
    for w, box in zip(gold, boxes, strict=True):
        known = seen[tuple(box)]
        if not known:
            counts["unseen"] += 1
        elif len(known) > 1:
            counts["conflict"] += 1
        elif w["text"] in known:
            counts["stable_correct"] += 1
        else:
            counts["stable_wrong"] += 1
    status = "wrong" if counts["stable_wrong"] else (
        "unknown" if counts["unseen"] + counts["conflict"] else "correct")
    counts[status+"_lines"] += 1
    return status, whole, counts


def readout(gold, words, required=None):
    """Same IoU and NFC endpoints as #52. Split misses from text errors at intact boxes."""
    pairs = m.ev.match(gold, words)
    check([i for j, i in pairs] == sorted(i for j, i in pairs), "Unordered assignment")
    counts = Counter(gold=len(gold), missed=len(gold)-len(pairs), extras=len(words)-len(pairs))
    for j, i in pairs:
        correct = m.ev.nfc(words[j]["text"]) == gold[i]["text"]
        counts["correct" if correct else "wrong_matched"] += 1
        if required is not None:
            box = "intact" if words[j]["box"] == required[i] else "changed"
            counts[box+("_correct" if correct else "_wrong")] += 1
    ok = counts["correct"] == len(gold) == len(words)
    counts.update(lines=1, complete=int(ok))
    if required is not None:
        same = [w["box"] for w in words] == required
        counts[("cuts_ok" if same else "cuts_wrong") + ("_pass" if ok else "_fail")] += 1
    return ok, counts


def describe(values):
    return dict(n=len(values), low=min(values), median=median(values), high=max(values))


def gap_stats(line, ref, spaces, inside, selected, geometry, ratios):
    """One geometry observation per line. Ratios use the observed mask scale."""
    kind = ref["kind"]
    scopes = ("ordinary", kind, kind+"/face/"+ref["face"], kind+"/size/"+str(ref["size"]),
              kind+"/paper/"+ref["paper"])
    widths = {g: g[1]-g[0] for g in line.gaps}
    typical = median(widths.values())
    h = line.extent[3] - line.extent[1]
    shortest = min(widths[g] for g in spaces)
    widest = max((widths[g] for g in inside), default=0)
    first, last = {}, {}
    for g, i in inside.items():
        first.setdefault(i, g)
        last[i] = g
    for method, cuts in selected.items():
        missed, extra = spaces.keys()-cuts, cuts-spaces.keys()
        c = Counter(lines=1, spaces=len(spaces), interior=len(inside), missed=len(missed),
                    extra=len(extra), same_width_or_overlap=int(shortest <= widest),
                    missed_only=int(bool(missed and not extra)), extra_only=int(bool(extra and not missed)),
                    both=int(bool(missed and extra)), exact=int(not missed and not extra))
        for g, i in spaces.items():
            c[f"space_{i+1}"] += 1
            c[f"missed_{i+1}"] += int(g in missed)
        for g, i in inside.items():
            script = m.ev.script(ref["words"][i]["text"])
            position = "sole" if first[i] == last[i] else (
                "first" if g == first[i] else "last" if g == last[i] else "middle")
            # print_tracking_keys.plan fixes headings at these slots.
            role = "heading" if i == 0 or (kind == "mixed" and i == 2) else "compound"
            for key in (script, f"word_{i+1}", position, role):
                c["interior_"+key] += 1
                c["extra_"+key] += int(g in extra)
        for scope in scopes:
            geometry[method][scope].update(c)
        for g, width in widths.items():
            outcome = ("hit" if g in cuts else "miss") if g in spaces else (
                "false" if g in cuts else "skip")
            for scope in scopes[1:3]:
                dist = ratios[method][scope+"/"+outcome]
                dist["pixels"].append(width)
                dist["over_height"].append(width/h)
                dist["over_median_gap"].append(width/typical)
                dist["over_min_space"].append(width/shortest)


def changes(spaces, selected):
    old, new = selected["compact"], selected["expanded"]
    added, dropped = new-old, old-new
    return Counter(lines=1, changed_lines=int(old != new),
                   new_false=len(added-spaces.keys()), fixed_false=len(dropped-spaces.keys()),
                   new_miss=len(dropped & spaces.keys()), fixed_miss=len(added & spaces.keys()),
                   exact_lost=int(old == spaces.keys() and old != new),
                   exact_gained=int(new == spaces.keys() and old != new))


def page_counts(ok, observed, bad_cuts):
    """Keep target and negative fixed. Give no credit for unobserved or disputed text."""
    fixed = ok["target"] and ok["negative"]
    failed = [k for k in ORDINARY if not ok[k]]
    c = Counter(pages=1, exact=int(fixed and not failed), fixed_fail=int(not fixed),
                fixed_and_ordinary_fail=int(not fixed and bool(failed)))
    if not fixed:
        return c
    states = [observed[k][0] for k in ORDINARY]
    outcome = "wrong" if "wrong" in states else "unknown" if "unknown" in states else "correct"
    c[("failed_" if failed else "passing_")+outcome] += 1
    if not failed:
        return c
    c["ordinary_only"] += 1
    c["only_" + (failed[0] if len(failed) == 1 else "multiple")] += 1
    causes = {bad_cuts[k] for k in failed}
    cause = "all_failed_cuts_bad" if True in causes else "all_failed_cuts_ok"
    c["mixed_failures" if len(causes) > 1 else cause] += 1
    if outcome == "correct" and all(observed[k][1] for k in ORDINARY):
        c["failed_correct_whole_partitions_seen"] += 1
    return c


def audited_inputs(lab):
    """Bind main predictions and the private dev references to the archived aggregate."""
    root = lab/"track52-dev"
    path = lab/"scores"/"track52.json"
    raw = path.read_bytes()
    check(not path.is_symlink() and sha256(raw).hexdigest() == REPORT, "Wrong #52 report")
    report = json.loads(raw)
    check(report["stage_sha256"] == m.PACK, "Changed #52 stage")
    info, refs = m.panel.load(root, m.PACK)
    check(info["split"] == "dev" and len(refs) == 2048, "Expected only #52 development")
    pins = {method: {int(s): h for s, h in hashes.items()}
            for method, hashes in report["predictions_sha256"]["main"].items()}
    paths = {method: {s: lab/"track52"/"reads"/str(s)/"main"/(method+".jsonl")
                      for s in m.SEEDS} for method in m.METHODS}
    streams, _ = m.files(paths, len(refs), pins)
    return root, refs, m.group_pages(root, refs), streams, report["methods"]


def score(lab):
    root, refs, pages, streams, archive = audited_inputs(lab)
    geometry = {k: defaultdict(Counter) for k in ROBUST}
    ratios = {k: defaultdict(lambda: defaultdict(list)) for k in ROBUST}
    comparisons, observed = defaultdict(Counter), defaultdict(Counter)
    reads = {k: defaultdict(Counter) for k in ROBUST}
    page = {k: defaultdict(Counter) for k in ROBUST}
    tags = defaultdict(Counter)
    stored = {}
    for i, ref in enumerate(refs):
        item = {k: ref[k] for k in m.ink.KEYS}
        kind, gold = ref["kind"], ref["words"]
        line = m.robust_ink.RobustLine.observe(m.ink.load_image(root/"inputs", item))
        words, selected = {}, {}
        for k in ROBUST:
            words[k] = {s: m.decode(streams[k][s][i], item) for s in m.SEEDS}
            boxes = [w["box"] for w in words[k][m.SEEDS[0]]]
            check(all([w["box"] for w in row] == boxes for row in words[k].values()),
                  "Changed regions across readers")
            selected[k] = set(m.partition(line, boxes))
        cuts_wrong, needed = {}, None
        if kind in ORDINARY:
            spaces, inside, needed = partition_geometry(line, gold)
            gap_stats(line, ref, spaces, inside, selected, geometry, ratios)
            cuts_wrong = {k: cuts != spaces.keys() for k, cuts in selected.items()}
            for scope in (kind, kind+"/face/"+ref["face"], "ordinary"):
                comparisons[scope].update(changes(spaces, selected))

        state = stored[ref["id"]] = {}
        for s in m.SEEDS:
            status, whole, passed = None, False, {}
            if needed is not None:
                status, whole, seen = evidence(gold, needed, (words[k][s] for k in ROBUST))
                for scope in (kind, "ordinary"):
                    observed[scope].update(seen)
            for k in ROBUST:
                passed[k], counts = readout(gold, words[k][s], needed)
                reads[k][kind].update(counts)
                if needed is not None:
                    reads[k]["ordinary"].update(counts)
                    reads[k][kind+"/face/"+ref["face"]].update(counts)
            state[s] = (kind, passed, (status, whole), cuts_wrong)
            label = tag(words["parent"][s])
            for scope in (kind, kind+"/"+str(s)):
                tags[scope+"/"+label].update(lines=1, **{k+"_complete": int(passed[k]) for k in ROBUST})
    for _, ids in pages:
        for s in m.SEEDS:
            rows = {kind: (passed, seen, bad) for kind, passed, seen, bad in (stored[i][s] for i in ids)}
            check(set(rows) == {*ORDINARY, "target", "negative"}, "Missing or duplicate band")
            for k in ROBUST:
                counts = page_counts({kind: passed[k] for kind, (passed, _, _) in rows.items()},
                                     {kind: rows[kind][1] for kind in ORDINARY},
                                     {kind: rows[kind][2][k] for kind in ORDINARY})
                page[k]["pooled"].update(counts)
                page[k][str(s)].update(counts)

    for k in ROBUST:
        pooled = archive[k]["pooled"]
        for scope in (*ORDINARY, "ordinary", "target", "negative"):
            old = pooled["ordinary/"+scope if scope in ORDINARY else scope]
            counts = reads[k][scope]
            check(counts["lines"] == old["bands"] and all(counts[x] == old.get(x, 0) for x in
                  ("complete", "correct", "gold", "missed", "extras", "wrong_matched")), "Reading drift")
            if scope in ORDINARY:
                gaps = geometry[k][scope]
                check(gaps["missed"]*len(m.SEEDS) == old["spaces"]-old["correct_cuts"]
                      and gaps["extra"]*len(m.SEEDS) == old["false_cuts"], "Cut drift")
        for seed, c in page[k].items():
            expected = (pooled if seed == "pooled" else archive[k]["seeds"][seed])["pages"]
            check(c["exact"] == expected["exact"] and c["pages"] == expected["pages"], "Page drift")
    stats = {k: {scope: {key: describe(seq) for key, seq in entry.items()}
                 for scope, entry in by_scope.items()} for k, by_scope in ratios.items()}
    return dict(report_sha256=REPORT, stage_sha256=m.PACK, geometry=geometry, gap_summary=stats,
                compact_to_expanded=comparisons, readings=reads, parent_tags=tags, evidence=observed, pages=page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    print(json.dumps(score(parser.parse_args().lab), sort_keys=True, separators=(",", ":"), allow_nan=False))
