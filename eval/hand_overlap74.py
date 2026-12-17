"""Post hoc, offline study 74 diagnostic. Run python3 -B -m eval.hand_overlap74 LAB.

Compare Both with the fixed prior, v5 versus the learned detector. Line
membership means an IoU >= 0.50 assignment, even for an unsupported crop.
Page membership requires complete ordered geometry with no extras. Only
fully transcribed pages enter page counts. Exact denotes normalized text.
These descriptive groups depend on both detectors' outcomes.
"""
import argparse
import json
from pathlib import Path

from eval import hand_score74 as study

SCORE = "60fb646cc68f553ae3ff08e5ae54ac0ec3d5b2fc3ffe8935439c7c1387ed28db"
# In the frozen v5 comparison plan the control occupies the old v3 column.
COLUMNS = {"v5": "v3", "learnt": "v5"}
GROUPS = {(True, True): "both", (False, True): "learnt_only",
          (True, False): "v5_only", (False, False): "neither"}
COMMON = ("n", "g_ref", "w_ref")
OUTCOMES = ("g_err", "w_err", "exact")


def breakdown(plan, refs, readings):
    """Use geometric assignments for lines and original detector order for pages."""
    study.check(plan.membership == tuple((r.folder, r.strict) for r in refs.lines)
                and all(type(readings.get(k)) is str for k in plan.slots),
                "Incomplete or reordered observations")
    chars = set(refs.characters)

    def empty():
        return dict.fromkeys(COMMON, 0) | {m: dict.fromkeys(OUTCOMES, 0) for m in COLUMNS}

    result = {cut: {group: empty() for group in GROUPS.values()} for cut in ("lines", "pages")}

    def add(cut, text, eligible, outputs):
        group = GROUPS[eligible["v5"], eligible["learnt"]]
        row = result[cut][group]
        ref = study.metrics._parse(text)
        row["n"] += 1
        for method, raw in outputs.items():
            counts = study.metrics.measure(ref, study.metrics._parse(raw or ""), chars)
            if method == "v5":  # Both sides use the same reference.
                row["g_ref"] += counts["g_ref"]
                row["w_ref"] += counts["w_ref"]
            if raw is None:  # A failed line earns no credit even on an empty normalized reference.
                counts["exact"] = 0
            for key in OUTCOMES:
                row[method][key] += int(counts[key])

    for pos, (_, labels, keys) in enumerate(plan.pages):
        matched, complete, joined = {}, {}, {}
        identity = tuple((i, i) for i in range(len(labels)))
        for method, column in COLUMNS.items():
            values = [None if k is None else readings[k] for k in keys[column]]
            pairs = plan.matches[column][pos]
            matched[method] = {j: values[i] for i, j in pairs}
            complete[method] = len(values) == len(labels) and pairs == identity
            joined[method] = " ".join(s or "" for s in values)
        for j, index in enumerate(labels):
            if index is not None:
                add("lines", refs.lines[index].text, {m: j in matched[m] for m in COLUMNS},
                    {m: matched[m].get(j) for m in COLUMNS})
        if None not in labels:
            add("pages", " ".join(refs.lines[i].text for i in labels), complete, joined)
    return result


def reconcile(result, score):
    """Check shared denominators, both sides' numerators and geometry membership."""
    def totals(rows, method):
        return {k: sum((r if k in COMMON else r[method])[k] for r in rows)
                for k in COMMON + OUTCOMES}

    for method in COLUMNS:
        routes = score["results"]["prior"]["routes"][method]
        for name, cut in (("lines", "all"), ("pages", "pages")):
            expected = routes[cut]["total"]
            actual = totals(result[name].values(), method)
            study.check(all(expected[k] == v for k, v in actual.items()), "Changed transcription totals")
        cells = ("both", method + "_only")
        located = sum(result["lines"][c]["n"] for c in cells)
        study.check(located == score["geometry"][method]["labelled_matched"], "Changed line membership")
        subset = totals([result["pages"][c] for c in cells], method)
        expected = score["breakdown"][method].get("complete", {})
        study.check(all(expected.get(k, 0) == v for k, v in subset.items()), "Changed complete page subset")


def traces(lab, tag, decoded, emissions):
    folder = lab / tag
    proof = json.loads(study.pilot.pinned(folder / "decoded.lock", decoded))
    raw = study.pilot.pinned(folder / "emissions.lock", emissions)
    study.check(proof["emissions"] == proof["results"]["both"]["pin"] == emissions
                and study.seal.encode(proof["evidence"]) == raw,
                "Different emission or decoder receipt")
    return study.read_traces(lab, proof, tag)


def audit(lab):
    score = json.loads(study.pilot.pinned(lab / "scores/hand74.json", SCORE))
    study.check(study.digest(Path(study.__file__)) == score["source"] and
                study.digest(Path(study.pilot.__file__)) == study.original.layout.pages.PILOT and
                study.digest(Path(study.obs.replay.order.__file__)) == study.obs.study.ORDERING,
                "Different scoring or logical character code")
    plans, sizes, control = study.sources(lab)
    plan = plans["v5"]
    study.check(all(plan.geometry[c] == score["geometry"][m] for m, c in COLUMNS.items()),
                "Changed detector assignments")
    earlier = traces(lab, "page67", control["decoded"], control["emissions"])
    recent = traces(lab, "page74", score["decoded"], score["emissions"])
    refs = study.pilot.reference(lab)
    readings = study.readings(earlier, recent, sizes, "beam_lm", refs.characters)
    result = breakdown(plan, refs, readings)
    reconcile(result, score)
    return dict(score=SCORE, **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    try:
        print(json.dumps(audit(cli.parse_args().lab), sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise SystemExit(f"Overlap verification failed ({type(error).__name__})") from None
