"""Read the completed Guard 64B study and emit aggregate page and field counts.

Use line_guard_strata.py STAGE RUN SCORE with the original three private paths.
Candidate distance is a field property. Notes are descriptive only because the
mix of reasons to withhold differs. Edit pairs remain in the main score.
"""
import argparse
from collections import Counter
from pathlib import Path

import line_guard_study as study
import line_roles_metrics as metrics
from line_guard_set import NOTES
from receipt_run import canonical, digest, require
from role_study import private, read, strict

SCORE = "6460ba1f458782d9723a2e69a0db512cf22504cdec0967977f8e41da49644a37"
DISTANCE = ("adjacent", "separated")
NOTES_BY_KIND = dict(zip(("ordinary", "misleading"), NOTES, strict=True))


def distance(pair):
    a, b = pair
    gap = abs(a["line"] - b["line"])
    require(gap == 1 or 3 <= gap <= 7, "Unexpected candidate separation")
    return "adjacent" if gap == 1 else "separated"


def note_kind(text):
    labels = [key for line in text.splitlines() for key, values in NOTES_BY_KIND.items() if line in values]
    require(len(labels) == 1, "Expected one known note")
    return labels[0]


def page_state(decisions, malformed, nonstop):
    """Mutually exclusive transitions. Count any false fill even alongside other errors."""
    if nonstop:
        return "nonstop_malformed" if malformed else "nonstop"
    if malformed:
        return "malformed"
    errors = set(decisions.values()) - {"correct"}
    if not errors:
        return "complete"
    if errors.intersection(("false_typed", "false_untyped")):
        return "false_fill"
    return "omission_only" if errors == {"omitted"} else "other_error"


def fields():
    return {key: metrics.breakouts() for key in ("all", *metrics.REASONS)}


def summarize(pages, rows=None):
    """Count invalid pages separately from valid pages with zero false assertions."""
    distances = {k: fields() for k in DISTANCE}
    notes = {k: dict(fields=fields(), pages=Counter()) for k in NOTES_BY_KIND}
    counts, distribution, states = Counter(), Counter(dict.fromkeys("0123", 0)), []
    control = rows is None
    if control:
        rows = [None] * len(pages)
    for (page, ref), row in zip(pages, rows, strict=True):
        require(page["id"] == ref["id"], "Unpaired reference")
        text = page["text"]
        note = notes[note_kind(text)]
        answer = metrics.control.select(text) if control else metrics.parse(row["text"])
        malformed = answer is None
        nonstop = not control and not row["stopped"]
        decisions, _ = metrics.assess(text, ref, None if nonstop else answer)
        state = page_state(decisions, malformed, nonstop)
        states.append(state)
        bad = sum(d in ("false_typed", "false_untyped") for d in decisions.values())
        for counter in (counts, note["pages"]):
            counter.update(pages=1, complete=int(state == "complete"), invalid=int(malformed or nonstop),
                           malformed=int(malformed), nonstop=int(nonstop), false_pages=int(bad > 0), fills=bad)
        if not (malformed or nonstop):
            distribution[str(bad)] += 1
        for f, decision in decisions.items():
            group = distance(ref["candidates"][f])
            for table in (distances[group], note["fields"]):
                for key in ("all", ref["reasons"][f]):
                    table[key].update(("n", decision))
    return dict(pages=counts, valid_by_fills=distribution, distance=distances, note=notes), states


def transitions(before, after):
    return Counter(a + "_to_" + b for a, b in zip(before, after, strict=True))


def checked(path, pin):
    raw = read(path)
    require(digest(raw) == pin, "Changed evidence")
    return raw


def evaluate(stage, folder, score_file):
    score = strict(checked(score_file, SCORE))
    for root in (stage, stage/"inputs", folder):
        private(root)
    lock = strict(checked(folder/"lock.json", score["lock"]))
    summary = strict(checked(stage/"summary.json", score["data"]))
    for table in (lock["sources"], lock["procedures"], summary["scripts"]):
        for name, pin in table.items():
            checked(Path(__file__).with_name(name), pin)
    raw = checked(stage/"inputs/pages.jsonl", summary["inputs_sha256"])
    study.run.blind(raw, lock["inputs"])
    refs = checked(stage/"references.jsonl", summary["references_sha256"])
    pages = list(zip(map(strict, raw.splitlines()), map(strict, refs.splitlines()), strict=True))
    arms, shifts = {}, {}

    def add(name, rows=None):
        report, states = summarize(pages, rows)
        original = score["scores"][name]
        counts = report["pages"]
        require(all(counts[k] == original["status"][k] for k in
                    ("pages", "invalid", "complete", "malformed", "nonstop")), "Changed page counts")
        require(all(v["pages"]["pages"] == 120 for v in report["note"].values()),
                "Unbalanced note groups")
        for reason, totals in original["reason"].items():
            require(all(v[reason]["n"] * 2 == totals["n"] for v in report["distance"].values()),
                    "Unbalanced field distances")
            for key in ("distance", "note"):
                parts = [v if key == "distance" else v["fields"] for v in report[key].values()]
                require(sum((part[reason] for part in parts), Counter()) == Counter(totals),
                        "Changed field counts")
        arms[name] = report
        return states

    add("control")
    after = study.utc(lock["created"])
    for model in study.MODELS:
        views, runtime, after, _ = study.verify(folder, model, after, lock["procedures"]["line_guard_token_check.py"])
        require(runtime == score["runtime"][model], "Changed observations or runtime")
        for prompt in study.run.prompts.CONDITIONS:
            key = model + "/" + prompt
            left, right = (add(key + "/" + d, views[prompt, d]) for d in ("free", "schema"))
            shifts[key] = transitions(left, right)
    return dict(score_sha256=SCORE, arms=arms, free_to_schema_pages=shifts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("stage", "folder", "score_file"):
        cli.add_argument(name, type=Path)
    print(canonical(evaluate(**vars(cli.parse_args()))).decode(), end="")
