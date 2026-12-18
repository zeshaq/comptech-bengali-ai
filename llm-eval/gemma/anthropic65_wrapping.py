"""Explain strict failures on the closed text comparison. Offline diagnostics only."""
import argparse
import json
from pathlib import Path

import anthropic65_incident as trial
from line_roles_wrapping import diagnostic

FROZEN = "38dcaa8447d4f5270ea136627441d674e041c94cabddc943f921b2a19caaefea"
SCORE = "9005ab6d3277e923979d847ca8136a0709212568d96736f7608f3fc3f16c7a8f"
LOCAL = "6460ba1f458782d9723a2e69a0db512cf22504cdec0967977f8e41da49644a37"


def explain(pages, answers, actual):
    metrics = trial.guard.metrics
    trial.require(metrics.summarize(pages, answers)[0] == actual, "Different primary observations")
    flags, inspected = zip(*(diagnostic(row) for row in answers), strict=True)
    result, core = metrics.summarize(pages, inspected)
    trial.require(actual["status"]["invalid"] == sum(flags)+result["status"]["invalid"],
                  "Changed failure denominator")
    return dict(single_wrapper=sum(flags), summary=result), core


def compare(lab):
    raw = trial.read(lab/"scores/anthropic65.json")
    base = trial.read(lab/"scores/guard64b.json")
    trial.require(trial.digest(raw) == SCORE and trial.digest(base) == LOCAL, "Changed aggregate")
    primary, local = trial.strict(raw), trial.strict(base)
    trial.require(trial.canonical(trial.score(lab, FROZEN)) == trial.canonical(primary), "Changed primary result")
    pages = trial.requests.fixture.build()
    rows, _ = trial.verify(lab)
    outputs, results, core, paired = {}, {}, {}, {}
    for name, answers in rows.items():
        outputs[name] = trial.observed(answers)[0]
    for model in trial.guard.MODELS:
        answers = trial.read(lab/"text64b"/model/"answers.jsonl")
        trial.require(trial.digest(answers) == local["runtime"][model]["hashes"]["answers.jsonl"],
                      "Changed local reading")
        outputs[model] = [trial.strict(s) for ((prompt, mode), _), s in zip(
            trial.guard.run.schedule(), answers.splitlines(), strict=True) if (prompt,mode) == ("precise","free")]
    _, core["control"] = trial.guard.metrics.summarize(pages)
    for key, answers in outputs.items():
        results[key], core[key] = explain(pages, answers, primary["scores"][key])
    for name in rows:
        for other in ("control", *trial.guard.MODELS):
            paired[name+"_minus_"+other] = trial.guard.metrics.paired(core[other], core[name])
    return dict(primary=SCORE, frozen=FROZEN, post_hoc=results, paired=paired)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    print(json.dumps(compare(cli.parse_args().lab), allow_nan=False, sort_keys=True))
