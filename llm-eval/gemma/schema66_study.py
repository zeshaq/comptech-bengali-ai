"""Compare only identical synthetic prompts across the frozen local and standalone studies."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

import schema66_receipts as receipt
from receipt_run import require, canonical, digest
from role_study import strict, read

run = receipt.run
prior = run.prior
metrics = prior.guard.metrics
SEED, DRAWS = 6601, 5000
REASONS = ("unique", "absent", "conflict", "duplicate")


def local(lab, chosen):
    pin = prior.study.LOCAL
    full = prior.guard.evaluate(lab/"guard64b", lab/"text64b", pin)
    result = {}
    for name in prior.guard.MODELS:
        raw = read(lab/"text64b"/name/"answers.jsonl")
        require(digest(raw) == full["runtime"][name]["hashes"]["answers.jsonl"], "Changed Gemma output")
        schema = [strict(row) for ((prompt, mode), _), row in zip(
            prior.guard.run.schedule(), raw.splitlines(), strict=True) if (prompt, mode) == ("precise", "schema")]
        require(len(schema) == 240, "Missing Gemma requests")
        result[name+"/schema"] = [schema[i] for i in chosen]
    return result


def message(row):
    if row is None:
        return None
    return prior.study.translate([row])[0]


def compute(pages, selected):
    counters = {k: metrics.breakouts() for k in REASONS}
    status = Counter(dict.fromkeys(("missing","invalid","malformed","nonstop","pages","correct",
                                    "supported","supported_correct","false_pages"), 0))
    groups = defaultdict(list)
    details = []
    if selected is None:
        selected = [False]*len(pages)
    for (page, ref), row in zip(pages, selected, strict=True):
        text = page["text"]
        if row is False:
            answer = metrics.control.explain(text)[0]
        elif row is None:
            answer = None
            status["missing"] += 1
        else:
            parsed = metrics.parse(row["text"])
            status["malformed"] += int(parsed is None)
            status["nonstop"] += int(not row["stopped"])
            answer = parsed if row["stopped"] else None
        events = metrics.assess(text, ref, answer)[0]
        correct = sum(v == "correct" for v in events.values())
        full = correct == 3
        supported = "unique" in ref["reasons"].values()
        status.update(pages=1, invalid=answer is None, correct=full, supported=supported,
                      supported_correct=full and supported, false_pages=any(k.startswith("false") for k in events.values()))
        for k, value in events.items():
            counters[ref["reasons"][k]].update(("n", value))
        details.append(events)
        groups[ref["group"]].append(dict(missing=int(row is None), groups=int(full), pages=int(full), fields=correct))
    require(len(groups) == 30 and all(len(v) == 4 for v in groups.values())
            and status["pages"] == 120 and sum(v["n"] for v in counters.values()) == 360, "Unpaired source")
    cells = {}
    for key, rows in groups.items():
        cells[key] = dict(groups=int(all(r["groups"] for r in rows)), **{
            k:sum(r[k] for r in rows) for k in ("pages","fields","missing")})
    return dict(status=dict(status), correct_groups=sum(r["groups"] for r in cells.values()),
                correct_fields=sum(r["fields"] for r in cells.values()),
                reasons={k:dict(v) for k, v in counters.items()}), cells, details


def pairs(before, after, groups, sample):
    require(set(before) == set(after) == set(groups) and len(groups) == 30, "Lost a matched source")
    changes = [after[k]["groups"]-before[k]["groups"] for k in groups]
    scale = 100/len(groups)
    draws = sorted(sum(changes[j] for j in draw)*scale for draw in sample)
    return dict(n=len(changes), gained=changes.count(1), lost=changes.count(-1),
                delta_pp=scale*sum(changes), paired_95_pp=[metrics.quantile(draws,p) for p in (.025,.975)])


def events(pages, left, right):
    transitions = {k:Counter() for k in REASONS}
    for (_, ref), a, b in zip(pages, left, right, strict=True):
        for name, why in ref["reasons"].items():
            transitions[why][a[name]+"_to_"+b[name]] += 1
    return {k:dict(v) for k,v in transitions.items()}


def compare(pages, arms):
    reports, by_group, decisions = {}, {}, {}
    for name, selected in arms.items():
        reports[name], by_group[name], decisions[name] = compute(pages, selected)
    ids = sorted(by_group["control"])
    rng = Random(SEED)
    sample = [rng.choices(range(len(ids)), k=len(ids)) for _ in range(DRAWS)]
    transitions, paired = {}, {}
    for name in run.source.MODELS:
        treatment = name+"/schema"
        for other in (name+"/free", "control", "base/schema", "bangla/schema"):
            paired[treatment+"_minus_"+other] = pairs(by_group[other], by_group[treatment], ids, sample)
        transitions[name] = events(pages, decisions[name+"/free"], decisions[treatment])
    paired["sonnet/schema_minus_haiku/schema"] = pairs(by_group["haiku/schema"], by_group["sonnet/schema"],
                                                        ids, sample)
    full = [k for k in ids if all(group[k]["missing"] == 0 for group in by_group.values())]
    intact = {name:{scope:sum(group[k][scope] for k in full) for scope in ("groups","pages","fields")}
              for name,group in by_group.items()}
    return dict(primary="groups", scores=reports, paired=paired, transitions=transitions, draws=DRAWS, seed=SEED,
                intact_n=len(full), intact=intact)


def score(lab, frozen):
    raw = read(lab/"schema66/frozen.json")
    require(digest(raw) == frozen, "Unfrozen study")
    new, proof = receipt.verify(lab)
    require(raw == canonical(proof), "Response verification failed")
    ordinary, base = prior.verify(lab, prior.PLAN)
    require(canonical(base) == read(lab/"anthropic65/frozen-incident.json")
            and digest(canonical(base)) == run.PREVIOUS, "Changed ordinary comparison")
    chosen = run.source.render()[0]
    cases = run.source.original.fixture.build()
    pages = [cases[i] for i in chosen]
    arms = dict(control=None, **local(lab, chosen))
    costs = {}
    for name in new:
        arms[name+"/free"] = [message(ordinary[name][i]) for i in chosen]
        arms[name+"/schema"] = [message(row) for row in new[name]]
        costs[name] = prior.study.runtime([r for r in new[name] if r is not None])
    return dict(frozen=frozen, lock=receipt.PIN, metrics=digest(read(Path(__file__))), previous=run.PREVIOUS,
                runtime=costs, returned_micro=proof["current_micro"], reserve_micro=sum(proof["unknown"].values()),
                combined_micro=proof["combined_micro"], **compare(pages, arms))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--frozen", required=True)
    print(json.dumps(score(**vars(cli.parse_args())), allow_nan=False, sort_keys=True))
