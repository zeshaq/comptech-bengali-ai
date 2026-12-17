"""Offline incident accounting. Never post, retry or inspect an unsealed answer for scoring."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import anthropic65_study as study
from anthropic65_study import guard, requests, read, strict, require, canonical, digest

PLAN = "1bdb33cb30ef85216a9a18fb50b35be6c8553feef851b94d070ac74310624822"
PROTOCOL = "2610aecaa8ed73f002350579c3a4dd6893c598aeea6ce1992a660d8b36252766"
ATTEMPTS = (
    (274, "136-sonnet", "prefix273.sha256", "e9d80ffc258de0734c16c8bf244f8eee478e3d0bd81100494fe0abee4c121aaf",
     "suffix.py", "191c639f930b35fbebea2e1335e7db007ad3b8845e4a8be4d13cc51ad4a19814"),
    (278, "138-sonnet", "prefix276.sha256", "015bbc5bbcb934e3d8c731c7bfda9127602f48896d0c33c828011bfe9cd7edf4",
     "tail.py", "4b52941051d0c3ea355d4504e34ef7a55eb7a1dd752b8789ad1427994f253267"),
    (380, None, "prefix378.sha256", "8290cf8ffb4c4de32738857f2302a4d94190f75857e73b4a61b1de30bf6b7283",
     "last.py", "19a2eaa08ccd2dc1c9f83b0b7111094a30e5b3f003ae5e0273218d072046b6db"),
)
MISSING = {event[1] for event in ATTEMPTS if event[1] is not None}


def slot(i):
    return ("sonnet", "haiku") if i % 2 else ("haiku", "sonnet")


def roster(n):
    names = [f"{i:03d}-{key}" for i in range(240) for key in slot(i)][:n]
    return {name+suffix for name in names for suffix in (".start", ".json")
            if suffix == ".start" or name not in MISSING}


def authenticate(lab):
    home = lab/"anthropic65"
    raw = read(home/"seal.json")
    lock = strict(raw)
    require(digest(raw) == PLAN and canonical(dict(study.plan(lab), created=lock["created"])) == raw,
            "Unrecognized comparison")
    require(digest(read(Path(__file__).with_name("ANTHROPIC65-INCIDENT.md"))) == PROTOCOL,
            "Unrecognized incident rule")
    for n, name, inventory, pin, code, sha in ATTEMPTS:
        data = read(home/inventory)
        require(digest(data) == pin and digest(read(home/code)) == sha, "Unrecognized incident")
        prefix = roster(n)
        if name is not None:
            require(name+".start" in prefix and name+".json" not in prefix, "Wrong missing request")
        expected = "".join(f"{digest(read(home/'records'/p))}  {p}\n" for p in sorted(prefix)).encode()
        require(data == expected, "Changed pre-interruption record")
    return guard.utc(lock["created"])


def verify(lab):
    path = lab/"anthropic65"/"records"
    previous = authenticate(lab)
    require({p.name for p in path.iterdir()} == roster(480), "Incomplete or extra records")
    payloads = {k:v.splitlines(keepends=True) for k, v in requests.render().items()}
    rows, hashes, missing = {k:[] for k in requests.MODELS}, {}, {}
    cost = reserved = 0
    for i in range(240):
        budgets = {k:study.RATES[k]*(max(4100, len(data[i])+512)+5*128) for k, data in payloads.items()}
        require(cost+reserved+sum(budgets.values()) <= study.CAP, "Insufficient pair reserve")
        for order, name in enumerate(slot(i)):
            key = f"{i:03d}-{name}"
            start, response = key+".start", key+".json"
            plan = dict(model=requests.MODELS[name], index=i, order=order,
                        request=digest(payloads[name][i]), seal=PLAN)
            raw = read(path/start)
            require(raw == canonical(plan), "Unconfirmed start")
            hashes[start] = digest(raw)
            if key in MISSING:
                missing[key] = budgets[name]
                reserved += budgets[name]
                rows[name].append(None)
                continue
            raw = read(path/response)
            row = strict(raw)
            model, charge, previous = study.validate(row, plan, previous)
            require(canonical(row) == raw and model == name and charge <= budgets[name], "Changed response")
            hashes[response] = digest(raw)
            cost += charge
            rows[name].append(row)
    require(cost+reserved <= study.CAP and set(missing) == MISSING, "Invalid final budget")
    return rows, dict(lock=PLAN, protocol=PROTOCOL, verifier=digest(read(Path(__file__))), events=ATTEMPTS,
                      files=hashes, returned_micro=cost, reserved_micro=reserved, missing=missing)


def observed(replies):
    """The sentinel fails every check and is never counted as a model response or usage."""
    actual = [r for r in replies if r is not None]
    runtime = study.runtime(actual)
    runtime["unconfirmed"] = len(replies)-len(actual)
    runtime["segments"] = {f"{a}-{b-1}":study.runtime([r for r in replies[a:b] if r is not None])
                           for a, b in ((0, 139), (139, 240))}
    return [study.translate([r])[0] if r is not None else dict(key=i, stopped=False, text="", tokens=None)
            for i, r in enumerate(replies)], runtime


def sensitivity(core, pages, missing):
    # Bound group completion using only flags for received pages of that group.
    slots = guard.metrics.SLOTS
    affected = {(ref["group"], slots.index((ref["state"], ref["order"])))
                for i, (_, ref) in enumerate(pages) if i in missing}
    require(len(affected) == len(missing), "Lost group assignment")
    groups = {name for name, _ in affected}
    high = sum(all(ok or (name, i) in affected for i, ok in enumerate(r["pages"]))
               for name, r in core["sonnet"].items())
    kept = sorted(set(core["control"])-groups)
    controls = {}
    for name, arm in core.items():
        controls[name] = {}
        for unit in ("groups", "pages", "fields"):
            counts = Counter((int(arm[k][unit][j]), int(y)) for k in kept
                             for j, y in enumerate(core["sonnet"][k][unit]))
            controls[name][unit] = dict(n=sum(counts.values()), correct=counts[1, 1]+counts[1, 0],
                                        gained_by_sonnet=counts[0, 1], lost_by_sonnet=counts[1, 0])
    return dict(sonnet_best_groups=high, affected_groups=len(groups), intact_groups=len(kept), intact=controls)


def score(lab, pin):
    rows, receipt = verify(lab)
    frozen = read(lab/"anthropic65/frozen-incident.json")
    require(digest(frozen) == pin and canonical(receipt) == frozen, "Unsealed records")
    offline = guard.evaluate(lab/"guard64b", lab/"text64b", study.LOCAL)
    pages = requests.fixture.build()
    scores, core, pair, runtime = {}, {}, {}, {}
    scores["control"], core["control"] = guard.metrics.summarize(pages)
    for name in guard.MODELS:
        answers = read(lab/"text64b"/name/"answers.jsonl")
        require(digest(answers) == offline["runtime"][name]["hashes"]["answers.jsonl"], "Changed local evidence")
        selected = [strict(row) for ((prompt, mode), _), row in zip(guard.run.schedule(),
                    answers.splitlines(), strict=True) if (prompt, mode) == ("precise", "free")]
        scores[name], core[name] = guard.metrics.summarize(pages, selected)
        require(scores[name] == offline["scores"][name+"/precise/free"], "Different local endpoint")
    for name, replies in rows.items():
        answers, runtime[name] = observed(replies)
        scores[name], core[name] = guard.metrics.summarize(pages, answers)
        runtime[name]["returned_only"] = {
            k:scores[name]["status"][k]-runtime[name]["unconfirmed"] for k in ("invalid", "malformed", "nonstop")}
        for other in ("control", *guard.MODELS):
            pair[name+"_minus_"+other] = guard.metrics.paired(core[other], core[name])
    pair["sonnet_minus_haiku"] = guard.metrics.paired(core["haiku"], core["sonnet"])
    missing = {i for i, row in enumerate(rows["sonnet"]) if row is None}
    require(len(missing) == len(MISSING) and not runtime["haiku"]["unconfirmed"], "Unplanned missingness")
    return dict(lock=PLAN, frozen=pin, local=study.LOCAL, runtime=runtime, returned_micro=receipt["returned_micro"],
                missing=receipt["missing"], scores=scores, paired=pair, bounds=sensitivity(core, pages, missing))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("freeze", "score"))
    cli.add_argument("lab", type=Path)
    cli.add_argument("--frozen")
    args = cli.parse_args()
    if args.action == "freeze":
        require(not args.frozen, "Use a fresh destination")
        print(study.write(args.lab/"anthropic65/frozen-incident.json", verify(args.lab)[1]))
    else:
        require(args.frozen, "Specify the frozen evidence pin")
        print(json.dumps(score(args.lab, args.frozen), sort_keys=True, allow_nan=False))
