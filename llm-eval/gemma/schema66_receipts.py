"""Preserve the original lock and one missing response while validating the complete follow-up."""
import argparse
import os
from pathlib import Path

import schema66_lock as run
from receipt_run import canonical, digest, require
from role_study import read, strict

PIN = "27061456595ec3fa27cd72d511e91c088d9f1b0071eae309119cff7eaac32b29"
INCIDENT = "15800faefa1f39c8852ad47f6647d59e120dde53bd786579dffc18a59c207188"
EVIDENCE = {
    "isolate.py":"75c0b044ed2c9cc3a260a95e5cd757d4d6e64038e5e149491c0438ac42c401f5",
    "continue.py":"d4e6f78205b1a49b95eea3f24199081cce63313d7861bfca73fca53a2197a71f",
    "remaining.py":"8f494dd1ea62ed745aeb4d0ad9c7e8b789f07d5f409d05b546651b9e7acc51c2",
    "prefix004.sha256":"f70a263e8790f2e58c6e45792318081b047818df420cac010eabee62e2947a3a",
}
MISSING = {"000-haiku":5760}


def usage(data, name):
    # The reported location is preserved verbatim in the private receipt.
    if name == "haiku" and data.get("inference_geo") == "not_available":
        return run.usage({k:v for k,v in data.items() if k != "inference_geo"})
    return run.usage(data)


def evidence(lab):
    home = lab/"schema66"
    lock = read(home/"lock.json")
    cfg = strict(lock)
    require(digest(lock) == PIN and lock == canonical(dict(run.plan(lab), created=cfg["created"])),
            "Changed protocol")
    require(digest(read(Path(__file__).with_name("CLAUDE-SCHEMA-INCIDENT.md"))) == INCIDENT
            and all(digest(read(home/k)) == v for k, v in EVIDENCE.items()), "Changed continuation")
    prefix = sorted(f"{i:03d}-{model}.{s}" for i in (0,1) for model in run.source.MODELS
                    for s in ("json","start") if (i,model,s) != (0,"haiku","json"))
    require(read(home/"prefix004.sha256") == "".join(
        f"{digest(read(home/'records'/p))}  {p}\n" for p in prefix).encode(), "Changed early observations")
    return run.prior.guard.utc(cfg["created"])


def validate(row, expected, name, stamp):
    require(type(row) is dict and set(row) == {*expected, "seconds", "timestamp", "cost_micro", "parts", "stop",
                                               "text", "usage", "reported_usage", "rate_delays"}
            and all(canonical(row[k]) == canonical(v) for k,v in expected.items())
            and type(row["reported_usage"]) is dict
            and canonical(row["usage"]) == canonical(usage(row["reported_usage"], name)),
            "Unexpected response envelope")
    charged = run.RATES[name]*(row["usage"]["input_tokens"]+5*row["usage"]["output_tokens"])
    t = run.prior.guard.utc(row["timestamp"])
    require(t > stamp and run.prior.guard.positive(row["seconds"]) and row["rate_delays"] == []
            and type(row["text"]) is str and len(row["text"]) <= 8192
            and type(row["parts"]) is int and 0 <= row["parts"] <= 32
            and (row["parts"] or not row["text"]) and row["stop"] in run.prior.study.STOPS
            and type(row["cost_micro"]) is int and row["cost_micro"] == charged, "Wrong charge or delivery")
    return t, charged


def verify(lab):
    home = lab/"schema66"
    t = evidence(lab)
    payloads = {k:v.splitlines(keepends=True) for k, v in run.source.render()[1].items()}
    hashes, items, cost, reserve = {}, {k:[] for k in run.source.MODELS}, 0, 0
    for i in range(120):
        require(run.ALREADY+cost+reserve+sum(run.RATES.values())*(run.RESERVE+5*128) <= run.CAP, "Pair limit")
        for order, name in enumerate(run.prior.slot(i)):
            key = f"{i:03d}-{name}"
            marker = key+".start"
            plan = dict(model=run.source.MODELS[name], order=order, index=i, seal=PIN,
                        request=digest(payloads[name][i]))
            raw = read(home/"records"/marker)
            require(raw == canonical(plan), "Wrong slot")
            hashes[marker] = digest(raw)
            if key in MISSING:
                require(MISSING[key] == run.RATES[name]*(run.RESERVE+5*128), "Incorrect reserve")
                reserve += MISSING[key]
                items[name].append(None)
                continue
            raw = read(home/"records"/(key+".json"))
            row = strict(raw)
            require(raw == canonical(row), "Changed record encoding")
            t, charge = validate(row, plan, name, t)
            hashes[key+".json"] = digest(raw)
            cost += charge
            items[name].append(row)
    total = run.ALREADY+cost+reserve
    require(set(hashes) == {p.name for p in (home/"records").iterdir()} and total <= run.CAP
            and not (home/"review.json").exists(), "Incomplete or unexpected responses")
    return items, dict(lock=PIN, files=hashes, incident=INCIDENT, continuation=EVIDENCE, unknown=MISSING,
                       combined_micro=total, current_micro=cost, verifier=digest(read(Path(__file__))))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lab", type=Path)
    lab = cli.parse_args().lab
    print(run.prior.study.write(lab/"schema66/frozen.json", verify(lab)[1]))
