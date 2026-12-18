"""Authenticate isolated synthetic text records and compare ordinary generation. No network calls."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import anthropic65_requests as requests
import line_guard_study as guard
from receipt_run import canonical, digest, require
from role_study import private, read, strict

LOCAL = "83c59062afe07044a347760f67268490bd36874d8342ad4471c2329c7095842b"
CLIENT = "44dde39f0f7f406817c34b8e902216818cde29fe63467a5e10cdea11ebc4fbd8"
PREFLIGHT = "f7ac1c7a87d85ac1c02481f30733df074ff738b637277d09b96ad31875c6cf54"
CAP = 2_500_000
RATES = {"haiku": 1, "sonnet": 3}
USAGE = {"input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"}
STOPS = {"end_turn", "max_tokens", "stop_sequence", "refusal", "pause_turn", "model_context_window_exceeded"}


def write(path, obj):
    raw = canonical(obj)
    with path.open("xb") as f:
        f.write(raw)
    return digest(raw)


def plan(lab):
    home = lab/"anthropic65"
    for folder in (home, home/"requests", home/"records"):
        private(folder)
    local = read(lab/"text64b/lock.json")
    require(digest(local) == LOCAL and canonical(dict(guard.plan(lab/"guard64b", lab/"text64b"),
            created=strict(local)["created"])) == local, "Different local procedure")
    streams = requests.render()
    require({f.name for f in (home/"requests").iterdir()} == {k+".jsonl" for k in requests.MODELS}
            and all(read(home/"requests"/(k+".jsonl")) == data for k, data in streams.items()),
            "Unplanned requests")
    counts = read(home/"preflight.json")
    require(digest(counts) == PREFLIGHT and digest(read(home/"client.py")) == CLIENT, "Changed operator stage")
    for k, rec in strict(counts).items():
        rows = streams[k].splitlines(keepends=True)
        longest = max(rows, key=len)
        require(rec["input_tokens"] == 1206 and rec["request_sha256"] == digest(longest)
                and rows[rec["index"]] == longest, "Count check mismatch")
    files = ("ANTHROPIC65.md", "anthropic65_requests.py", "anthropic65_study.py")
    return dict(models=requests.MODELS, version="2023-06-01", max_tokens=128, cap_micro=CAP, rates=RATES,
                prompts=requests.PROMPTS, requests=requests.PINS, local_lock=LOCAL, client=CLIENT, preflight=PREFLIGHT,
                sources={k:digest(read(Path(__file__).with_name(k))) for k in files})


def validate(row, expected, previous):
    require(type(row) is dict and row.keys() == {*expected, "timestamp", "rate_delays", "seconds",
            "cost_micro", "parts", "stop", "text", "usage"}
            and all(canonical(row[k]) == canonical(v) for k, v in expected.items()), "Unexpected response identity")
    usage = row["usage"]
    require(type(usage) is dict and usage.keys() == USAGE
            and all(type(v) is int and v >= 0 for v in usage.values())
            and usage["cache_read_input_tokens"] == usage["cache_creation_input_tokens"] == 0
            and 0 < usage["input_tokens"] <= 4100 and 0 < usage["output_tokens"] <= 128, "Unexpected usage")
    name, = (k for k, v in requests.MODELS.items() if v == row["model"])
    charge = RATES[name]*(usage["input_tokens"] + 5*usage["output_tokens"])
    require(type(row["cost_micro"]) is int and charge == row["cost_micro"]
            and type(row["stop"]) is str and row["stop"] in STOPS
            and type(row["parts"]) is int and row["parts"] >= 0 and type(row["text"]) is str
            and len(row["text"]) <= 8192 and (row["parts"] or not row["text"]), "Unverified answer")
    pause = row["rate_delays"]
    stamp = guard.utc(row["timestamp"])
    require(stamp > previous and guard.positive(row["seconds"]) and type(pause) is list and len(pause) <= 2
            and all(type(delay) is int and 15*(i+1) <= delay <= 121 for i, delay in enumerate(pause)),
            "Invalid clock or retry evidence")
    return name, charge, stamp


def verify(lab, pin):
    home = lab/"anthropic65"
    seal = read(home/"seal.json")
    lock = strict(seal)
    require(digest(seal) == pin and canonical(dict(plan(lab), created=lock["created"])) == seal,
            "Lock mismatch")
    previous = guard.utc(lock["created"])
    payloads = {k:v.splitlines(keepends=True) for k, v in requests.render().items()}
    rows = {k:[] for k in requests.MODELS}
    roster, hashes, total = set(), {}, 0
    for i in range(240):
        reserve = sum(RATES[k]*(max(4100, len(data[i])+512)+5*128) for k, data in payloads.items())
        require(total+reserve <= CAP, "Exceeded planned reserve")
        for order, name in enumerate(("sonnet", "haiku") if i % 2 else ("haiku", "sonnet")):
            stem = home/"records"/f"{i:03d}-{name}"
            start = stem.with_suffix(".start")
            response = stem.with_suffix(".json")
            roster.update((start.name, response.name))
            expected = dict(model=requests.MODELS[name], index=i, order=order, request=digest(payloads[name][i]),
                            seal=pin)
            require(read(start) == canonical(expected), "Missing request marker")
            raw = read(response)
            row = strict(raw)
            require(canonical(row) == raw, "Noncanonical record")
            key, charge, previous = validate(row, expected, previous)
            total += charge
            hashes[response.name] = digest(raw)
            rows[key].append(row)
    require({p.name for p in (home/"records").iterdir()} == roster and total <= CAP, "Incomplete or extra records")
    return rows, dict(seal=pin, records=hashes, cost_micro=total)


def translate(rows):
    return [dict(key=r["index"], stopped=r["stop"] == "end_turn" and r["parts"] == 1,
                 text=r["text"], tokens=r["usage"]["output_tokens"]) for r in rows]


def runtime(rows):
    seconds = sorted(row["seconds"] for row in rows)
    return dict(seconds=math.fsum(seconds), p50=seconds[math.ceil(.5*len(rows))-1],
                p95=seconds[math.ceil(.95*len(rows))-1], requests=len(rows),
                stops=dict(Counter(row["stop"] for row in rows)), parts=dict(Counter(row["parts"] for row in rows)),
                usage={k:sum(r["usage"][k] for r in rows) for k in sorted(USAGE)},
                rate_limit_declines=sum(len(r["rate_delays"]) for r in rows),
                delays=sum(sum(r["rate_delays"]) for r in rows), cost_micro=sum(r["cost_micro"] for r in rows))


def evaluate(lab, pin, frozen):
    rows, evidence = verify(lab, pin)
    final = read(lab/"anthropic65/frozen.json")
    require(digest(final) == frozen and final == canonical(evidence), "Unconfirmed response set")
    external = {name:translate(items) for name, items in rows.items()}
    offline = guard.evaluate(lab/"guard64b", lab/"text64b", LOCAL)
    pages = requests.fixture.build()
    records, core, scores, pairs = {}, {}, {}, {}
    scores["control"], core["control"] = guard.metrics.summarize(pages)
    for model in guard.MODELS:
        replies = read(lab/"text64b"/model/"answers.jsonl")
        require(digest(replies) == offline["runtime"][model]["hashes"]["answers.jsonl"], "Changed local answer")
        records[model] = [strict(r) for ((p, d), _), r in zip(guard.run.schedule(), replies.splitlines(), strict=True)
                          if (p, d) == ("precise", "free")]
        scores[model], core[model] = guard.metrics.summarize(pages, records[model])
        require(scores[model] == offline["scores"][model+"/precise/free"], "Different local decision")
    for name, outputs in external.items():
        scores[name], core[name] = guard.metrics.summarize(pages, outputs)
        for baseline in ("control", *guard.MODELS):
            pairs[name+"_minus_"+baseline] = guard.metrics.paired(core[baseline], core[name])
    pairs["sonnet_minus_haiku"] = guard.metrics.paired(core["haiku"], core["sonnet"])
    return dict(lock=pin, frozen=frozen, local=LOCAL, runtime={k:runtime(v) for k, v in rows.items()},
                total_micro=evidence["cost_micro"], scores=scores, paired=pairs)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("seal", "freeze", "score"))
    cli.add_argument("lab", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--frozen")
    args = cli.parse_args()
    home = args.lab/"anthropic65"
    if args.action == "seal":
        require(not args.pin and not args.frozen and not any((home/"records").iterdir()), "Already started")
        print(write(home/"seal.json", dict(plan(args.lab), created=datetime.now(timezone.utc).isoformat())))
    elif args.action == "freeze":
        require(args.pin and not args.frozen, "Expected pre-run pin")
        print(write(home/"frozen.json", verify(args.lab, args.pin)[1]))
    else:
        require(args.pin and args.frozen, "Expected pre-run and final record pins")
        print(json.dumps(evaluate(args.lab, args.pin, args.frozen), sort_keys=True, allow_nan=False))
