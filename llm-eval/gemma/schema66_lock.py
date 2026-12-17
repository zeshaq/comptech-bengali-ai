"""Offline lock and response receipts for the synthetic JSON-only follow-up."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path

import anthropic65_incident as prior
import schema66_requests as source
from receipt_run import canonical, digest, require
from role_study import private, read, strict

CLIENT = "5b641047777580b8c9454dc2da85cf6c68b0d9080c489e94fcd4b402a9e4ceef"
PREVIOUS = "38dcaa8447d4f5270ea136627441d674e041c94cabddc943f921b2a19caaefea"
ALREADY = 1519063
CAP = 2500000
RESERVE = 5120
RATES = prior.study.RATES
FILES = ("CLAUDE-SCHEMA.md", "schema66_requests.py", "schema66_lock.py", "line_guard_run.py",
         "anthropic65_requests.py", "line_roles_metrics.py")


def plan(lab):
    folder = lab/"schema66"
    for p in folder, folder/"requests", folder/"records":
        private(p)
    prior_raw = read(lab/"anthropic65/frozen-incident.json")
    prev = strict(prior_raw)
    require(digest(prior_raw) == PREVIOUS and prev["reserved_micro"]+prev["returned_micro"] == ALREADY,
            "Changed prior budget")
    ids, streams = source.render()
    require(digest(read(folder/"sender.py")) == CLIENT
            and {p.name for p in (folder/"requests").iterdir()} == {k+".jsonl" for k in source.MODELS},
            "Changed sender or files")
    for k, raw in streams.items():
        require(digest(raw) == source.PINS[k] and read(folder/"requests"/(k+".jsonl")) == raw
                and max(map(len, raw.splitlines(keepends=True)))+512 <= RESERVE, "Unpinned requests")
    return dict(models=source.MODELS, version="2023-06-01", streams=source.PINS, rates=RATES, cap=CAP,
                prior=ALREADY, previous=PREVIOUS, reserve_tokens=RESERVE, client=CLIENT, indices=ids,
                scripts={p:digest(read(Path(__file__).with_name(p))) for p in FILES})


def usage(u):
    """Reconcile all providers' reported counters. Reject unrecognized or chargeable extras."""
    standard = {"input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"}
    ancillary = {"cache_creation", "inference_geo", "output_tokens_details", "server_tool_use",
                 "service_tier", "speed", "iterations"}
    require(type(u) is dict and {"input_tokens", "output_tokens"} <= u.keys() <= standard | ancillary
            and all(type(u.get(k, 0)) is int and u.get(k, 0) >= 0 for k in standard)
            and u.get("service_tier") in ("standard", None) and u.get("speed") in ("standard", None)
            and u.get("inference_geo") in ("global", None) and u.get("iterations") in (None, []),
            "Unknown usage")
    require(0 < u["input_tokens"] <= RESERVE and 0 < u["output_tokens"] <= 128
            and u.get("cache_creation_input_tokens", 0) == u.get("cache_read_input_tokens", 0) == 0,
            "Unexpected usage")
    for key, fields in (("cache_creation", {"ephemeral_1h_input_tokens", "ephemeral_5m_input_tokens"}),
                        ("server_tool_use", {"web_fetch_requests", "web_search_requests"}),
                        ("output_tokens_details", {"thinking_tokens"})):
        item = u.get(key)
        require(item is None or type(item) is dict and item.keys() <= fields
                and all(type(v) is int and v == 0 for v in item.values()), "Unsupported usage category")
    return {k:u.get(k, 0) for k in standard}


def verify(lab, pin):
    root = lab/"schema66"
    lock = read(root/"lock.json")
    cfg = strict(lock)
    require(digest(lock) == pin and lock == canonical(dict(plan(lab), created=cfg["created"])), "Wrong lock")
    stamp = prior.guard.utc(cfg["created"])
    payloads = {k:v.splitlines(keepends=True) for k, v in source.render()[1].items()}
    hashes, rows, combined = {}, {k:[] for k in source.MODELS}, ALREADY
    for ix in range(120):
        require(combined+sum(RATES.values())*(RESERVE+5*128) <= CAP, "Budget breach")
        for order, name in enumerate(prior.slot(ix)):
            stem = f"{ix:03d}-{name}"
            start = read(root/"records"/(stem+".start"))
            raw = read(root/"records"/(stem+".json"))
            expected = dict(model=source.MODELS[name], order=order, index=ix, seal=pin,
                            request=digest(payloads[name][ix]))
            row = strict(raw)
            require(start == canonical(expected) and raw == canonical(row) and not row["rate_delays"]
                    and row["usage"] == usage(row["reported_usage"]), "Changed attempt or usage")
            reduced = {k:v for k, v in row.items() if k != "reported_usage"}
            charge = RATES[name]*(row["usage"]["input_tokens"]+5*row["usage"]["output_tokens"])
            t = prior.guard.utc(row["timestamp"])
            require(set(reduced) == {*expected, "seconds", "timestamp", "cost_micro", "parts", "stop",
                                     "text", "usage", "rate_delays"}
                    and all(canonical(row[k]) == canonical(v) for k,v in expected.items())
                    and t > stamp and prior.guard.positive(row["seconds"]) and row["rate_delays"] == []
                    and type(row["text"]) is str and len(row["text"]) <= 8192
                    and type(row["parts"]) is int and 0 <= row["parts"] <= 32
                    and (row["parts"] or not row["text"]) and row["stop"] in prior.study.STOPS
                    and type(row["cost_micro"]) is int and row["cost_micro"] == charge,
                    "Changed response, usage or timing")
            stamp = t
            hashes[stem+".start"], hashes[stem+".json"] = digest(start), digest(raw)
            combined += charge
            rows[name].append(reduced)
    require(set(hashes) == {p.name for p in (root/"records").iterdir()} and combined <= CAP,
            "Unexpected records or cost")
    return rows, dict(seal=pin, files=hashes, combined_micro=combined, current_micro=combined-ALREADY)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("seal", "freeze"))
    cli.add_argument("lab", type=Path)
    cli.add_argument("--pin")
    args = cli.parse_args()
    root = args.lab/"schema66"
    if args.action == "seal":
        require(not args.pin and not any((root/"records").iterdir()), "Previously started")
        print(prior.study.write(root/"lock.json", dict(plan(args.lab), created=datetime.now(timezone.utc).isoformat())))
    else:
        require(args.pin, "Missing run lock")
        print(prior.study.write(root/"frozen.json", verify(args.lab, args.pin)[1]))
