"""Lock the revision B receipt comparison, verify isolated runs and report aggregate-only metrics."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import line_roles_b_prompt as prompts
import line_roles_b_set as fixture
import line_roles_metrics as metrics
import line_roles_run as run
from receipt_run import canonical, digest, require
from role_study import IMAGE, MODELS, SOFTWARE, memory, private, read, strict

DATA = "4f3f3bd22d95a3e2e2fe0a469e44e25d03acc6531dad2691be4e2b1a91a9af86"
ENCODED = "95e7c46dd54f42465b08429eebc30fe8d19706790a46c4171449fe3fd4c82c23"
LIMITS = (329, 458, 189856)
FILES = ("image", "inventory.csv", "gpu.csv", "answers.jsonl", "summary.json", "config.json")


def plan(stage, preflight):
    private(stage)
    private(preflight)
    require(fixture.prepare(stage, verify=True) == DATA, "Unexpected receipt stage")
    texts = run.blind(read(stage/"inputs/pages.jsonl"), run.PAGES)
    check = " ".join(map(str, (len(texts), run.TEXTS, ENCODED, *LIMITS))) + "\n"
    require(all(read(preflight/(m+".preflight")) == check.encode() for m in MODELS),
            "Tokenizer preflight differs")
    files = ("score.py", "line_roles_control.py", "line_roles_b_set.py", "line_roles_metrics.py",
             "line_roles_lab.sh", "role_study.py", "line_roles_study.py")
    return dict(data=DATA, pages=run.PAGES, texts=run.TEXTS, tokens=ENCODED, sources=run.sources(), rules=run.rules(),
                image=IMAGE, software=SOFTWARE, env=run.runner.ENV, snapshots=run.runner.snapshot.CHECKPOINTS,
                order=MODELS, bootstrap=metrics.BOOTSTRAP,
                procedures={name:digest(read(Path(__file__).with_name(name))) for name in files})


def split(rows, lengths, times):
    schedule = prompts.schedule()
    batch = prompts.BATCH
    require(len(rows) == len(lengths) == len(schedule) == len(times)*batch and
            all(type(t) is float and math.isfinite(t) and t > 0 for t in times) and
            all(type(n) is int and 0 < n <= 896 for n in lengths) and
            (min(lengths), max(lengths), sum(lengths)) == LIMITS, "Invalid input or batch totals")
    views = {k:[] for k in prompts.CONDITIONS}
    timing = {k:[] for k in views}
    tokens = {k:0 for k in views}
    for i, ((mode, j), row) in enumerate(zip(schedule, rows, strict=True)):
        require(j == len(views[mode]) and row.keys() == {"key", "tokens", "stopped", "text"} and
                type(row["key"]) is int and row["key"] == i and type(row["tokens"]) is int and
                1 <= row["tokens"] <= 128 and type(row["stopped"]) is bool and
                (row["stopped"] or row["tokens"] == 128) and type(row["text"]) is str,
                "Invalid output order, stop or token count")
        if i % batch == 0:
            require(all(k == mode for k, _ in schedule[i:i+batch]), "Mixed batch")
            timing[mode].append(times[i//batch])
        views[mode].append(row)
        tokens[mode] += lengths[i]
    stats = {}
    for mode, items in views.items():
        times = sorted(timing[mode])
        total = math.fsum(times)
        count = sum(r["tokens"] for r in items)
        stats[mode] = dict(batches=len(times), input_tokens=tokens[mode], output_tokens=count,
                           seconds=total, requests_per_second=len(items)/total, output_tokens_per_second=count/total,
                           p50=times[math.ceil(.5*len(times))-1], p95=times[math.ceil(.95*len(times))-1])
    return views, stats


def verify(folder, model, after):
    path = folder/model
    private(path)
    hashes = {f:digest(read(path/f)) for f in FILES}
    require({p.name for p in path.iterdir()} == set(FILES) and read(folder/(model+".hashes")) ==
            "".join(f"{h}  {k}\n" for k,h in hashes.items()).encode(), "Transfer mismatch")
    report = strict(read(path/"summary.json"))
    config = strict(read(path/"config.json"))
    keys = dict(checkpoint=model, snapshot=list(run.runner.snapshot.CHECKPOINTS[model]), inputs_sha256=run.PAGES,
                scripts=run.sources(), rules=run.rules(), environment=run.runner.ENV, software=SOFTWARE,
                prompts_sha256=run.TEXTS, input_ids_sha256=ENCODED)
    require(config.keys() == {*keys, "timestamp", "gpu", "prompt_tokens"}
            and report.keys() == {*config, "answers_sha256", "ended", "batch_seconds", "load_seconds", "warmup_seconds"}
            and all(canonical(config[k]) == canonical(v) for k,v in keys.items()) and
            all(canonical(report[k]) == canonical(v) for k,v in config.items()) and
            hashes["answers.jsonl"] == report["answers_sha256"], "Changed procedure or answers")
    end = datetime.fromisoformat(report["ended"])
    start = datetime.fromisoformat(config["timestamp"])
    require(after < start < end and all(math.isfinite(report[k]) and report[k] > 0
            for k in ("load_seconds", "warmup_seconds")), "Inconsistent run chronology")
    rows = [strict(line) for line in read(path/"answers.jsonl").splitlines()]
    views, stats = split(rows, config["prompt_tokens"], report["batch_seconds"])
    duration = math.fsum(report["batch_seconds"]) + report["load_seconds"] + report["warmup_seconds"]
    require(duration <= (end-start).total_seconds()+.1, "Unaccounted generation time")
    devices = memory(path, config["gpu"])
    require(all(device["samples"] >= duration*3 for device in devices), "Incomplete sampler")
    return views, dict(measured=stats, devices=devices, load_seconds=report["load_seconds"],
                       warmup_seconds=report["warmup_seconds"], hashes=hashes), end, config


def evaluate(stage, folder, pin):
    raw = read(folder/"lock.json")
    lock = strict(raw)
    require(digest(raw) == pin and canonical(dict(plan(stage, folder), created=lock["created"])) == raw, "Lock changed")
    after = datetime.fromisoformat(lock["created"])
    runtime, views, baseline = {}, {}, None
    for model in MODELS:
        views[model], runtime[model], after, config = verify(folder, model, after)
        require(baseline is None or all(config[k] == baseline[k] for k in ("gpu", "prompt_tokens")),
                "Changed cards or prompt lengths")
        baseline = config
    pages = fixture.build()
    scores, core = {}, {}
    scores["control"], core["control"] = metrics.summarize(pages)
    comparisons = {}
    for model in MODELS:
        for mode in prompts.CONDITIONS:
            key = model + "/" + mode
            scores[key], core[key] = metrics.summarize(pages, views[model][mode])
            comparisons[key+"_minus_control"] = metrics.paired(core["control"], core[key])
        comparisons[model+"/precise_minus_brief"] = metrics.paired(core[model+"/brief"], core[model+"/precise"])
    for mode in prompts.CONDITIONS:
        comparisons["bangla_minus_base/"+mode] = metrics.paired(core["base/"+mode], core["bangla/"+mode])
    return dict(lock=pin, data=DATA, encoded=ENCODED, runtime=runtime, scores=scores, paired=comparisons)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("seal", "score"))
    parser.add_argument("stage", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    if args.action == "seal":
        require(args.pin is None, "No pin for initial lock")
        private(args.folder.parent)
        require({p.name for p in args.folder.iterdir()} <= {m+s for m in MODELS for s in (".preflight", ".err")},
                "Use a fresh preflight directory before generation")
        body = canonical(dict(plan(args.stage, args.folder), created=datetime.now(timezone.utc).isoformat()))
        with (args.folder/"lock.json").open("xb") as f:
            f.write(body)
        print(digest(body))
    else:
        print(json.dumps(evaluate(args.stage, args.folder, args.pin), allow_nan=False, sort_keys=True))
