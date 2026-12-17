"""Bind sources before generation. Score all free and constrained outputs under the same acceptance rules."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import json
import math
import os
from pathlib import Path

import line_guard_run as run
import line_guard_b_set as fixture
import line_roles_metrics as metrics
from line_roles_study import FILES
from receipt_run import canonical, digest, require
from role_study import IMAGE, MODELS, SOFTWARE, memory, private, read, strict

DATA = "3166bbdaacffe7bd3d4370c09abe83e4d6fd73138c2a75ed37cf87d1df2fbeb1"
ENCODED = "1fc702632d50ebd101b529d6b4f5793c4dccc668f04c19c155233ea80c7a8fc5"
LIMITS = (348, 478, 394824)


def plan(stage, folder):
    private(stage)
    private(folder)
    require(fixture.prepare(stage, verify=True) == DATA, "Different reference stage")
    stream = run.blind(read(stage/"inputs/pages.jsonl"), run.PAGES)
    check = " ".join(map(str, (len(stream), run.TEXTS, ENCODED, *LIMITS))) + "\n"
    require(all(read(folder/(m+".preflight")) == check.encode() for m in MODELS), "Prompt token drift")
    files = ("score.py", "line_guard_b_set.py", "line_guard_study.py", "line_guard_lab.sh",
             "line_guard_token_check.py", "line_roles_study.py", "role_study.py", "LINE-GUARD.md",
             "LINE-GUARD-RUN.md", "LINE-GUARD-B.md", *fixture.PINS)
    return dict(data=DATA, inputs=run.PAGES, paired_prompts=run.ORIGINAL, stream=run.TEXTS,
                tokens=ENCODED, sources=run.sources(), rules=run.rules(), snapshots=run.runner.snapshot.CHECKPOINTS,
                env=run.runner.ENV, image=IMAGE, software=SOFTWARE, bootstrap=metrics.BOOTSTRAP,
                models=MODELS, files=FILES, procedures={k:digest(read(Path(__file__).with_name(k))) for k in files})


def utc(stamp):
    require(type(stamp) is str, "Missing stamp")
    result = datetime.fromisoformat(stamp)
    require(result.utcoffset() == timedelta(0), "Expect UTC")
    return result


def positive(v):
    return type(v) is float and 0 < v < math.inf


def validate(row, key):
    require(type(row) is dict and row.keys() == {"key", "tokens", "stopped", "text", "ids"} and
            type(row["key"]) is int and row["key"] == key and type(row["text"]) is str and
            type(row["stopped"]) is bool and type(row["tokens"]) is int, "Invalid row or sequence")
    ids = row["ids"]
    eos = run.runner.inference.EOS
    require(type(ids) is list and 1 <= row["tokens"] == len(ids) <= 128
            and all(type(i) is int and i >= 0 for i in ids) and not set(eos).intersection(ids[:-1])
            and (ids[-1] in eos) == row["stopped"] and (row["stopped"] or len(ids) == 128),
            "Inconsistent token path")


def split(rows, lengths, times):
    plan, size = run.schedule(), run.prompts.BATCH
    require(type(lengths) is list and type(times) is list
            and len(rows) == len(lengths) == len(plan) == len(times)*size == 960
            and all(positive(t) for t in times) and all(type(v) is int and 1 <= v <= 896 for v in lengths)
            and (min(lengths), max(lengths), sum(lengths)) == LIMITS, "Unexpected panel or timing")
    views = {mode: [] for mode in run.MODES}
    timing = defaultdict(list)
    inputs = {}
    for i, ((mode, index), row, n) in enumerate(zip(plan, rows, lengths, strict=True)):
        validate(row, i)
        require(index == len(views[mode]) and inputs.setdefault((mode[0], index), n) == n,
                "Unpaired page order or token count")
        if i % size == 0:
            require(all(m == mode for m, _ in plan[i:i+size]), "Mixed batch")
            timing[mode].append(times[i//size])
        views[mode].append(row)
    stats = {}
    for mode, records in views.items():
        seconds = sorted(timing[mode])
        require(len(seconds) == 60 and len(records) == 240, "Unbalanced condition")
        spent = math.fsum(seconds)
        output = sum(row["tokens"] for row in records)
        stats["/".join(mode)] = dict(batches=len(seconds), seconds=spent,
            input_tokens=sum(inputs[mode[0], i] for i in range(240)), output_tokens=output,
            requests_per_second=len(records)/spent, output_tokens_per_second=output/spent,
            p50=seconds[math.ceil(.5*len(seconds))-1], p95=seconds[math.ceil(.95*len(seconds))-1])
    return views, stats


def verify(folder, model, after, audit):
    path = folder/model
    private(path)
    hashes = {name:digest(read(path/name)) for name in FILES}
    require({p.name for p in path.iterdir()} == set(FILES) and read(folder/(model+".hashes")) ==
            "".join(f"{h}  {k}\n" for k, h in hashes.items()).encode(), "Transfer mismatch")
    expected = dict(rows=960, prompts=ENCODED, answers=hashes["answers.jsonl"], source=audit)
    require(read(folder/(model+".replay")) == canonical(expected), "Missing or mismatched decoding replay")
    report = strict(read(path/"summary.json"))
    config = strict(read(path/"config.json"))
    fixed = dict(checkpoint=model, snapshot=run.runner.snapshot.CHECKPOINTS[model], inputs_sha256=run.PAGES,
                 scripts=run.sources(), rules=run.rules(), environment=run.runner.ENV, software=SOFTWARE,
                 prompts_sha256=run.TEXTS, input_ids_sha256=ENCODED)
    require(config.keys() == {*fixed, "timestamp", "gpu", "prompt_tokens"}
            and report.keys() == {*config, "answers_sha256", "ended", "batch_seconds", "load_seconds", "warmup"}
            and all(canonical(config[k]) == canonical(v) for k, v in fixed.items()) and
            all(canonical(report[k]) == canonical(v) for k, v in config.items()) and
            hashes["answers.jsonl"] == report["answers_sha256"], "Different responses or experiment")
    start, end, warm = utc(config["timestamp"]), utc(report["ended"]), report["warmup"]
    require(after < start < end and positive(report["load_seconds"]) and type(warm) is dict
            and warm.keys() == set(run.DECODERS) and all(map(positive, warm.values())), "Invalid clock or warmup")
    rows = [strict(line) for line in read(path/"answers.jsonl").splitlines()]
    views, stats = split(rows, config["prompt_tokens"], report["batch_seconds"])
    duration = math.fsum(report["batch_seconds"]) + report["load_seconds"] + math.fsum(warm.values())
    require(duration <= (end-start).total_seconds()+.1, "Unaccounted time")
    devices = memory(path, config["gpu"])
    require(all(d["samples"] >= duration*3 for d in devices), "Incomplete sampler")
    return views, dict(measured=stats, devices=devices, load_seconds=report["load_seconds"], warmup=warm,
                       hashes=hashes), end, config


def decisions(pages, free, constrained):
    """Preserve malformed outputs as their own state when measuring false fills."""
    counts = defaultdict(Counter)
    for (page, ref), left, right in zip(pages, free, constrained, strict=True):
        answers = [metrics.parse(row["text"]) if row["stopped"] else None for row in (left, right)]
        states = [metrics.assess(page["text"], ref, answer)[0] for answer in answers]
        for field in run.prompts.FIELDS:
            counts[ref["reasons"][field]][states[0][field]+"_to_"+states[1][field]] += 1
    return {k: dict(v) for k, v in counts.items()}


def evaluate(stage, folder, pin):
    raw = read(folder/"lock.json")
    lock = strict(raw)
    require(digest(raw) == pin and canonical(dict(plan(stage, folder), created=lock["created"])) == raw,
            "Lock changed")
    after = utc(lock["created"])
    runtime, views, baseline = {}, {}, None
    for model in MODELS:
        views[model], runtime[model], after, config = verify(
            folder, model, after, lock["procedures"]["line_guard_token_check.py"])
        require(baseline is None or all(config[k] == baseline[k] for k in ("gpu", "prompt_tokens")),
                "Different cards or prompts")
        baseline = config
    pages = fixture.build()
    scores, core, comparisons, transitions = {}, {}, {}, {}
    scores["control"], core["control"] = metrics.summarize(pages)
    for model in MODELS:
        for mode in run.MODES:
            key = "/".join((model, *mode))
            scores[key], core[key] = metrics.summarize(pages, views[model][mode])
            comparisons[key+"_minus_control"] = metrics.paired(core["control"], core[key])
        for prompt in run.prompts.CONDITIONS:
            key = model+"/"+prompt
            comparisons[key+"/schema_minus_free"] = metrics.paired(core[key+"/free"], core[key+"/schema"])
            transitions[key] = decisions(pages, *(views[model][prompt, d] for d in run.DECODERS))
    return dict(lock=pin, data=DATA, encoded=ENCODED, runtime=runtime, scores=scores,
                paired=comparisons, transitions=transitions)


def seal(stage, folder):
    private(folder.parent)
    require({p.name for p in folder.iterdir()} <= {m+s for m in MODELS for s in (".preflight", ".err")},
            "Use a fresh folder")
    contents = canonical(dict(plan(stage, folder), created=datetime.now(timezone.utc).isoformat()))
    with (folder/"lock.json").open("xb") as f:
        f.write(contents)
    return digest(contents)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("seal", "score"))
    cli.add_argument("stage", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--pin")
    args = cli.parse_args()
    require((args.action == "seal") == (args.pin is None), "Provide the pre-run digest only when scoring")
    if args.action == "seal":
        print(seal(args.stage, args.folder))
    else:
        print(json.dumps(evaluate(args.stage, args.folder, args.pin), allow_nan=False, sort_keys=True))
