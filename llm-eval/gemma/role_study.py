"""Seal a text-only receipt benchmark, then verify and score both offline runs on the workstation."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import field_check
import role_metrics as metrics
import role_pairs as fixture
import role_prompts as prompts
import role_review
import role_run as run
from receipt_run import canonical, digest, require
import score

DATA = "f18f9351f5a12c8278ff8509faf40487eae63bdcb349d1c914e5cc00815c8be8"
INPUTS = "a369332458c2a76fa82d93336ba70c2a1ea2b149910dc4836a36cc3b2a8a5470"
TEXTS = "497e4f2b63ae904fef23e96d12c49284e41f457c2ba87e86e86ed153dd53a900"
ENCODED = "758b9727886f7dc5f59c37ab59c2939f72d33c932ce98f8bf3146b9645f020ce"
IMAGE = "vllm/vllm-openai@sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff"
SOFTWARE = dict(cuda="13.2", tokenizers="0.23.3", torch="2.14.0+cu132", transformers="5.25.1",
                vllm="0.35.0", **{"compressed-tensors": "0.20.1"})
MODELS = ("base", "bangla")


def private(folder):
    require(folder.is_dir() and not folder.is_symlink() and folder.stat().st_uid == os.getuid()
            and not folder.stat().st_mode & 0o077
            and not any((p / ".git").exists() for p in (folder.resolve(), *folder.resolve().parents)),
            "Use owner-only directories outside Git")


def read(path):
    require(path.is_file() and not path.is_symlink(), "Expected regular private file")
    return path.read_bytes()


def strict(raw):
    return json.loads(raw, object_pairs_hook=score.unique_object, parse_constant=score.reject_constant)


def plan(stage):
    private(stage)
    require(fixture.prepare(stage, verify=True) == DATA, "Unexpected reference data")
    stream = run.blind(read(stage / "inputs/manifest.jsonl"), INPUTS)
    require(digest(canonical(stream)) == TEXTS, "Prompt identity mismatch")
    files = [Path(mod.__file__) for mod in (metrics, score, field_check, role_review, fixture)]
    files.extend((Path(__file__), Path(__file__).with_name("role_lab.sh")))
    return dict(data=DATA, inputs=INPUTS, prompts=TEXTS, tokens=ENCODED, sources=run.sources(), rules=run.rules(),
                image=IMAGE, software=SOFTWARE, env=run.runner.ENV, snapshots=run.runner.snapshot.CHECKPOINTS,
                order=MODELS, scorer={p.name: digest(read(p)) for p in files})


def memory(path, devices):
    require(read(path / "image").decode().strip() == IMAGE, "Unexpected image")
    rows = list(csv.reader(read(path / "inventory.csv").decode().splitlines(), skipinitialspace=True))[1:]
    inventory = {gpu.removeprefix("GPU-"): (name, driver, int(total.split()[0]), int(free.split()[0]))
                 for gpu, name, driver, total, free in rows}
    require(len(rows) == 2 == len(set(devices)) and inventory.keys() == set(devices) and
            all(name == "NVIDIA L40S" and total >= free >= 43000 for name, _, total, free in inventory.values()),
            "Unexpected device, occupancy or hardware")
    series = {dev: [] for dev in devices}
    for _, gpu, used, free, util, power in csv.reader(read(path / "gpu.csv").decode().splitlines(),
                                                      skipinitialspace=True):
        dev = gpu.removeprefix("GPU-")
        require(dev in series and 0 <= int(util) <= 100 and math.isfinite(float(power)) and float(power) >= 0 and
                int(used) >= 0 and int(free) >= 0 and int(used)+int(free) <= inventory[dev][2],
                "Invalid external GPU sample")
        series[dev].append((int(used), int(free), int(util), float(power)))
    require(all(len(v) >= 2 for v in series.values()), "Missing memory samples")
    return [dict(driver=inventory[k][1], samples=len(v), peak_used_mib=max(row[0] for row in v),
                 minimum_free_mib=min(row[1] for row in v), initial_free_mib=inventory[k][3],
                 peak_power_w=max(row[3] for row in v)) for k, v in series.items()]


def split(rows, lengths, times):
    slots = prompts.schedule()
    require(len(rows) == len(lengths) == len(slots) == len(times)*prompts.BATCH and
            all(type(t) is float and math.isfinite(t) and t > 0 for t in times) and
            all(type(n) is int and 0 < n <= 896 for n in lengths) and
            (min(lengths), max(lengths), sum(lengths)) == (181, 440, 255622), "Invalid batch totals")
    views, stats = {}, {}
    for mode in prompts.CONDITIONS:
        idx = [i for i, (kind, _) in enumerate(slots) if kind == mode]
        require([slots[i][1] for i in idx] == list(range(prompts.N)), "Unmatched schedule")
        group = []
        for i in idx:
            row = rows[i]
            require(row.keys() == {"key", "tokens", "stopped", "text"} and type(row["key"]) is int and
                    row["key"] == i and type(row["tokens"]) is int and 1 <= row["tokens"] <= 128 and
                    type(row["stopped"]) is bool and (row["stopped"] or row["tokens"] == 128)
                    and type(row["text"]) is str, "Invalid generated row")
            group.append(row)
        t = sorted(times[i//prompts.BATCH] for i in idx if i % prompts.BATCH == 0)
        total = math.fsum(t)
        views[mode] = group
        stats[mode] = dict(batches=len(t), input_tokens=sum(lengths[i] for i in idx),
                           output_tokens=sum(r["tokens"] for r in group), seconds=total,
                           requests_per_second=len(idx)/total, p50=t[math.ceil(.5*len(t))-1],
                           p95=t[math.ceil(.95*len(t))-1])
    return views, stats


def verify(path, model, after):
    private(path)
    raw = read(path / "summary.json")
    report = strict(raw)
    config = strict(read(path / "config.json"))
    keys = dict(checkpoint=model, snapshot=list(run.runner.snapshot.CHECKPOINTS[model]), inputs_sha256=INPUTS,
                scripts=run.sources(), rules=run.rules(), environment=run.runner.ENV, software=SOFTWARE,
                prompts_sha256=TEXTS, input_ids_sha256=ENCODED)
    require(config.keys() == {*keys, "timestamp", "gpu", "prompt_tokens"}
            and report.keys() == {*config, "answers_sha256", "ended", "batch_seconds", "load_seconds", "warmup_seconds"}
            and all(canonical(config[k]) == canonical(v) for k, v in keys.items()) and
            all(canonical(report[k]) == canonical(v) for k, v in config.items()), "Unreviewed run")
    end = datetime.fromisoformat(report["ended"])
    start = datetime.fromisoformat(config["timestamp"])
    require(after < start < end and all(math.isfinite(report[k]) and report[k] > 0
            for k in ("load_seconds", "warmup_seconds")), "Inconsistent run chronology")
    outputs = read(path / "answers.jsonl")
    require(digest(outputs) == report["answers_sha256"], "Output hash mismatch")
    rows = [strict(line) for line in outputs.splitlines()]
    views, stats = split(rows, config["prompt_tokens"], report["batch_seconds"])
    require(math.fsum(report["batch_seconds"]) + report["load_seconds"] + report["warmup_seconds"]
            <= (end-start).total_seconds()+.1, "Unaccounted generation time")
    return views, dict(measured=stats, devices=memory(path, config["gpu"]), load_seconds=report["load_seconds"],
                       warmup_seconds=report["warmup_seconds"], summary_sha256=digest(raw),
                       answers_sha256=digest(outputs)), end, config


def evaluate(stage, folder, pin):
    private(folder)
    raw = read(folder / "lock.json")
    lock = strict(raw)
    require(digest(raw) == pin and canonical(dict(plan(stage), created=lock["created"])) == raw, "Changed trial lock")
    after = datetime.fromisoformat(lock["created"])
    docs, refs = zip(*fixture.build(), strict=True)
    result = dict(lock=pin, prompts=TEXTS, encoded=ENCODED, stage=DATA, runtime={}, comparisons={}, results={})
    core = {}
    parser, _ = metrics.summarize(docs, refs, "parser", [None]*len(docs))
    result["results"]["parser"] = parser
    baseline = None
    for model in MODELS:
        views, proof, after, config = verify(folder / model, model, after)
        if baseline:
            require(all(baseline[k] == config[k] for k in ("gpu", "input_ids_sha256", "prompt_tokens")),
                    "Unmatched hardware or tokenization")
        baseline = config
        result["runtime"][model] = proof
        for mode in prompts.CONDITIONS:
            key = model + "/" + mode
            report, pairs = metrics.summarize(docs, refs, mode, views[mode])
            require(report["all"]["docs"] == 256 and report["all"]["present"] == 554 and len(pairs) == 96,
                    "Wrong reference counts")
            result["results"][key], core[key] = report, pairs
        for a, b in (("original", "roles"), ("roles", "cited"), ("original", "cited")):
            result["comparisons"][f"{model}/{b}_minus_{a}"] = metrics.paired(core[model+"/"+a], core[model+"/"+b])
    for mode in prompts.CONDITIONS:
        result["comparisons"]["bangla_minus_base/"+mode] = metrics.paired(core["base/"+mode], core["bangla/"+mode])
    return result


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
        body = canonical(dict(plan(args.stage), created=datetime.now(timezone.utc).isoformat()))
        args.folder.mkdir(mode=0o700)
        with (args.folder / "lock.json").open("xb") as f:
            f.write(body)
        print(digest(body))
    else:
        print(json.dumps(evaluate(args.stage, args.folder, args.pin), allow_nan=False, sort_keys=True))
