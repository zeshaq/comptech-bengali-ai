"""Offline seven-arm Bongabdo diagnostic. Lock before inference and score aggregates locally."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bongabdo as pages
import bn_unused_score as study
from score_ocr_lines import bench, check_experiment, load_run, read_rows

# Reuse just the model evidence. The prior GPU, images, labels and scores are irrelevant here.
PRIOR = "b687279ca59bb3af9efbfb1c85f75f60f988796fb662343bb0e9f6400a73ec16"
SCRIPTS = {
    "scan-service/eval/bongabdo.py": "fc11ea67a488902011dcf39535525cba41c337b2f7ed1b1250febb140b4b6eeb",
    "finetune/ocr_adapter/score.py": "0ca7fb73a3a1c3032876e54522b3d67ddba09b1c880172fbd0d039ba538d9fc9",
    "finetune/ocr_adapter/predict.py": "a508bcc6d629051e2f57ef4ac2d6831cc5204b66a770a15c4fe7ee569326d705",
    "finetune/ocr_adapter/adapter.py": "7dbeb29802d3e68345a18f59c663e966a4a3106d125180be8ade765997867def",
}
PAIRS = (("base", "v1"), *((study.PARENTS[tag], tag) for tag in study.ADAPTERS),
         ("paired10-base-full", "fields11-base-full"),
         ("paired10-v1-full", "fields11-v1-full"),
         ("paired10-base-full", "vision12-base-full"))
POPULATION = dict(pages=111, unique=1752, v3=1664, v5=1708, shared=1620, identical=80)
REFERENCE = dict(pages=111, cp_ref=105615, g_ref=67844, w_ref=16792)
RUNTIME = ("n", "batches", "empty", "truncated", "tokens", "seconds", "generate_seconds",
           "batch_p50_seconds", "batch_p95_seconds", "load_seconds", "images_per_second",
           "tokens_per_second", "peak_allocated_mib", "peak_reserved_mib")


def inputs(stage):
    """The only inference inputs are the existing blind directory and its exact contents."""
    directory = stage / "crops"
    if any(p.is_symlink() for p in (stage, directory, directory / "manifest.jsonl", stage / "order.json")):
        raise ValueError("unexpected stage link")
    manifest, order = pages.read_stage(stage)
    expected = {"manifest.jsonl"} | {r["img"] for r in manifest}
    if ({p.name for p in directory.iterdir()} != expected
            or any(p.is_symlink() or not p.is_file() for p in directory.iterdir())
            or any(r.keys() != {"id", "img", "image_sha256"} or r["img"] != r["id"] + ".png"
                   for r in manifest)
            or len({r["image_sha256"] for r in manifest}) != len(manifest)
            or bench.load_records(directory) != manifest):
        raise ValueError("unexpected blind files or fields")
    left, right = ([key for item in order for key in item[tag]] for tag in pages.METHODS)
    counts = dict(pages=len(order), unique=len(manifest), v3=len(left), v5=len(right),
                  shared=len(set(left) & set(right)), identical=sum(p["v3"] == p["v5"] for p in order))
    if counts != POPULATION or set(left) | set(right) != {r["id"] for r in manifest}:
        raise ValueError("unexpected layout coverage")
    return manifest, order


def settings(adapters, prior):
    raw = prior.read_bytes()
    if sha256(raw).hexdigest() != PRIOR:
        raise ValueError("expected the reviewed seven-arm model lock")
    old = json.loads(raw)
    study.validate_lock(old)
    if any(pages.digest(pages.ROOT / name) != pin for name, pin in SCRIPTS.items()):
        raise ValueError("changed page metric, benchmark wrapper or adapter merge")
    for tag in study.ADAPTERS:
        folder = adapters / tag
        report, weights = folder / "training.json", folder / "adapter.safetensors"
        if (any(p.is_symlink() for p in (folder, report, weights))
                or {p.name for p in folder.iterdir()} != {report.name, weights.name}
                or old["adapters"][tag] != dict(training_sha256=pages.digest(report),
                                                adapter_sha256=pages.digest(weights))):
            raise ValueError(f"unverified weights or training report for {tag}")
        study.check_training(tag, json.loads(report.read_bytes()), old["adapters"][tag]["adapter_sha256"])
    return dict(protocol="bongabdo-seven-1", prior_sha256=PRIOR, adapters=old["adapters"],
                parents=study.PARENTS, order=list(study.PARENTS), pairs=[list(p) for p in PAIRS],
                snapshots={name: vars(model) for name, model in bench.MODELS.items()},
                corpus=pages.CORPUS, order_sha256=pages.ORDER, manifest_sha256=pages.MANIFEST,
                population=POPULATION, references=REFERENCE, scorer=pages.digest(Path(__file__)),
                scripts=SCRIPTS, benchmark=old["bench_sha256"], runtime=study.RUNTIME,
                seed=bench.SEED, prompt=bench.PROMPT, decode=bench.DECODE, batch_size=8,
                dtype="torch.bfloat16", cache="dynamic", attention="sdpa")


def create(path, plan, gpu):
    directory = path.parent.resolve(strict=True)
    if (directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077
            or any((p / ".git").exists() for p in (directory, *directory.parents))):
        raise ValueError("use a private directory outside Git")
    lock = dict(plan, gpu_uuid=str(UUID(gpu.removeprefix("GPU-"))), created=datetime.now(timezone.utc).isoformat())
    raw = study.data.pack(lock) + b"\n"
    with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(raw)
    return sha256(raw).hexdigest()


def reviewed(path, plan, checksum):
    raw = path.read_bytes()
    if path.is_symlink() or sha256(raw).hexdigest() != checksum:
        raise ValueError("changed study lock")
    lock = json.loads(raw)
    gpu = str(UUID(lock["gpu_uuid"]))
    if (datetime.fromisoformat(lock["created"]).tzinfo is None
            or lock != dict(plan, created=lock["created"], gpu_uuid=gpu)):
        raise ValueError("changed study settings")
    return lock


def validate_runs(runs, manifest, lock):
    """Require seven fresh complete runs in order on the device chosen for this diagnostic."""
    last = datetime.fromisoformat(lock["created"])
    timings, readings, lengths = {}, {}, {}
    for tag in study.PARENTS:
        folder = runs / tag
        summary, rows = load_run(folder, manifest, allow_adapter=True, adapter_parents=("base", "v1"))
        last = study.check_arm(tag, summary, lock, last)
        batches = read_rows(folder / "batches.jsonl")
        check_experiment(summary, rows, batches)
        warmup = summary["warmup"]
        fields = {"id", "img", "image_sha256", "engine", "revision", "raw_hyp", "hyp",
                  "tokens", "truncated", "prompt_tokens"}
        if (any(row.keys() != fields for row in rows)
                or not 0 < warmup["generate_seconds"] <= warmup["seconds"] < math.inf):
            raise ValueError("unexpected output fields or warmup")
        prompts = [row["prompt_tokens"] for row in rows]
        if lengths.setdefault(study.PARENTS[tag], prompts) != prompts:
            raise ValueError("prompt lengths changed within a parent")
        timings[tag] = {key: summary[key] for key in RUNTIME}
        readings[tag] = {r["id"]: r for r in rows}
    return timings, readings


def difference(left, right):
    result = pages.changes(left, right)
    for unit in ("cp", "g", "w"):
        key = unit + "_err"
        delta = sum(b[key] - a[key] for (_, a), (_, b) in zip(left, right, strict=True))
        result[key + "_delta"] = delta
        result[unit + "_delta_pp"] = round(100 * delta / sum(a[unit + "_ref"] for _, a in left), 3)
    return result


def compare(entries, order, readings, map_fn=map):
    """Memoize only the edit counts. Capped and empty crops are occurrence-specific."""
    pairs, pending = {}, {}
    for tag in study.PARENTS:
        for method in pages.METHODS:
            tasks = pending[tag, method] = []
            for (_, writer, ref), route in zip(entries, order, strict=True):
                hyp, stats = pages.combine(route[method], readings[tag])
                pairs[ref, hyp] = None
                tasks.append((writer, (ref, hyp), stats))
    measured = dict(zip(pairs, map_fn(pages.measure, pairs), strict=True))
    groups, totals = {}, {tag: {} for tag in study.PARENTS}
    for (tag, method), tasks in pending.items():
        group = groups[tag, method] = []
        total = Counter()
        for writer, pair, stats in tasks:
            row = measured[pair].copy()
            row.update(stats)
            group.append((writer, row))
            total.update(row)
        if (any(total[key] != n for key, n in REFERENCE.items()) or total["crops"] != POPULATION[method]):
            raise ValueError("changed reference totals or crop occurrence count")
        for metric, unit in (("cer", "cp"), ("ger", "g"), ("wer", "w")):
            total[metric] = round(100 * total[unit + "_err"] / total[unit + "_ref"], 3)
        totals[tag][method] = dict(total)
    models = {f"{new} minus {old}": {m: difference(groups[old, m], groups[new, m]) for m in pages.METHODS}
              for old, new in PAIRS}
    layouts = {tag: difference(groups[tag, "v3"], groups[tag, "v5"]) for tag in study.PARENTS}
    return dict(pages=totals, models=models, v5_minus_v3=layouts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("lock", "validate", "score"):
        cmd = sub.add_parser(action)
        for name in ("stage", "adapters", "prior", "lock"):
            cmd.add_argument(name, type=Path)
        if action == "lock":
            cmd.add_argument("--gpu", required=True)
        else:
            cmd.add_argument("--lock-sha", required=True)
            cmd.add_argument("--runs", type=Path, required=action == "score")
        if action == "score":
            cmd.add_argument("--source", type=Path, required=True)
            cmd.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    manifest, order = inputs(args.stage)
    plan = settings(args.adapters, args.prior)
    if args.action == "lock":
        if any(args.lock.resolve().is_relative_to(directory.resolve()) for directory in (args.stage, args.adapters)):
            raise ValueError("keep the lock separate from frozen input directories")
        print(create(args.lock, plan, args.gpu))
        return
    lock = reviewed(args.lock, plan, args.lock_sha)
    report = dict(lock_sha256=args.lock_sha, population=POPULATION)
    if args.runs:
        report["runs"], readings = validate_runs(args.runs, manifest, lock)
    if args.action == "score":
        entries = pages.pages(args.source)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            report.update(compare(entries, order, readings, pool.map))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
