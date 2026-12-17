"""Bind seven offline CPU line comparisons to their reviewed inputs, software and adapters."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from bn_unused_score import ADAPTERS, PARENTS
from score_ocr_lines import bench, CPU_RUNNER, UNTRIMMED, load_run
import bench_ocr_cpu as cpu

HERE = Path(__file__).resolve().parent
ADAPTER_DIR = HERE.parent / "finetune" / "ocr_adapter"
IMAGE = "vllm/vllm-openai@sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff"
sys.path.insert(0, str(ADAPTER_DIR))
import study

# Challenge and control comparisons are fixed before any private predictions.
PAIRS = (("base", "v1"), *((PARENTS[tag], tag) for tag in ADAPTERS),
         ("paired10-base-full", "fields11-base-full"),
         ("paired10-v1-full", "fields11-v1-full"),
         ("paired10-base-full", "vision12-base-full"))


def evidence(adapters, tag):
    if tag not in ADAPTERS:
        raise ValueError("Unknown training arm")
    directory = adapters / tag
    training = directory / "training.json"
    checkpoint = directory / "adapter.safetensors"
    if (directory.is_symlink() or training.is_symlink() or checkpoint.is_symlink()
            or {p.name for p in directory.iterdir()} != {training.name, checkpoint.name}):
        raise ValueError("Unexpected adapter inputs")
    checksum = cpu.digest(checkpoint)
    result = study.training_report(tag.split("-")[0], PARENTS[tag], "full", training, checksum)
    return dict(adapter_sha256=checksum, training_sha256=result["report_sha256"])


def fingerprint(private, manifest, adapters):
    # Fingerprints stay on the local workstation. Never publish any line or dataset digest.
    import historical_lines as lines

    summary = lines.score(private, [dict(r, hyp="", truncated=False) for r in manifest])
    for group, expected in (
            ("all", (170, 23, 4299, 4178)), ("notes", (46, 9, 758, 704)),
            ("r2", (124, 14, 3541, 3474)), ("conflict_free", (164, 23, 4232, 4111)),
            ("conflict_free_high", (129, 19, 3489, 3416))):
        script, legacy = (summary[v][group] for v in ("script", "legacy"))
        if (script["lines"], script["pages"], script["g_ref"], legacy["g_ref"]) != expected:
            raise ValueError("Historical study population changed")
    for view, digits in (("script", (44, 120)), ("legacy", (24, 84))):
        counts = summary[view]["all"]
        if (counts["digit_lines"], counts["digit_count"]) != digits:
            raise ValueError("Historical numeral population changed")
    cpu.validate(manifest)
    scripts = ("historical_lines.py", "historical_runs.py", "gcer.py", "hw_score.py",
               "bn_unused_score.py", "score_ocr_lines.py")
    if (cpu.digest(cpu.__file__) != CPU_RUNNER or cpu.digest(bench.__file__) != UNTRIMMED
            or cpu.digest(ADAPTER_DIR / "adapter.py") != cpu.ADAPTER):
        raise ValueError("Changed CPU runner, loader or adapter")
    pins = {tag: evidence(adapters, tag) for tag in ADAPTERS}
    if len({v["adapter_sha256"] for v in pins.values()}) != len(ADAPTERS):
        raise ValueError("Repeated adapter")
    return dict(protocol=1, image=IMAGE, versions=cpu.SOFTWARE, runner=CPU_RUNNER, loader=UNTRIMMED, merge=cpu.ADAPTER,
                scripts={name: cpu.digest(HERE / name) for name in scripts},
                verifier=cpu.digest(ADAPTER_DIR / "study.py"), arms=list(PARENTS), parents=PARENTS,
                adapters=pins, pairs=[list(p) for p in PAIRS],
                fixtures=sha256(json.dumps([private, manifest], sort_keys=True).encode()).hexdigest())


def arm(tag, summary, lock, last):
    snapshot = bench.MODELS[PARENTS[tag]]
    when = datetime.fromisoformat(summary["timestamp"])
    if (when.tzinfo is None or when <= last or summary["repo"] != snapshot.repo
            or summary["revision"] != snapshot.revision
            or ("adapter_sha256" in summary) != (tag in ADAPTERS)
            or (tag in ADAPTERS and summary["adapter_sha256"] != lock["adapters"][tag]["adapter_sha256"])):
        raise ValueError("Unexpected workstation arm, run order or time")
    return when


def owner_only(directory):
    real = directory.resolve(strict=True)
    if (not real.is_dir() or real.stat().st_uid != os.getuid() or real.stat().st_mode & 0o077
            or any((p / ".git").exists() for p in (real, *real.parents))):
        raise ValueError("Use an owner-only directory outside Git")


def create(path, settings):
    owner_only(path.parent)
    lock = dict(settings, created=datetime.now(timezone.utc).isoformat())
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600), "w") as stream:
        print(json.dumps(lock, sort_keys=True, allow_nan=False), file=stream)


def run_one(tag, code, inputs, models, adapters, out):
    """Bind only the selected model, code, anonymous images and a new private output."""
    owner_only(out.parent)
    out.mkdir(mode=0o700)
    parent = PARENTS[tag]
    folder = bench.MODELS[parent].repo.split("/")[1]
    binds = [(models / folder, "/lab/" + folder, "ro"), (code, "/code", "ro"),
             (inputs, "/data", "ro"), (out, "/out", "rw")]
    flags = ["--model", parent, "--lab", "/lab", "--input", "/data", "--out", "/out/run"]
    if tag in ADAPTERS:
        binds.append((adapters / tag, "/adapter", "ro"))
        flags.extend(["--adapter", "/adapter"])
    args = ["docker", "--host=unix:///var/run/docker.sock", "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
            "--log-driver", "none", "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL",
            "--security-opt=no-new-privileges", "--cpuset-cpus=42-49", "--cpus=8", "--memory=18g",
            "--pids-limit=192", "--tmpfs", "/tmp:rw,nosuid,size=1g", "--shm-size", "256m"]
    for env in ("HF_HUB_OFFLINE=1", "HF_HUB_DISABLE_TELEMETRY=1", "HF_HUB_DISABLE_PROGRESS_BARS=1",
                "CUDA_VISIBLE_DEVICES=", "NVIDIA_VISIBLE_DEVICES=void", "HOME=/tmp", "OMP_NUM_THREADS=8",
                "MKL_NUM_THREADS=8", "TOKENIZERS_PARALLELISM=false"):
        args.extend(["-e", env])
    for source, mount, mode in binds:
        if source.is_symlink() or not source.is_dir() or ":" in str(source.resolve()):
            raise ValueError("Unexpected input or output directory")
        args.extend(["-v", f"{source.resolve()}:{mount}:{mode}"])
    args.extend(["--entrypoint", "python3", IMAGE, "-B", "-u", "/code/scripts/bench_ocr_cpu.py", *flags])
    with (out / "runner.log").open("xb") as log:
        # Generic failures only on the terminal. Keep command arguments and paths local.
        proc = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError("Workstation comparison failed, inspect the private runner log")


def execute(testsets, models, adapters, path, runs, settings, private, manifest):
    import historical_lines as lines

    owner_only(runs.parent)
    if runs.exists() or runs.resolve().is_relative_to(testsets.resolve()):
        raise ValueError("Choose a fresh output outside the fixtures")
    for snapshot in bench.MODELS.values():
        bench.verify_snapshot(models, snapshot)
    create(path, settings)
    runs.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=runs.parent) as tmp:
        code, inputs = Path(tmp) / "code", Path(tmp) / "inputs"
        for script in (Path(cpu.__file__), Path(bench.__file__), ADAPTER_DIR / "adapter.py"):
            dest = code / script.relative_to(HERE.parent)
            dest.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
            shutil.copyfile(script, dest)
        if (lines.stage(testsets, inputs) != (private, manifest) or bench.load_records(inputs) != manifest):
            raise ValueError("Staging integrity failure")
        lock = json.loads(path.read_bytes())
        last = datetime.fromisoformat(lock["created"])
        for tag in PARENTS:
            run_one(tag, code, inputs, models, adapters, runs / tag)
            summary, _ = load_run(runs / tag / "run", manifest, cpu=True,
                                  allow_adapter=tag in ADAPTERS, adapter_parents=(PARENTS[tag],))
            last = arm(tag, summary, lock, last)
            print("Validated", tag, flush=True)


def evaluate(directory, lock, private, manifest):
    import historical_lines as lines

    last = datetime.fromisoformat(lock["created"])
    if last.tzinfo is None or {p.name for p in directory.iterdir()} != PARENTS.keys():
        raise ValueError("Expected exactly seven complete runs")
    results, pairs, predictions = {}, {}, {}
    for tag in PARENTS:
        summary, rows = load_run(directory / tag / "run", manifest, cpu=True,
                                 allow_adapter=tag in ADAPTERS, adapter_parents=(PARENTS[tag],))
        last = arm(tag, summary, lock, last)
        predictions[tag] = rows
        seen, differences = {}, 0
        for row in rows:
            outcome = (row["raw_hyp"], row["tokens"], row["prompt_tokens"], row["truncated"])
            differences += seen.setdefault(row["image_sha256"], outcome) != outcome
        results[tag] = dict(metrics=lines.score(private, rows), repeat_differences=differences,
                            runtime={k: summary[k] for k in ("load_seconds", "tokens", "seconds",
                                                              "peak_rss_kib", "images_per_second")})
    prompts = {tuple(row["prompt_tokens"] for row in rows) for rows in predictions.values()}
    if len(prompts) != 1:
        raise ValueError("Unexpected differences in prompt lengths")
    for a, b in PAIRS:
        pairs[a + "_to_" + b] = lines.paired(private, predictions[a], predictions[b])
    return dict(runs=results, comparisons=pairs)


def main():
    import historical_lines as lines

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("testsets", "adapters", "lock"):
        parser.add_argument(key, type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--run", type=Path, nargs=2, metavar=("MODELS", "RUNS"))
    choice.add_argument("--score", type=Path, metavar="RUNS")
    args = parser.parse_args()
    private, manifest = lines.prepare(args.testsets)
    settings = fingerprint(private, manifest, args.adapters)
    if args.run:
        execute(args.testsets, args.run[0], args.adapters, args.lock, args.run[1], settings, private, manifest)
    else:
        lock = json.loads(args.lock.read_bytes())
        if lock != dict(settings, created=lock["created"]):
            raise ValueError("Lock no longer matches fixtures, adapters or software")
        result = evaluate(args.score, lock, private, manifest)
        print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    main()
