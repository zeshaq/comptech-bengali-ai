#!/usr/bin/env python3
"""Run one offline OCR recipe on a reserved lab GPU or inspect its saved receipt."""
import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
IMAGE = "pytorch/pytorch@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385"
PRINT_STAGE = "3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a"
SOURCES = {
    "ocr": ("scripts", "bench_ocr.py"),
    "train-lines": ("finetune/hand_lines", "fit_line.py", "order.py", "line_crnn.py"),
    "train-print": ("finetune/printed_words", "train_scratch.py", "scratch_net.py",
                    "ink.py", "scratch_data.py"),
}
INPUTS = {"ocr": "manifest.jsonl", "train-lines": "hashes.json", "train-print": "summary.json"}
MODELS = {"base": "PaddleOCR-VL-1.6-Bangla", "v1": "comptech-paddleocr-bangla"}


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def publish(folder, state):
    # Never expose a half-written result to another session.
    part = folder / "receipt.tmp"
    part.write_text(json.dumps(state, sort_keys=True, allow_nan=False) + "\n")
    part.replace(folder / "receipt.json")


def recipe(a):
    if a.job == "ocr":
        return ["--lab", "/lab", "--input", "/input", "--model", a.model,
                "--batch-size", str(a.batch_size)]
    if a.job == "train-lines":
        return ["--train", "/input", "--arm", a.arm, "--seed", str(a.seed)]
    return ["--root", "/input", "--expected", PRINT_STAGE]


def command(a):
    mounts = [(a.lab / "deps", "/deps"), (a.input, "/input"), (a.out / "code", "/code")]
    if a.job == "ocr":
        model = MODELS[a.model]
        mounts.append((a.lab / model, "/lab/" + model))
    cmd = ["sudo", "-n", "docker", "run", "--rm", "--pull=never", "--network", "none",
           "--read-only", "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL",
           "--security-opt=no-new-privileges", "--tmpfs", "/tmp:rw,nosuid,size=2g",
           "--shm-size", "1g", "--gpus", "device=" + a.reserved_gpu,
           "-e", "HOME=/tmp", "-e", "USER=lab", "-e", "HF_HUB_OFFLINE=1", "-e", "OMP_NUM_THREADS=4",
           "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1"]
    for path, target in mounts + [(a.out / "artifacts", "/out")]:
        if not path.is_dir() or path.is_symlink() or ":" in str(path):
            raise ValueError("Bad mount directory")
        cmd.extend(["-v", f"{path}:{target}:" + ("rw" if target == "/out" else "ro")])
    return cmd + [IMAGE, "/deps/env/bin/python", "-Bu", "/code/" + SOURCES[a.job][1],
                  "--out", "/out/run", *recipe(a)]


def check_idle(gpu):
    def query(option):
        return subprocess.check_output(
            ["nvidia-smi", "-i", gpu, option, "--format=csv,noheader"],
            text=True, timeout=15).strip()

    if query("--query-gpu=uuid") != gpu or query("--query-compute-apps=pid"):
        raise RuntimeError("GPU identity mismatch or active compute process")


@contextmanager
def claim_devices(lab, devices, probe):
    """Lock an already granted set together, then recheck before launch."""
    ordered = sorted(devices)
    if len(ordered) != len(set(ordered)) or any(
            not re.fullmatch(r"GPU-[0-9a-fA-F-]+", device) for device in ordered):
        raise ValueError("Invalid device set")
    with ExitStack() as stack:
        for device in ordered:
            lock = stack.enter_context((lab / (device + ".lock")).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.fstat(lock.fileno()).st_size:
                raise RuntimeError("Unresolved GPU lock marker")
        for device in ordered:
            probe(device)
        yield


def collect(run, job, sources):
    if run.is_symlink() or run.parent.is_symlink():
        raise ValueError("Unexpected result directory")
    lines = job == "train-lines"
    if job == "ocr":
        files = ["summary.json", "predictions.jsonl", "batches.jsonl"]
        fields = ["n", "empty", "truncated", "seconds", "images_per_second", "peak_reserved_mib"]
    else:
        files = ["training.json", "config.json", "lines.safetensors" if lines else "printed.safetensors"]
        fields = ["n", "steps", "seconds", "lines_per_second", "peak_reserved"] if lines else [
            "epochs", "fit_seconds", "total_seconds", "peak_reserved_mib"]
    hashes = {name: digest(run / name) for name in files}
    report = json.loads((run / files[0]).read_bytes())
    if job == "ocr":
        for name, key in zip(files[1:], ["n", "batches"]):
            with (run / name).open("rb") as stream:
                count = 0
                for row in stream:
                    if not isinstance(json.loads(row), dict):
                        raise ValueError("Invalid benchmark record")
                    count += 1
            if not count or count != report[key]:
                raise ValueError("Incomplete benchmark")
        if report["script_sha256"] != sources["bench_ocr.py"]:
            raise ValueError("Benchmark script mismatch")
    elif report["weights" if lines else "model_sha256"] != hashes[files[-1]]:
        raise ValueError("Checkpoint mismatch")
    elif lines and report["trainer"] != sources["fit_line.py"]:
        raise ValueError("Line trainer mismatch")
    elif not lines and report["scripts"] != sources:
        raise ValueError("Print trainer mismatch")
    metrics = {key: report[key] for key in fields}
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in metrics.values()):
        raise ValueError("Invalid aggregate metric")
    return dict(metrics=metrics, sha256=hashes)


def run(a):
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", a.reserved_gpu):
        raise ValueError("Expected a reserved GPU UUID")
    if a.job == "ocr" and a.batch_size < 1:
        raise ValueError("Expected a positive batch size")
    a.lab, a.input = a.lab.resolve(strict=True), a.input.resolve(strict=True)
    a.out = a.out.parent.resolve(strict=True) / a.out.name
    if (any((p / ".git").exists() for p in a.out.parents)
            or a.out.is_relative_to(a.input) or a.out.is_relative_to(a.lab / "deps")
            or any(a.out.is_relative_to(a.lab / m) for m in MODELS.values())):
        raise ValueError("Keep new output outside Git and the input tree")
    manifest = a.input / INPUTS[a.job]
    state = dict(schema=1, dry_run=a.dry_run, validation="pending", launched=False,
                 job=a.job, status="preparing", started=int(time.time()), arguments=recipe(a),
                 manifest=digest(manifest), image=IMAGE, gpu=a.reserved_gpu, runner=digest(Path(__file__)))
    retry = getattr(a, "retry_from", None)
    if retry:
        previous = show(retry, False)
        if (a.dry_run or previous.get("dry_run") is not False
                or previous["status"] != "failed" or previous.get("launched") is not False
                or previous.get("retry") or "sources" not in previous):
            raise ValueError("Only an original pre-launch failure can be retried")
        for key in ("schema", "manifest", "job", "arguments", "image", "runner", "gpu"):
            if previous[key] != state[key]:
                raise ValueError("Incompatible retry snapshot")
        state["retry"] = digest(retry / "receipt.json")
    a.out.mkdir(mode=0o700)
    publish(a.out, state)
    try:
        code = a.out / "code"
        code.mkdir()
        (a.out / "artifacts").mkdir()
        directory, *files = SOURCES[a.job]
        for name in files:
            (code / name).write_bytes((ROOT / directory / name).read_bytes())
        state["sources"] = {name: digest(code / name) for name in files}
        if retry and state["sources"] != previous["sources"]:
            raise ValueError("Retry source mismatch")
        cmd = command(a)
        if a.dry_run:
            state["status"] = "planned"
        else:
            if retry and (retry / "retry.claim").exists():
                raise FileExistsError("Retry already claimed")
            devices = claim_devices(a.lab, [a.reserved_gpu], check_idle)
            with (a.out / "private.log").open("xb") as log, devices:
                if digest(manifest) != state["manifest"]:
                    raise ValueError("Input manifest changed before launch")
                if retry:
                    # Claim once across concurrent attempts. A crash after this
                    # point requires reconciliation, never an automatic replay.
                    with (retry / "retry.claim").open("x") as claim:
                        claim.write(str(a.out))
                state.update(status="running", launched=True)
                publish(a.out, state)
                subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            if digest(manifest) != state["manifest"]:
                raise ValueError("Input manifest changed")
            state.update(collect(a.out / "artifacts/run", a.job, state["sources"]),
                         status="complete", validation="verified")
    except BaseException as exc:
        state.update(status="failed", validation="failed", error=type(exc).__name__)
        raise
    finally:
        state["ended"] = int(time.time())
        publish(a.out, state)
    return state


def show(folder, verify, input_dir=None):
    state = json.loads((folder / "receipt.json").read_bytes())
    if input_dir is not None:
        if not verify or digest(input_dir / INPUTS[state["job"]]) != state["manifest"]:
            raise ValueError("Expected verified matching input manifest")
    if verify:
        if "schema" in state and (state["schema"] != 1 or state.get("validation") != "verified"):
            raise ValueError("Unsupported or unverified receipt")
        if state["status"] != "complete":
            raise ValueError("No completed run")
        for name in SOURCES[state["job"]][1:]:
            if digest(folder / "code" / name) != state["sources"][name]:
                raise ValueError("Source changed")
        for key, value in collect(folder / "artifacts/run", state["job"], state["sources"]).items():
            if state[key] != value:
                raise ValueError("Result changed")
    return state


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="job", required=True)
    for name in SOURCES:
        job = jobs.add_parser(name)
        for key in ("lab", "input", "out"):
            job.add_argument("--" + key, required=True, type=Path)
        job.add_argument("--reserved-gpu", required=True)
        job.add_argument("--retry-from", type=Path, help="Original failed pre-launch folder")
        job.add_argument("--dry-run", action="store_true", help="Stage code only, without GPU or Docker access")
        if name == "ocr":
            job.add_argument("--model", choices=MODELS, required=True)
            job.add_argument("--batch-size", type=int, default=1)
        elif name == "train-lines":
            job.add_argument("--arm", choices=("logical", "reordered"), required=True)
            job.add_argument("--seed", type=int, choices=(1217, 1218, 1219), required=True)
    read = jobs.add_parser("show")
    read.add_argument("folder", type=Path)
    read.add_argument("--verify", action="store_true")
    read.add_argument("--input", type=Path, help="Compare original manifest with --verify")
    a = parser.parse_args()
    try:
        state = show(a.folder, a.verify, a.input) if a.job == "show" else run(a)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Job unavailable or invalid ({type(exc).__name__}). Check private files on the host.")
    # Keep the larger hashes and host identifiers in the private receipt.
    keys = ("job", "status", "arguments", "started", "ended", "metrics", "error")
    print(json.dumps({k: state[k] for k in keys if k in state}, allow_nan=False))


if __name__ == "__main__":
    main()
