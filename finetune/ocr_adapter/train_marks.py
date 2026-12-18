"""Paired deterministic v1 training with the two reviewed BPS image inventories.

Stage beside the archived 5237448 trainer. Only the first training manifest
pin differs between the two arms. The original loader checks all image bytes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

REVISION = "5237448d37fd78159b37f1141d74162005fbe8b6"
SCRIPTS = {
    "train.py": "a74bcf5e4ca090f0ce6074578cdb9a52417b73636b5562fcac4967e2a34450ad",
    "adapter.py": "ecbb8a5b49bf1d3e00d69c3981740cc285c2b6eadaa4660770f243cf4d7c496b",
    "bench_ocr.py": "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7",
}
MANIFESTS = {
    "control": "09ad1cfb2e410a363125c771d524f98ff05973b0e451896f860e3a85e19071e1",
    "clean": "c93d1783ccad64d82fcc65d4a92e48edfec12d9e8cb85fbf5075f557e0ec6aae",
}
DEV = "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff"
SETTINGS = dict(workspace=":4096:8", strict=True, warn_only=False,
                cudnn_benchmark=False, cudnn_deterministic=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bps(arm):
    return "bps", "train", MANIFESTS[arm], "dev", DEV


def trainer():
    folder = Path(__file__).resolve().parent
    paths = [folder / "train.py", folder / "adapter.py", folder.parents[1] / "scripts/bench_ocr.py"]
    if any(p.is_symlink() or digest(p) != SCRIPTS[p.name] for p in paths):
        raise ValueError("stage the frozen training bundle at 5237448")
    import train
    for module, path in zip((train, train.adapter, train.bench), paths, strict=True):
        if Path(module.__file__).resolve() != path:
            raise ValueError("unexpected loader, adapter or trainer")
    return train


def validate(torch):
    flags = dict(workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                 strict=torch.are_deterministic_algorithms_enabled(),
                 warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                 cudnn_benchmark=torch.backends.cudnn.benchmark,
                 cudnn_deterministic=torch.backends.cudnn.deterministic)
    if flags != SETTINGS:
        raise ValueError("require the reviewed deterministic runtime")


def receipt(arm, training_sha256, adapter_sha256):
    return dict(study="marks26", model="v1", arm=arm, size="small", schedule="fields11",
                revision=REVISION, scripts=SCRIPTS, settings=SETTINGS, entry_sha256=digest(__file__),
                bps_sha256=MANIFESTS[arm], training_sha256=training_sha256, adapter_sha256=adapter_sha256)


def run(args):
    if (args.arm not in MANIFESTS or args.model != "v1" or args.full
            or not (args.fields and args.rehearsal)):
        raise ValueError("expected a small v1 fields11 experiment")
    manifest = args.data / "train" / "manifest.jsonl"
    if manifest.is_symlink() or digest(manifest) != MANIFESTS[args.arm]:
        raise ValueError("wrong BPS training manifest")
    train = trainer()
    original = train.BPS
    if original != bps("control"):
        raise ValueError("unexpected original BPS partition")
    t = train.torch
    t.use_deterministic_algorithms(True, warn_only=False)
    t.backends.cudnn.benchmark = False
    t.backends.cudnn.deterministic = True
    validate(t)
    try:
        train.BPS = bps(args.arm)
        train.run(args)
    finally:
        train.BPS = original
    validate(t)
    config = json.loads((args.out / "config.json").read_bytes())
    path = args.out / "training.json"
    report = json.loads(path.read_bytes())
    adapter = digest(args.out / "adapter.safetensors")
    if (report["scripts"] != SCRIPTS or report["sources"][0] != list(bps(args.arm))
            or report["adapter_sha256"] != adapter or "input_pipeline" in report
            or (report["seed"], report["batch"], report["examples"], report["steps"]) != (1217, 8, 5105, 1278)
            or any(report.get(k) != v for k, v in config.items()) or "gpu_uuid" not in config
            or [(m["targets"], m["paper_targets"]) for m in report["metrics"]] != [(91942, 256)] * 2):
        raise ValueError("unexpected training evidence")
    with (args.out / "marks.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(receipt(args.arm, digest(path), adapter), sort_keys=True), file=stream)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("lab", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", choices=["v1"], required=True)
    parser.add_argument("--arm", choices=tuple(MANIFESTS), required=True)
    parser.add_argument("--rehearsal", action="store_true", required=True)
    parser.add_argument("--fields", action="store_true", required=True)
    parser.set_defaults(full=False)
    return parser


if __name__ == "__main__":
    run(arguments().parse_args())
