"""Compare two completed input trials against their verified CPU audit."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def load(folder, audit, mode):
    config = json.loads((folder / "config.json").read_text())
    result = json.loads((folder / "training.json").read_text())
    if any(result[key] != value for key, value in config.items()):
        raise ValueError("run config changed after startup")
    if any(config[key] != audit[key] for key in ("base_revision", "sources", "torch", "transformers")):
        raise ValueError("different snapshot, manifests or runtime")
    if config["scripts"]["train.py"] != audit["trainer_sha256"]:
        raise ValueError("trainer changed since input audit")
    profile = config.pop("input_pipeline")
    if profile["mode"] != mode or profile != audit[mode]["metadata"]:
        raise ValueError("different input pipeline or thread settings")
    if result["input_timing"]["order_sha256"] != audit[mode]["order_sha256"]:
        raise ValueError("unexpected training or validation order")
    work = result["input_timing"]["phases"]
    for phase in ("train", "dev"):
        for key in ("images", "batches", "peak_batch_bytes", "encoder_threads"):
            if work[phase][key] != audit[mode]["phases"][phase][key]:
                raise ValueError("input profile differs from CPU replay")
    if (work["train"]["images"] != config["examples"] * config["epochs"]
            or work["train"]["batches"] != config["steps"]
            or len(result["metrics"]) != config["epochs"]):
        raise ValueError("incomplete training run")
    seconds = result["seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid duration")
    path = folder / "adapter.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != result["adapter_sha256"]:
        raise ValueError("adapter checksum mismatch")
    for epoch, values in enumerate(result["metrics"], 1):
        if (values["epoch"] != epoch or values["targets"] <= 0 or values["paper_targets"] < 0
                or set(values["dev_nll"]) != {tag for tag, *_ in config["sources"]}
                or not all(math.isfinite(x) for x in (values["train_nll"], *values["dev_nll"].values()))):
            raise ValueError("incomplete or invalid epoch metrics")
    return config, result, path


def same_weights(left, right, config):
    import torch
    from safetensors import safe_open

    import adapter

    metadata = {"base_revision": config["base_revision"],
                "format": adapter.adapter_format(config.get("vision_tail", False))}
    with safe_open(left, framework="pt", device="cpu") as a, safe_open(right, framework="pt", device="cpu") as b:
        if a.metadata() != metadata or b.metadata() != metadata or sorted(a.keys()) != sorted(b.keys()):
            raise ValueError("adapter metadata or tensor names differ")
        n = 0
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.dtype != torch.float32 or y.dtype != torch.float32 or x.shape != y.shape:
                raise ValueError("adapter tensor dtype or shape mismatch")
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError("nonfinite adapter weights")
            if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                return False
            n += x.numel()
        if n != config["trainable"]:
            raise ValueError("incomplete adapter tensors")
    return True


def compare(audit_folder, serial, prefetch):
    audit = json.loads((audit_folder / "inputs.json").read_text())
    for key in ("tensors_sha256", "order_sha256"):
        if (not re.fullmatch("[0-9a-f]{64}", audit["serial"][key])
                or audit["serial"][key] != audit["prefetch"][key]):
            raise ValueError("CPU audit did not match")
    control, a, left = load(serial, audit, "serial")
    candidate, b, right = load(prefetch, audit, "prefetch")
    left_env = {**a["input_pipeline"], "mode": None}
    right_env = {**b["input_pipeline"], "mode": None}
    if control != candidate or left_env != right_env:
        raise ValueError("different training configurations")
    if a["metrics"] != b["metrics"] or not same_weights(left, right, control):
        raise ValueError("epoch metrics or adapter tensor bytes differ")
    return dict(serial_seconds=a["seconds"], prefetch_seconds=b["seconds"],
                speedup=a["seconds"] / b["seconds"], exact_metrics_and_weights=True,
                serial_inputs=a["input_timing"]["phases"], prefetch_inputs=b["input_timing"]["phases"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "serial", "prefetch"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.audit, args.serial, args.prefetch), indent=2))
