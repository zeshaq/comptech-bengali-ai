"""Strength37. A single pinned v1 development run with a fresh, in-memory LoRA merge."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import bench_ocr as bench

TRAINING = "ce8e60b567a48503c819d246e35e1e03a4748adc2e4ab603d172f87408ad57ad"
ADAPTER = "ea8e187ff83c729d631b3a6c0682364d77fd76e2f6a1c39ad0268f9c1521eeeb"
DEVICE = "0dace1dc878e2bea292c42edba33fdae45591d930f995aa53f1b139b2c4d88fb"
ADAPTER_CODE = "7dbeb29802d3e68345a18f59c663e966a4a3106d125180be8ade765997867def"
BENCH_CODE = "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7"
INPUTS = {
    "bn": "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521",
    "bps": "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff",
    "print": "a2d0a196440ea28535cc462529ee91809bd39870b69eafdb3ff040e4bf124816",
    "paper": "7228779cdeefbbb2dbdeba92b04e4fcb340bb66dd1259b1dcab578d1dfbfb2b3",
    "contrast": "5bebc480038a1d5eda78a09e0d7ba50b7fe58a9859c7cbaffcd624701c6cce1c",
}
QUARTERS = range(5)
FILES = ("summary.json", "predictions.jsonl", "batches.jsonl")
PARENT = bench.MODELS["v1"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(), "expected regular file")
    return sha256(path.read_bytes()).hexdigest()


def encode(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True) + "\n").encode()


def plan(split, quarter):
    """Bind both endpoint controls to the same reviewed adapter, including the unused zero control."""
    require(type(quarter) is int and quarter in QUARTERS and split in INPUTS, "unknown coefficient or input")
    require(digest(bench.__file__) == BENCH_CODE and digest(HERE / "adapter.py") == ADAPTER_CODE,
            "unreviewed inference code")
    return dict(study="strength37", split=split, manifest_sha256=INPUTS[split], numerator=quarter, denominator=4,
                parent=PARENT.revision, snapshot_sha256=PARENT.digest, adapter_sha256=ADAPTER,
                training_sha256=TRAINING, runner_sha256=digest(__file__), bench_sha256=BENCH_CODE,
                adapter_script_sha256=ADAPTER_CODE, gpu_uuid_sha256=DEVICE, tf32_matmul=False,
                method="stock" if quarter == 0 else "standard" if quarter == 4 else "partial",
                fp32_multiplier=quarter / 2, merged_projections=72 if quarter else 0)


def verify_adapter(directory):
    report = directory / "training.json"
    path = directory / "adapter.safetensors"
    require(digest(report) == TRAINING and digest(path) == ADAPTER, "wrong adapter or original training report")
    meta = json.loads(report.read_bytes())
    require(meta["adapter_sha256"] == ADAPTER and meta["base_revision"] == PARENT.revision
            and meta["repository"] == PARENT.repo and "vision_tail" not in meta and meta["rank"] == 16
            and sha256(meta["gpu_uuid"].encode()).hexdigest() == DEVICE, "unexpected training metadata")
    return path


def fingerprint(model, adapter):
    """Hash only the 72 ordered BF16 projection weights, including shapes. Never persist tensors."""
    import torch

    h = sha256()
    for attention, name in adapter.projections(model, False):
        layer = getattr(attention, name)
        require(isinstance(layer, torch.nn.Linear) and layer.weight.dtype == torch.bfloat16,
                "expected bare BF16 projection")
        w = layer.weight.detach().contiguous()
        h.update(encode([name, list(w.shape)]))
        h.update(w.view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def partial(model, directory, quarter):
    """Follow adapter.merge through the validated FP32 up @ down product. Scale before the BF16 copy."""
    import adapter
    import torch
    from safetensors import safe_open

    require(type(quarter) is int and 0 < quarter < 4, "expected an interior quarter")
    with safe_open(directory / "adapter.safetensors", framework="pt", device="cpu") as source:
        require(source.metadata() == dict(base_revision=PARENT.revision, format="ocr-lora-1"),
                "unexpected adapter metadata")
        params = adapter.attach(model)
        require(len(params) == 144 and set(params) == set(source.keys()), "wrong projection keys")
        for key, param in params.items():
            tensor = source.get_tensor(key)
            require(tensor.shape == param.shape and tensor.dtype == torch.float32 and torch.isfinite(tensor).all(),
                    "invalid adapter tensor")
            param.copy_(tensor)
    for attention, name in adapter.projections(model, False):
        wrapper = getattr(attention, name)
        weight = wrapper.base.weight
        update = wrapper.up @ wrapper.down
        require(update.dtype == torch.float32, "expected FP32 matrix product")
        weight.copy_(weight.float() + (quarter / 2) * update)
        require(torch.isfinite(weight).all(), "nonfinite merged weight")
        setattr(attention, name, wrapper.base)


def merge(model, directory, split, quarter):
    import adapter
    import torch

    proof = plan(split, quarter)
    require(Path(adapter.__file__).resolve() == HERE / "adapter.py" and not model.training
            and not getattr(model, "_ocr_adapter_attached", False), "require a fresh evaluation model")
    verify_adapter(directory)
    require(not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision() == "highest"
            and os.getenv("NVIDIA_TF32_OVERRIDE") in (None, "0"), "require FP32 matmul without TF32")
    start = fingerprint(model, adapter)
    with torch.no_grad():
        if quarter == 4:
            require(adapter.merge(model, directory, PARENT.revision) == {"adapter_sha256": ADAPTER},
                    "unexpected full merge")
        elif quarter:
            partial(model, directory, quarter)
    end = fingerprint(model, adapter)
    require((start == end) == (quarter == 0), "unexpected weight change")
    return dict(proof, initial_sha256=start, merged_sha256=end)


def run(args):
    import torch
    import transformers

    plan(args.split, args.quarter)
    require(os.getenv("HF_HUB_OFFLINE") == "1" and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == "NVIDIA L40S" and torch.__version__ == "2.8.0+cu128"
            and torch.version.cuda == "12.8" and transformers.__version__ == "5.14.1"
            and sha256(str(torch.cuda.get_device_properties(0).uuid).encode()).hexdigest() == DEVICE,
            "wrong offline lab device or runtime")
    require(digest(args.input / "manifest.jsonl") == INPUTS[args.split], "wrong development manifest")
    require(not args.out.is_symlink() and not args.out.exists()
            and not any((p / ".git").exists() for p in args.out.resolve().parents), "use fresh private output")
    proof = {}

    def adapt(model):
        proof.update(merge(model, args.adapter, args.split, args.quarter))
        meta = dict(lora_quarter=args.quarter, strength_sha256=sha256(encode(proof)).hexdigest())
        if args.quarter:
            meta["adapter_sha256"] = ADAPTER
        return meta

    args.model, args.limit, args.batch_size = "v1", None, 8
    bench.run(args, adapt=adapt)
    files = {name: digest(args.out / name) for name in FILES}
    with (args.out / "merge.json").open("xb") as f:
        f.write(encode(dict(proof=proof, files=files)))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("lab", "input", "out", "adapter"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=INPUTS, required=True)
    parser.add_argument("--quarter", type=int, choices=QUARTERS, required=True)
    run(parser.parse_args())
