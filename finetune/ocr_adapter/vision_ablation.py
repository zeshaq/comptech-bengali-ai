"""Offline branch ablation of the locked full vision12 LoRA. No weight files are written."""
import argparse
from array import array
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = "1429249a4aff1455812af052e58701cf2462684c"
DEVICE = "0dace1dc878e2bea292c42edba33fdae45591d930f995aa53f1b139b2c4d88fb"
TRAINING = "68df1e0e340494a9ad0e918a2381ff4b6bfc539d64aa03f618bf377991e8c801"
ADAPTER = "fd517ae9645b6ad899aebee740811ad5936228823f6391e6f8655287cab534fe"
PADDLE = "29bc56d41c1741b79eb6b004587a6730ec9c1ffef0e6b651976e5fb0312b7467"
MERGE = "7dbeb29802d3e68345a18f59c663e966a4a3106d125180be8ade765997867def"
BENCH = "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7"
BRANCHES = {"none": (), "text": ("text",), "visual": ("visual",), "full": ("text", "visual")}
# Size, raw development manifest, and ordered input digest from the two historical endpoints.
SPLITS = {
    "bn": (499, "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521",
           "1c9c9dd42f06bdd13f93333f0728e15fc68642eb1dd380952fb43d95138702c2"),
    "bps": (401, "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff",
            "9f2a352f60338536154af59608c0b95edd5dba165831763f187be3bbe57d0118"),
    "print": (128, "a2d0a196440ea28535cc462529ee91809bd39870b69eafdb3ff040e4bf124816",
              "0b661a7f76424fc1a42a588c293dc77c168be1b1d9db3fa06fc0c1ed59a89ee3"),
    "paper": (96, "7228779cdeefbbb2dbdeba92b04e4fcb340bb66dd1259b1dcab578d1dfbfb2b3",
              "83d31385233a94a2ba407486610c91e6b50a4846aae8b4991790bbcfa4bc7daf"),
    "contrast": (192, "5bebc480038a1d5eda78a09e0d7ba50b7fe58a9859c7cbaffcd624701c6cce1c",
                 "32daeec9f70ec101c2469d7d946774a13f8ee90016f7bd703951e4a788ad9064"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pack(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def read(path):
    require(path.is_file() and not path.is_symlink(), "expected regular evidence file")
    return path.read_bytes()


def digest(data):
    return sha256(data).hexdigest()


def matrices():
    """All 88 base projection names with side, output width and input width."""
    table = {}
    for i in range(18):
        prefix = f"model.language_model.layers.{i}.self_attn."
        for key, out, width in (("q_proj", 2048, 1024), ("k_proj", 256, 1024),
                                ("v_proj", 256, 1024), ("o_proj", 1024, 2048)):
            table[prefix + key] = ("text", out, width)
    for i in range(23, 27):
        prefix = f"model.visual.vision_model.encoder.layers.{i}.self_attn."
        for key in ("q_proj", "k_proj", "v_proj", "out_proj"):
            table[prefix + key] = ("visual", 1152, 1152)
    return table


def shapes():
    return {name + suffix: shape for name, (_, out, width) in matrices().items()
            for suffix, shape in ((".down", [16, width]), (".up", [out, 16]))}


def inventory(raw):
    """Inspect the already checksum-verified Safetensors bytes on a CPU with the standard library."""
    length = int.from_bytes(raw[:8], "little")
    require(0 < length < len(raw)-8 and length % 8 == 0, "invalid adapter header")
    header = json.loads(raw[8:8+length])
    require(header.pop("__metadata__") == dict(format="ocr-lora-vision4-1", base_revision=BASE)
            and header.keys() == shapes().keys(), "unexpected format or missing tensors")
    body = memoryview(raw)[8+length:]
    entries, offset = {}, 0
    expected = shapes()
    for name, data in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        shape = expected[name]
        end = offset + 4 * math.prod(shape)
        require(pack(data) == pack(dict(dtype="F32", shape=shape, data_offsets=[offset, end])),
                "wrong adapter shape, dtype or offset")
        payload = body[offset:end]
        values = array("f")
        values.frombytes(payload)
        if sys.byteorder != "little":
            values.byteswap()
        require(len(payload) == end-offset and all(map(math.isfinite, values)), "invalid parameter data")
        entries[name] = dict(shape=shape, sha256=digest(payload))
        offset = end
    require(offset == len(body) == 3096576*4, "unexpected adapter size")
    return entries


def lock_record(entries):
    require(entries.keys() == shapes().keys(), "unknown tensor inventory")
    for name, shape in shapes().items():
        item = entries[name]
        require(item.keys() == {"shape", "sha256"} and pack(item["shape"]) == pack(shape)
                and re.fullmatch("[0-9a-f]{64}", item["sha256"]), "invalid tensor identity")
    return dict(study="branch36", revision=BASE, training_sha256=TRAINING, adapter_sha256=ADAPTER,
                runner_sha256=digest(read(Path(__file__))), adapter_script=MERGE, benchmark=BENCH,
                gpu_uuid_sha256=DEVICE, model_source=PADDLE, dtype="F32", tensors=entries)


def lock(directory):
    training = read(directory / "training.json")
    raw = read(directory / "adapter.safetensors")
    require(digest(training) == TRAINING and digest(raw) == ADAPTER, "wrong training or adapter file")
    meta = json.loads(training)
    require(meta["vision_tail"] is True and meta["adapter_sha256"] == ADAPTER and meta["base_revision"] == BASE
            and digest(meta["gpu_uuid"].encode()) == DEVICE and meta["scripts"]["adapter.py"] == MERGE
            and meta["scripts"]["bench_ocr.py"] == BENCH, "unverified training record")
    return lock_record(inventory(raw))


def weights(branch, evidence):
    """Verify every rollback and summarize both matrix sets without exporting tensor data."""
    targets = matrices()
    require(branch in BRANCHES and evidence.keys() == targets.keys(), "missing matrix or branch")
    result = {}
    for side in ("text", "visual"):
        enabled = side in BRANCHES[branch]
        rows = {name: evidence[name] for name, spec in targets.items() if spec[0] == side}
        for row in rows.values():
            require(row.keys() == {"before", "joint", "applied"}
                    and all(re.fullmatch("[0-9a-f]{64}", v) for v in row.values())
                    and row["before"] != row["joint"]
                    and row["applied"] == row["joint" if enabled else "before"], "wrong active projection")
        hashes = {key: digest(pack({k: row[key] for k, row in rows.items()}))
                  for key in ("before", "joint", "applied")}
        result[side] = dict(active=enabled, matrices=len(rows), **hashes)
    return result


def check_eval(model):
    text = model.model.language_model.layers
    visual = model.model.visual.vision_model.encoder.layers
    require(len(text) == 18 and len(visual) == 27, "changed parent layer counts")
    for layer in [*text, *visual]:
        attention = layer.self_attn
        probability = getattr(attention, "attention_dropout", None)
        require(type(probability) in (int, float) and probability == 0
                and attention.config._attn_implementation == "sdpa", "unexpected attention or dropout")
    for module in model.modules():
        require(not module.training, "module in training mode")
        if "dropout" in type(module).__name__.lower():
            require(getattr(module, "p", None) == 0, "nonzero dropout module")


def profile(branch, split, lock_sha, evidence):
    return dict(study="branch36", branch=branch, split=split, runner_sha256=digest(read(Path(__file__))),
                lock_sha256=lock_sha, weights_sha256=digest(pack(evidence)), sides=weights(branch, evidence),
                eval_only=True, attention_dropout=0, training_modules=0, device="cuda:0")


def merge(model, directory, branch, adapter, torch):
    """Apply the pinned merge once, then restore exact BF16 originals only on inactive targets."""
    require(branch in BRANCHES and not getattr(model, "_ocr_adapter_attached", False), "fresh model required")
    check_eval(model)
    targets = matrices()
    original, layers, evidence = {}, {}, {}

    def stamp(tensor):
        require(torch.isfinite(tensor).all().item(), "nonfinite projection")
        return digest(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())

    with torch.no_grad():
        for name, (side, out, width) in targets.items():
            layer = model.get_submodule(name)
            weight = layer.weight
            require(isinstance(layer, torch.nn.Linear) and tuple(weight.shape) == (out, width)
                    and weight.dtype == torch.bfloat16 and str(weight.device) == "cuda:0",
                    "changed projection shape, dtype or device")
            layers[name] = layer
            saved = weight.detach().to("cpu", copy=True)
            evidence[name] = dict(before=stamp(saved))
            if side not in BRANCHES[branch]:
                original[name] = saved
        require(len({v.weight.data_ptr() for v in layers.values()}) == len(targets), "shared target matrices")
        require(adapter.merge(model, directory, BASE) == dict(adapter_sha256=ADAPTER), "unverified joint merge")
        for name, layer in layers.items():
            require(model.get_submodule(name) is layer, "unremoved adapter wrapper")
            evidence[name]["joint"] = stamp(layer.weight)
        for name, saved in original.items():
            layers[name].weight.copy_(saved)
        for name, layer in layers.items():
            evidence[name]["applied"] = stamp(layer.weight)
    check_eval(model)
    weights(branch, evidence)
    return evidence


def run(args):
    require(digest(pack(lock(args.adapter))) == args.lock_sha256, "lock changed before launch")
    require(digest(read(args.input / "manifest.jsonl")) == SPLITS[args.split][1], "unapproved development split")
    here = Path(__file__).resolve().parent
    benchmark = ROOT / "scripts/bench_ocr.py"
    require(digest(read(benchmark)) == BENCH and digest(read(here / "adapter.py")) == MERGE,
            "unexpected source bundle")
    sys.path.insert(0, str(benchmark.parent))
    import adapter
    import bench_ocr as bench
    import torch
    import transformers
    from transformers.models.paddleocr_vl import modeling_paddleocr_vl

    require(Path(adapter.__file__).resolve() == here / "adapter.py" and Path(bench.__file__).resolve() == benchmark
            and bench.MODELS["base"].revision == BASE and digest(read(Path(modeling_paddleocr_vl.__file__))) == PADDLE,
            "unexpected imports")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and digest(str(torch.cuda.get_device_properties(0).uuid).encode()) == DEVICE
            and torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8"
            and transformers.__version__ == "5.14.1", "wrong GPU or inference runtime")
    args.batch_size, args.limit, args.model = 8, None, "base"
    evidence = {}

    def adapt(model):
        evidence.update(merge(model, args.adapter, args.branch, adapter, torch))
        return dict(adapter_sha256=ADAPTER, vision_ablation=profile(args.branch, args.split,
                                                                   args.lock_sha256, evidence))

    bench.run(args, adapt=adapt)
    (args.out / "summary.json").rename(args.out / "branch-summary.json")
    files = {name: digest(read(args.out / name))
             for name in ("branch-summary.json", "batches.jsonl", "predictions.jsonl")}
    with (args.out / "branch.json").open("xb") as output:
        output.write(pack(dict(weights=evidence, files=files)))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("lock", "run"):
        sub = actions.add_parser(action, allow_abbrev=False)
        sub.add_argument("--adapter", type=Path, required=True)
        if action == "run":
            for key in ("lab", "input", "out"):
                sub.add_argument("--" + key, type=Path, required=True)
            sub.add_argument("--lock-sha256", required=True)
            sub.add_argument("--branch", choices=BRANCHES, required=True)
            sub.add_argument("--split", choices=SPLITS, required=True)
    args = parser.parse_args()
    if args.action == "lock":
        sys.stdout.buffer.write(pack(lock(args.adapter)))
    else:
        run(args)


if __name__ == "__main__":
    main()
