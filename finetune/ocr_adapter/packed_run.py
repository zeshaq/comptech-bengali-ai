"""Run a single gated step of the intact-batch experiment from a verified private bundle."""
import argparse
import json
import os
import sys
from pathlib import Path
import time

import packed_schedule as plan
from packed_schedule import canonical, require, verified


def bundle(root, expected):
    data = json.loads(verified(root / "bundle.json", expected))
    require(data["recipe"] == plan.identity() and data["archive"] == plan.ARCHIVE,
            "Unrecognized packed recipe")
    names = set(data["files"]) | {"bundle.json", "scripts", "finetune", "finetune/ocr_adapter"}
    actual = list(root.rglob("*"))
    require(not root.is_symlink() and not any(p.is_symlink() for p in actual)
            and {p.relative_to(root).as_posix() for p in actual} == names,
            "Unexpected bundle contents, links or bytecode")
    for path, pin in data["files"].items():
        verified(root / path, pin)
    return data


def cpu(args, info):
    import train
    import train_inputs

    require(train.torch.cuda.device_count() == 0, "Run the CPU audit without visible GPUs")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    result = train_inputs.audit(args, train)
    result.update(recipe=plan.identity(), cpu_bundle=args.bundle, seconds=time.monotonic() - start)
    order = plan.check_inputs(result, args.bundle, info["files"])
    with (args.out / "inputs.json").open("xb") as stream:
        stream.write(canonical(result))
    print(json.dumps(dict(inputs_sha256=plan.digest(canonical(result)), order=order,
                          tensors=result["prefetch"]["tensors_sha256"], seconds=result["seconds"])))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "audit", "control", "reuse", "compare"))
    parser.add_argument("--bundle", required=True, help="Reviewed SHA-256 of bundle.json")
    for name in ("lab", "data", "out", "cpu", "control", "cached"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--projections", nargs=2, metavar=("PRIVATE_DIR", "REVIEWED_AUDIT_SHA256"))
    args = parser.parse_args()
    require(sys.dont_write_bytecode, "Use python -B with the read-only bundle")
    info = bundle(Path(__file__).resolve().parents[2], args.bundle)
    require((args.mode == "cpu" and info["stage"] == "cpu") or
            (args.mode != "cpu" and info["stage"] == "gpu"), "Wrong bundle stage")
    needed = {"control", "cached"} if args.mode == "compare" else {"lab", "data", "out"}
    if args.mode != "cpu":
        needed.add("cpu")
    if args.mode in ("control", "reuse", "compare"):
        needed.add("projections")
    paths = ("lab", "data", "out", "cpu", "control", "cached", "projections")
    require({name for name in paths if getattr(args, name) is not None} == needed, "Unexpected stage arguments")
    args.model, args.rehearsal, args.full, args.fields = "base", True, True, True
    if args.mode == "cpu":
        cpu(args, info)
    else:
        import packed_gpu
        packed_gpu.run(args, info)


if __name__ == "__main__":
    main()
