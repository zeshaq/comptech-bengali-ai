"""Gates for the strict projection audit, paired training and CPU byte comparison."""
import json
import math
from pathlib import Path
import re

import packed_schedule as plan
from packed_schedule import ROOT, canonical, digest, require, verified

# Hash ordered identity/grid keys only. These disclose no image features.
# First uses the reviewed strict24 first pass. Second permutes complete
# batches as in packed_schedule.shuffle and appends the unchanged development keys.
FIRST = "288d1cf8b31ef71e1588241e2caeeed11939743a7f98337ab591528598d25631"
SECOND = "131725aa6eaf11a8ed2b92b60bdbdc02d392f5894badec5fe000e5f9a545d23e"
PAYLOAD = 10333882368
PADDLE = "29bc56d41c1741b79eb6b004587a6730ec9c1ffef0e6b651976e5fb0312b7467"


def check_plan(result):
    """Stricter than partial eligibility. Reject any changed slice, tail or original reshuffle."""
    require(digest(canonical(result["first"])) == FIRST
            and digest(canonical([r[0] for r in result["second"]])) == SECOND,
            "Unexpected first or second packed identities and grids")
    partial = {1936: 4, 1987: 1, 2050: 3}
    for i, (_, n, misses) in enumerate(result["second"]):
        require(type(n) is int and n == partial.get(i, 8) and type(misses) is int and misses == 0,
                "Changed projected bytes or batch size")
    expected = dict(storage_bytes=PAYLOAD, changed_images=0, training_hits=1937,
                    eligible_batches=2063, eligible_images=16488)
    require(all(type(result[k]) is int and result[k] == v for k, v in expected.items())
            and PAYLOAD <= 12 * 2**30 and re.fullmatch("[0-9a-f]{64}", result["encoded_sha256"])
            and type(result["seconds"]) in (float, int) and 0 < result["seconds"] < math.inf,
            "Invalid projection inventory or timing")


def profile(info, device):
    files = info["files"]
    scripts = {name: files[ROOT + name] for name in ("train.py", "train_inputs.py", "adapter.py")}
    scripts["bench_ocr.py"] = files["scripts/bench_ocr.py"]
    require(isinstance(device, str) and device, "Missing device identity")
    return dict(runner=files[ROOT + "projection_reuse.py"], scripts=scripts,
                implementation=PADDLE, base_revision=plan.PARENT, gpu_uuid=device,
                order=info["order"], recipe=plan.identity(), inputs_sha256=info["inputs_sha256"])


def receipt(folder, mode, info, bundle_sha, device, reviewed, create=False):
    """Check strict receipts and bind both training arms to the same approved projection audit."""
    import strict_training as strict

    cfg = dict(workspace=":4096:8", strict=True, cudnn_benchmark=False, cudnn_deterministic=True,
               script=info["files"][ROOT + "strict_training.py"],
               projections=info["files"][ROOT + "projection_reuse.py"])
    require(not folder.is_symlink() and not any(p.is_symlink() for p in folder.iterdir()), "Unexpected result link")
    strict.check(folder, mode, profile(info, device), cfg, reviewed if mode == "reuse" else None)
    evidence = canonical(dict(mode=mode, recipe=plan.identity(), bundle=bundle_sha, inputs=info["inputs_sha256"],
                              projections=reviewed, strict=strict.reuse.digest(folder / "strict.json")))
    path = folder / "packed.json"
    if create:
        with path.open("xb") as stream:
            stream.write(evidence)
    else:
        require(path.read_bytes() == evidence, "Wrong packed receipt or experiment")


def projection_gate(args, info, device=None, create=False):
    import projection_reuse as reuse

    if create:
        folder = args.out
        reviewed = reuse.digest(folder / "audit.json")
    else:
        folder, reviewed = args.projections
        folder = Path(folder)
    audit = json.loads(verified(folder / "audit.json", reviewed))
    if device is None:  # CPU comparison. Get the device from the reviewed audit.
        device = audit["profile"]["gpu_uuid"]
    reuse.validate_audit(audit, profile(info, device))
    receipt(folder, "audit", info, args.bundle, device, reviewed, create)
    return device, reviewed


def check_training(folder, info, device):
    """Check both arms against the recipe in addition to comparing them to each other."""
    report = json.loads((folder / "training.json").read_bytes())
    expected = dict(base_revision=plan.PARENT, repository="hasanmdsadadul/PaddleOCR-VL-1.6-Bangla",
                    torch="2.8.0+cu128", transformers="5.14.1", gpu="NVIDIA L40S", gpu_uuid=device,
                    seed=1217, batch=8, epochs=2, steps=3874, lr=.0002, rank=16,
                    examples=15492, trainable=2506752, recipe=plan.identity())
    require(all(report.get(k) == v for k, v in expected.items())
            and digest(canonical(report["sources"])) == plan.SOURCES
            and report["input_timing"]["order_sha256"] == info["order"]
            and [(m["targets"], m["paper_targets"]) for m in report["metrics"]] == [(355383, 256)] * 2,
            "Training disagrees with the intact-batch recipe")


def run(args, info):
    import compare_reuse
    import projection_reuse as reuse
    import strict_training as strict

    cpu = json.loads(verified(args.cpu / "inputs.json", info["inputs_sha256"]))
    require(plan.check_inputs(cpu, info["cpu_bundle"], info["files"]) == info["order"] == reuse.ORDER
            and info["inputs_sha256"] == reuse.INPUT_SHA == compare_reuse.INPUT_AUDIT
            and strict.REUSE_SCRIPT == info["files"][ROOT + "projection_reuse.py"],
            "Wrong reviewed CPU audit or bundle")

    if args.mode == "compare":
        device, reviewed = projection_gate(args, info)
        for mode, path in (("prefetch", args.control), ("reuse", args.cached)):
            receipt(path, mode, info, args.bundle, device, reviewed)
            check_training(path, info, device)
        result = compare_reuse.compare(args.cpu, Path(args.projections[0]), reviewed, args.control, args.cached)
        result.update(recipe=plan.identity(), bundle=args.bundle, audit_sha256=reviewed,
                      inputs_sha256=info["inputs_sha256"], cpu_seconds=cpu["seconds"],
                      with_both_audits_seconds=cpu["seconds"] + result["with_audit_seconds"])
        print(canonical(result).decode())
        return

    import train

    runtime = reuse.identity(train)
    device = runtime["gpu_uuid"]
    require(runtime == profile(info, device)
            and strict.Inputs("prefetch", train.torch).metadata() == cpu["prefetch"]["metadata"],
            "Different runtime, CPU settings or trainer")
    args.audit_path = None
    if args.mode == "audit":
        strict.run(train, args)
        _, pin = projection_gate(args, info, device, create=True)
        print("Reviewed CPU order, new projection audit SHA-256", pin)
        return

    _, reviewed = projection_gate(args, info, device)
    if args.mode == "control":
        args.mode = "prefetch"
    elif args.mode == "reuse":
        args.audit_path = args.projections
    else:
        raise ValueError("Unknown training mode")
    strict.run(train, args)
    check_training(args.out, info, device)
    receipt(args.out, args.mode, info, args.bundle, device, reviewed, create=True)
