"""Run the frozen fields11 training procedure under strict Torch determinism."""
import json
import os
from pathlib import Path

import projection_reuse as reuse
from train_inputs import Inputs

WORKSPACE = ":4096:8"
REUSE_SCRIPT = "ccb1a5edb0c51a73bec90cc49ad581f3d5811c6b98299d12fdbcc5cfaeb859ec"
MODES = ("serial", "prefetch", "audit", "reuse")


def settings(torch):
    if (os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE
            or not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.backends.cudnn.benchmark or not torch.backends.cudnn.deterministic):
        raise ValueError("Require strict Torch algorithms, fixed cuBLAS workspace and deterministic cuDNN")
    return dict(workspace=WORKSPACE, strict=True, cudnn_benchmark=False, cudnn_deterministic=True,
                script=reuse.digest(__file__), projections=reuse.digest(reuse.__file__))


def files(folder, mode):
    if mode not in MODES:
        raise ValueError("Unknown strict experiment")
    names = ("audit.json",) if mode == "audit" else ("config.json", "training.json", "adapter.safetensors")
    return {name: reuse.digest(folder / name) for name in names}


def receipt(folder, mode, profile, config, audit=None):
    return dict(mode=mode, profile=profile, settings=config, files=files(folder, mode), audit=audit)


def check(folder, mode, profile, config, audit=None):
    expected = receipt(folder, mode, profile, config, audit)
    if json.loads((folder / "strict.json").read_bytes()) != expected:
        raise ValueError("Wrong strict mode, configuration or artifact")


def run(train, args):
    if (args.model != "base" or not (args.fields and args.full and args.rehearsal)
            or bool(args.audit_path) != (args.mode == "reuse")
            or reuse.digest(reuse.__file__) != REUSE_SCRIPT):
        raise ValueError("Requires the frozen full base fields11 experiment")
    torch = train.torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = settings(torch)
    profile = reuse.identity(train)
    reviewed = None
    if args.mode == "audit":
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        reuse.audit(args, train)
    else:
        if args.mode == "reuse":
            folder, reviewed = args.audit_path
            folder = Path(folder)
            check(folder, "audit", profile, config)
            provider = reuse.ReuseInputs(train, folder / "audit.json", reviewed)
        else:
            provider = Inputs(args.mode, torch)
        with provider as inputs:
            train.run(args, inputs)
        result = json.loads((args.out / "training.json").read_bytes())
        if (result["input_timing"]["order_sha256"] != reuse.ORDER
                or result["adapter_sha256"] != reuse.digest(args.out / "adapter.safetensors")
                or result["gpu_uuid"] != profile["gpu_uuid"] or result["steps"] != 3874
                or [r["targets"] for r in result["metrics"]] != [355383, 355383]):
            raise ValueError("Changed output, schedule, targets or device")
    if config != settings(torch):
        raise ValueError("Runtime changed")
    evidence = receipt(args.out, args.mode, profile, config, reviewed)
    with (args.out / "strict.json").open("x") as stream:
        print(json.dumps(evidence, allow_nan=False, sort_keys=True), file=stream)


def compare(cpu, serial, prefetch, audit=None, cached=None, reviewed=None):
    import compare_inputs
    import compare_reuse

    if reuse.digest(cpu / "inputs.json") != compare_reuse.INPUT_AUDIT:
        raise ValueError("Require the reviewed input verification")
    cfg = dict(workspace=WORKSPACE, strict=True, cudnn_benchmark=False, cudnn_deterministic=True,
               script=reuse.digest(__file__), projections=REUSE_SCRIPT)
    info = json.loads((serial / "training.json").read_bytes())
    profile = dict(runner=REUSE_SCRIPT, scripts=reuse.LEGACY, implementation=reuse.PADDLE,
                   gpu_uuid=info["gpu_uuid"], base_revision=info["base_revision"], order=reuse.ORDER)
    for path, mode in ((serial, "serial"), (prefetch, "prefetch")):
        check(path, mode, profile, cfg)
    report = dict(inputs=compare_inputs.compare(cpu, serial, prefetch))
    if any((audit, cached, reviewed)):
        if not all((audit, cached, reviewed)):
            raise ValueError("Supply all three projection inputs")
        check(audit, "audit", profile, cfg)
        check(cached, "reuse", profile, cfg, reviewed)
        report["projections"] = compare_reuse.compare(cpu, audit, reviewed, prefetch, cached)
    return report


def main():
    import train

    parser = train.arguments(__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--audit-path", nargs=2, metavar=("DIRECTORY", "REVIEWED_SHA256"))
    run(train, parser.parse_args())


if __name__ == "__main__":
    main()
