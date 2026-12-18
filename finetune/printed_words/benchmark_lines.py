"""Time bounded line preparation on the frozen robust-narrow development run."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

from ink import digest, manifest, require
import line_pipeline

INPUT = "cb262e2b84dd14ffca3644d4f43838f2699190d5c7953029012bb8cd99971601"
BASELINE = "b9c0481dc13485081eec545003c51ed2bcc4219d5c8489bbadb59566d28fa568"
PIPELINE = "716370e802c85120740502ab0aae4dd205a538bc0f4945ea9bf04d949f84eb69"
ORDER = (*line_pipeline.MODES, *reversed(line_pipeline.MODES))


def run(args):
    import read_cuts as trial
    from read_cuts import adaptive, observer, torch

    args.mask, args.head = "robust", "narrow"
    inputs = argparse.Namespace(tag=adaptive.TAG, mode="mask", batch=32, model_sha256=observer.MODEL,
                                input=args.input, input_sha256=INPUT, out=args.out)
    items = adaptive.validate(inputs)
    sources = trial.source_files()
    require(digest(Path(line_pipeline.__file__)) == PIPELINE, "Unreviewed measurement")
    args.out.mkdir(mode=0o700)
    stamp = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    model, device, proof, factory = trial.initialize(args)
    setup = time.monotonic() - start
    rows, profile = line_pipeline.collect(args.input, items, model, device, line_factory=factory,
                                          observe=observer.observe, synchronize=torch.cuda.synchronize,
                                          mode=args.mode, batch=32)
    path = args.out / "observations.jsonl"
    projection = observer.write_observations(path, rows)
    evidence = dict(tag="line-pipeline-1", script=digest(Path(__file__)), parent=observer.MODEL,
                    reader=trial.READER, head=args.head, mask=args.mask, proof=proof, scripts=sources,
                    gpu_name=torch.cuda.get_device_name(), gpu=str(torch.cuda.get_device_properties(0).uuid),
                    cuda=torch.version.cuda, torch=torch.__version__, seed=observer.SEED,
                    cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    matmul_tf32=torch.backends.cuda.matmul.allow_tf32, input_sha256=INPUT,
                    timestamp=stamp, profile=profile, setup_seconds=setup, n=len(items),
                    observations_sha256=digest(path), predictions_sha256=projection,
                    gaps=sum(len(r["gaps"]) for r in rows), regions=sum(len(r["words"]) for r in rows),
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with (args.out / "pipeline.json").open("xb") as out:
        out.write(observer.encode(evidence))
    print(digest(args.out / "pipeline.json"))


def check_profile(profile, mode, n, order):
    require(mode in ORDER and type(n) is int and n > 0, "Unknown pipeline or size")
    expected = dict(mode=mode, n=n, workers=int(mode != "serial"), lookahead_batches=int(mode != "serial"),
                    batch=32, ink_sha256=line_pipeline.INK, script_sha256=PIPELINE, order_sha256=order)
    encode = line_pipeline._encode
    require(encode({k: profile[k] for k in expected}) == encode(expected), "Changed execution settings")
    elapsed = profile["seconds"]
    times = profile["batch_seconds"]
    parts = [profile[k + "_seconds"] for k in ("prepare", "wait", "observe", "fill", "drain")]
    rss = [profile[k + "peak_process_rss_kib"] for k in ("initial_", "")]
    require(all(type(n) in (float, int) and 0 < n < math.inf for n in [elapsed, *times, *parts])
            and len(times) == math.ceil(n/32) and all(v <= elapsed for v in parts)
            and profile["fill_seconds"] <= profile["wait_seconds"]
            and profile["observe_seconds"] + profile["wait_seconds"] <= elapsed + 1e-9
            and math.isclose(math.fsum(times), elapsed, rel_tol=0, abs_tol=1e-9)
            and profile["lines_s"] == n / elapsed
            and all(type(v) is int for v in rss) and 0 < rss[0] <= rss[1], "Inconsistent timing or RSS")


def verify(args):
    from hashlib import sha256

    baseline = args.baseline / "summary.json"
    require(digest(baseline) == BASELINE and digest(Path(line_pipeline.__file__)) == PIPELINE,
            "Unreviewed development reference or timing code")
    control = json.loads(baseline.read_bytes())
    items = manifest(args.input, INPUT)
    order = sha256(line_pipeline._encode(dict(batch=32, items=items))).hexdigest()
    start = datetime.fromisoformat(control["timestamp"])
    groups = {mode: [] for mode in line_pipeline.MODES}
    manifests = set()
    for mode, folder in zip(ORDER, args.runs, strict=True):
        path = folder / "pipeline.json"
        require(not path.is_symlink() and not folder.is_symlink() and path.resolve() not in manifests,
                "Require six separate runs")
        manifests.add(path.resolve())
        data = json.loads(path.read_bytes())
        stamp = datetime.fromisoformat(data["timestamp"])
        require(start < stamp and data["tag"] == "line-pipeline-1" and data["script"] == digest(Path(__file__))
                and 0 < data["peak_allocated_mib"] <= data["peak_reserved_mib"] < math.inf
                and 0 < data["setup_seconds"] < math.inf, "Unreviewed run or order")
        start = stamp
        computed = line_pipeline.verify(args.baseline / "observations.jsonl", folder / "observations.jsonl", items)
        fixed = ("parent", "reader", "head", "mask", "proof", "scripts", "gpu_name", "gpu", "cuda", "torch",
                 "seed", "cudnn_benchmark", "cudnn_tf32", "matmul_tf32", "input_sha256", *computed)
        projection = lambda report: line_pipeline._encode({k: report[k] for k in fixed})
        require(projection(data) == projection(control) and all(data[k] == v for k, v in computed.items()),
                "Observation, device or source drift")
        p = data["profile"]
        check_profile(p, mode, len(items), order)
        times = sorted(p["batch_seconds"])
        groups[mode].append(dict(sha256=digest(path), seconds=p["seconds"], lines_s=p["lines_s"],
                                 prepare_s=p["prepare_seconds"], wait_s=p["wait_seconds"],
                                 observe_s=p["observe_seconds"], rss_kib=p["peak_process_rss_kib"],
                                 allocated=data["peak_allocated_mib"], reserved=data["peak_reserved_mib"],
                                 p50=times[math.ceil(.5 * len(times))-1], p95=times[math.ceil(.95 * len(times))-1]))
    pooled = {k: len(items) * len(v) / math.fsum(p["seconds"] for p in v) for k, v in groups.items()}
    print(json.dumps(dict(groups=groups, pooled_lines_s=pooled, baseline=BASELINE, **computed),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cmds = parser.add_subparsers(dest="action", required=True)
    collect = cmds.add_parser("run")
    for key in ("model", "weights", "input", "out"):
        collect.add_argument("--" + key, type=Path, required=True)
    collect.add_argument("--mode", choices=line_pipeline.MODES, required=True)
    check = cmds.add_parser("verify")
    check.add_argument("input", type=Path)
    check.add_argument("baseline", type=Path)
    check.add_argument("runs", type=Path, nargs=len(ORDER))
    args = parser.parse_args()
    (run if args.action == "run" else verify)(args)
