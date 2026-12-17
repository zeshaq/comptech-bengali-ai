"""Validate projected-feature parity and summarize the fixed CPU boundary experiments."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path

import handwriting_schedule as bn
import score_ocr_lines as ocr
import bench_ocr_offsets as runner

PRINT = "a2d0a196440ea28535cc462529ee91809bd39870b69eafdb3ff040e4bf124816"
MODES = ("dynamic", "offsets", "projector", "graph", "graph-offsets", "graph-projector")


def data(source, kind):
    if kind == "bn":
        refs = bn.source_rows(source)
        rows = [bn.blind(r["image_sha256"]) for r in refs]
        if bn.digest(bn.encode(rows)) != bn.ORDERS["original"]:
            raise ValueError("Different BN order")
        return refs, rows, 8, ocr.bench.MODELS["v1"]
    if kind != "print" or runner.digest(source / "manifest.jsonl") != PRINT:
        raise ValueError("Unknown development manifest")
    rows = ocr.bench.load_records(source)
    return rows, rows, 16, ocr.bench.MODELS["base"]


def validate_audit(audit, manifest, size, snapshot, projector):
    batches = math.ceil(len(manifest) / size)
    pins = dict(revision=snapshot.revision, gpu="NVIDIA L40S", seed=ocr.bench.SEED,
                n=len(manifest), batch_size=size, torch="2.8.0+cu128", cuda="12.8",
                transformers="5.14.1", vision_attention="sdpa", dtype="torch.bfloat16",
                model_source=runner.MODEL_SOURCE, vision_utils=runner.VISION_UTILS,
                script_sha256=ocr.OFFSET_RUNNER, loader_sha256=ocr.UNTRIMMED,
                input_sha256=sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest())
    if (not audit.get("gpu_uuid") or any(audit.get(k) != v for k, v in pins.items())
            or audit["projector"] is not projector or len(bytes.fromhex(audit["feature_sha256"])) != 32
            or any(type(audit[k]) is not int or audit[k] <= 0 or audit[k] % 4
                   for k in ("patches", "warmup_patches"))
            or audit["warmup_patches"] < 4 * min(size, len(manifest))
            or audit["patches"] - audit["warmup_patches"] < 4 * max(0, len(manifest) - size)):
        raise ValueError("Unexpected feature audit or runtime")
    seconds = {}
    for key in ("stock", "offsets"):
        values = audit["seconds"][key]
        if len(values) != batches or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0
                                         for v in values):
            raise ValueError("Unexpected feature timings")
        seconds[key] = sum(values)
    return seconds


def audits(folder, manifest, size, snapshot):
    checks = {}
    baseline = None
    for name in ("offsets", "projector"):
        item = json.loads((folder / ("audit-" + name) / "audit.json").read_bytes())
        checks[name] = validate_audit(item, manifest, size, snapshot, name == "projector")
        evidence = {k: item[k] for k in ("feature_sha256", "patches", "warmup_patches", "gpu_uuid")}
        if baseline is None:
            baseline = evidence
        elif baseline != evidence:
            raise ValueError("Feature bytes, patch counts or GPU changed between audits")
    return dict(baseline, timings=checks)


def validate_mode(mode, summary, evidence, size, snapshot):
    stats = summary.get("vision_offsets")
    cache = summary.get("decode_experiment", {}).get("strategy", "dynamic")
    if (mode not in MODES or summary["gpu"] != "NVIDIA L40S" or summary["gpu_uuid"] != evidence["gpu_uuid"]
            or summary["revision"] != snapshot.revision or summary["batch_size"] != size
            or cache != ("graph" if mode.startswith("graph") else "dynamic")
            or (stats is not None) != mode.endswith(("offsets", "projector"))):
        raise ValueError("Wrong cache, variant, device, model or batch size")
    allocated, reserved = summary["peak_allocated_mib"], summary["peak_reserved_mib"]
    if (any(type(x) not in (float, int) for x in (allocated, reserved))
            or not 0 < allocated <= reserved < math.inf):
        raise ValueError("Invalid memory measurements")
    if stats and (stats["patches"] != evidence["patches"] + evidence["warmup_patches"]
                  or bool(stats["projections"]) != mode.endswith("projector")):
        raise ValueError("Patch count or projector mode differs from the feature audit")


def comparison(trials, control, count):
    """A changed answer or stopping counter in any pass invalidates the speed comparison."""
    if len(trials) != 2 or len(control) != 2:
        raise ValueError("Expected two passes per arm")
    parity = len({t["output_sha256"] for t in trials + control}) == 1
    seconds = sum(t["seconds"] for t in trials)
    return dict(trials=trials, rate=2 * count / seconds, matches_cache_control=parity,
                matched_speedup=sum(t["seconds"] for t in control) / seconds if parity else None)


def check_order(results):
    order = [results[mode]["trials"][i] for i in (0, 1) for mode in (MODES if i == 0 else MODES[::-1])]
    times = [datetime.fromisoformat(entry["timestamp"]) for entry in order]
    if any(t.utcoffset() is None for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Expected two distinct, reverse-order sweeps")


def compare(source, kind, folder, audit_only=False):
    refs, rows, size, snapshot = data(source, kind)
    evidence = audits(folder, rows, size, snapshot)
    if audit_only:
        return evidence
    results = {}
    control = None
    for mode in MODES:
        trials = []
        for index in (1, 2):
            run = folder / f"{index}-{mode}"
            meta, answers = ocr.load_run(run, rows, allow_experiment=True, allow_offsets=True)
            validate_mode(mode, meta, evidence, size, snapshot)
            output_hash = runner.digest(run / "predictions.jsonl")
            if control is None:
                control = answers
            if kind == "bn":
                metrics = bn.measure(refs, answers, control)
            else:
                metrics = ocr.score(answers, control)["all"]
            trials.append(dict(output_sha256=output_hash, metrics=metrics,
                               **{k: meta[k] for k in ("timestamp", "seconds", "generate_seconds", "tokens", "empty",
                                                       "truncated", "batch_p95_seconds", "peak_allocated_mib",
                                                       "peak_reserved_mib")}))
        same_cache = "graph" if mode.startswith("graph") else "dynamic"
        control_trials = results[same_cache]["trials"] if mode != same_cache else trials
        results[mode] = comparison(trials, control_trials, len(rows))
    check_order(results)
    return dict(audit=evidence, runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("kind", choices=("bn", "print"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.source, args.kind, args.folder, args.audit_only), indent=2))
