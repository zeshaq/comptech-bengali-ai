"""Validate five v1 development runs and score the matched BPS fields locally.

Supply the four distinct checkpoint digests from the independent training
checks. Each run directory is named for its role and contains the original
three benchmark files. Only aggregates and provenance go to stdout.
"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from uuid import UUID

import bps_fields as fields
from score_ocr_lines import UNTRIMMED, bench, check_experiment, load_run

ADAPTERS = ("fields11-v1-small", "fields11-v1-full", "hand20-v1-small", "hand20-v1-full")
ROLES = ("v1", *ADAPTERS)
PAIRS = tuple((tag, "v1") for tag in ADAPTERS) + (
    ("hand20-v1-small", "fields11-v1-small"), ("hand20-v1-full", "fields11-v1-full"))
INPUT = "9a0f8298bc52823ab842375f47aab83e9758a37e41a5cf1294d13deebcb8a0e9"
PARENT = bench.MODELS["v1"]
SETTINGS = dict(repo=PARENT.repo, revision=PARENT.revision, batch_size=8, gpu="NVIDIA L40S",
                torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1", dtype="torch.bfloat16",
                text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24],
                prompt=bench.PROMPT, decode=bench.DECODE, seed=bench.SEED, script_sha256=UNTRIMMED)
TIMING = ("n", "batches", "tokens", "load_seconds", "seconds", "generate_seconds", "images_per_second",
          "tokens_per_second", "batch_p50_seconds", "batch_p95_seconds", "peak_allocated_mib", "peak_reserved_mib")
FILES = ("summary.json", "batches.jsonl", "predictions.jsonl")


def validate_pins(pins):
    if (set(pins) != set(ADAPTERS)
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in pins.values())
            or len(set(pins.values())) != len(ADAPTERS)):
        raise ValueError("Supply four distinct verified adapter SHA-256 digests by role")


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def arm(folder, items, pin):
    """Keep the standard benchmark checks and require the exact stock or adapter role."""
    hashes, batches = {}, []
    for name in FILES:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or linked run file")
        raw = path.read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        # Reject ambiguous documents before the shared loader reads them.
        for record in ([raw] if name == "summary.json" else raw.splitlines()):
            item = json.loads(record, object_pairs_hook=unique)
            if name == "batches.jsonl":
                batches.append(item)
    info, rows = load_run(folder, items, allow_adapter=pin is not None, adapter_parents=("v1",))
    expected = dict(SETTINGS, input_sha256=INPUT)
    if pin is not None:
        expected["adapter_sha256"] = pin
    keys = {*expected, *TIMING, "empty", "truncated", "warmup", "timestamp", "gpu_uuid"}
    if (info.keys() != keys or any(type(info[k]) is not type(v) or info[k] != v for k, v in expected.items())
            or datetime.fromisoformat(info["timestamp"]).tzinfo is None):
        raise ValueError("Unexpected BPS fields model, adapter, input, settings or timestamp")
    device = info["gpu_uuid"]
    if not isinstance(device, str) or str(UUID(device)) != device or not UUID(device).int:
        raise ValueError("Invalid L40S UUID")
    check_experiment(info, rows, batches)
    warmup = info["warmup"]
    values = [info[k] for k in TIMING] + [warmup["generate_seconds"], warmup["seconds"]]
    if (any(type(v) not in (float, int) or not 0 < v < math.inf for v in values)
            or info["peak_allocated_mib"] > info["peak_reserved_mib"]
            or warmup["generate_seconds"] > warmup["seconds"]):
        raise ValueError("Invalid BPS fields resource counters")
    output = {"engine", "revision", "raw_hyp", "hyp", "tokens", "prompt_tokens", "truncated"}
    if any(row.keys() != item.keys() | output or (row["tokens"] == 1 and row["raw_hyp"])
           for row, item in zip(rows, items, strict=True)):
        raise ValueError("Unexpected prediction fields or one-token response")
    runtime = {k: info[k] for k in TIMING}
    return dict(adapter_sha256=pin, runtime=runtime, gpu_uuid_sha256=sha256(device.encode()).hexdigest(),
                timestamp=info["timestamp"], file_sha256=hashes), rows


def score(stage, root, pins):
    validate_pins(pins)
    if (root.is_symlink() or any((root / tag).is_symlink() for tag in ROLES)
            or {p.name for p in root.iterdir() if p.is_dir()} != set(ROLES)):
        raise ValueError("Expected exactly five BPS fields role directories")
    items, refs = fields.load(stage)
    if (sha256(json.dumps(items, sort_keys=True).encode()).hexdigest() != INPUT
            or sha256(Path(bench.__file__).read_bytes()).hexdigest() != UNTRIMMED):
        raise ValueError("Changed BPS fields input or benchmark script")
    runs, predictions, paired = {}, {}, {}
    for tag in ROLES:
        runs[tag], predictions[tag] = arm(root / tag, items, pins.get(tag))
    if len({tuple(r["prompt_tokens"] for r in rows) for rows in predictions.values()}) != 1:
        raise ValueError("Different prompt lengths across BPS fields runs")
    runs["v1"]["counts"] = fields.score(refs, predictions["v1"])["counts"]
    for candidate, control in PAIRS:
        result = fields.score(refs, predictions[candidate], baseline=predictions[control])
        runs[candidate]["counts"] = result["counts"]
        paired[candidate + "_vs_" + control] = result["paired"]
    return dict(settings=SETTINGS, input_sha256=INPUT, manifest_sha256=fields.MANIFEST,
                references_sha256=fields.REFERENCES, runs=runs, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", type=Path)
    parser.add_argument("runs", type=Path)
    for tag in ADAPTERS:
        parser.add_argument("--" + tag, dest=tag, required=True, action="append", metavar="SHA256")
    args = parser.parse_args()
    if any(len(vars(args)[tag]) != 1 for tag in ADAPTERS):
        parser.error("Supply each role once")
    pins = {tag: vars(args)[tag][0] for tag in ADAPTERS}
    print(json.dumps(score(args.stage, args.runs, pins), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
