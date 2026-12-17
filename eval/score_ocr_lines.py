#!/usr/bin/env python3
"""Score complete bench_ocr runs on one render_ocr_lines manifest. Print only aggregates."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from gcer import levenshtein_ops, norm, seg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_ocr as bench

GRAPH_RUNNER = "27b4a23821fb147a3635fdbe8810bd50c68f3fff0b3ef1b8bcf7f972b1c82aba"
SPOTTING_RUNNER = "57413971bad265c7f5f0bacc8eb5e7f57cefc0e05b196ec7051d6438760554fb"
OFFSET_RUNNER = "b018fffbb8ac3cee2716cc6b8be7a170cd093e546c257304e86dcc6433432393"
CPU_RUNNER = "0fd229fbdb1f37fd3751af449fd8f748297a808c3839683227468a50b6f49011"
UNTRIMMED = "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7"  # 5ea3074
TRIMMED = "511bfd4720fd01fac3f1f833b71eb8cb724126ebb30d2692e9a1568e8eb9c6d5"  # f8c3cd8


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def check_batches(summary, rows, batches, trimmed):
    size = summary["batch_size"]
    if type(size) is not int or size < 1 or len(batches) != math.ceil(len(rows) / size):
        raise ValueError("Invalid batch size or count")
    for i, batch in enumerate(batches):
        chunk = rows[i * size:(i + 1) * size]
        if (type(batch["n"]) is not int or batch["n"] != len(chunk)
                or batch["tokens"] != sum(r["tokens"] for r in chunk)):
            raise ValueError("Unexpected batch boundaries or token totals")
        if not trimmed and batch["padded_input_width"] != max(r["prompt_tokens"] for r in chunk):
            raise ValueError("Inconsistent prompt lengths")
        for key in ("seconds", "generate_seconds"):
            t = batch[key]
            if type(t) not in (float, int) or not math.isfinite(t) or t <= 0:
                raise ValueError("Invalid batch timing")
        if batch["generate_seconds"] > batch["seconds"]:
            raise ValueError("Generation time exceeds total time")
    for k, value in bench.summarize(batches).items():
        if type(summary[k]) is not type(value) or not math.isclose(summary[k], value, rel_tol=1e-9):
            raise ValueError(f"Inconsistent benchmark statistic: {k}")


def graph_counts(rows, batches, size):
    """Reconstruct the cache lifetime using the pinned Transformers generation rules."""
    steps = []
    capacity = batch_size = 0
    # The warmup repeats the first batch with the same greedy settings. Assume
    # identical token lengths after checking its aggregate against that batch.
    for i in [0, *range(len(batches))]:
        batch = batches[i]
        required = max(512, batch["padded_input_width"] + bench.DECODE["max_new_tokens"] - 1)
        if batch["n"] != batch_size or required > capacity:
            steps.append(0)
            capacity, batch_size = required, batch["n"]
        # The prefill emits token 1. Shorter rows stay padded through the longest.
        chunk = rows[i * size:(i + 1) * size]
        steps[-1] += max(row["tokens"] for row in chunk) - 1
    # Two eager calls per cache precede the first capture and replay.
    return sum(n > 2 for n in steps), sum(max(0, n - 2) for n in steps)


def check_experiment(summary, rows, batches):
    pins = dict(torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1",
                text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24])
    if any(summary.get(key) != val for key, val in pins.items()):
        raise ValueError("Unexpected OCR cache experiment runtime")
    warmup = summary.get("warmup")
    if not isinstance(warmup, dict) or any(warmup.get(k) != batches[0][k]
                                           for k in ("n", "padded_input_width", "tokens")):
        raise ValueError("Warmup differs from first measured batch")
    if "decode_experiment" not in summary:  # Stock dynamic-cache control
        return
    info = summary["decode_experiment"]
    keys = {"strategy", "cache_floor", "captures", "replays", "script_sha256"}
    if (not isinstance(info, dict) or set(info) != keys
            or info["script_sha256"] != GRAPH_RUNNER or info["strategy"] not in ("static", "graph")
            or info["cache_floor"] != 512):
        raise ValueError("Unreviewed OCR cache experiment")
    captures, replays = info["captures"], info["replays"]
    graph = info["strategy"] == "graph"
    expected = graph_counts(rows, batches, summary["batch_size"]) if graph else (0, 0)
    if (type(captures) is not int or type(replays) is not int or (captures, replays) != expected
            or (graph and not replays)):
        raise ValueError("Invalid or unused CUDA graph counters")


def check_offsets(summary, batches, rows):
    import bench_ocr_offsets as offsets

    stats = summary["vision_offsets"]
    if (not isinstance(stats, dict) or set(stats) != {"forwards", "images", "patches", "projections",
                                                      "script_sha256", "model_source", "vision_utils"}
            or stats["script_sha256"] != OFFSET_RUNNER or stats["model_source"] != offsets.MODEL_SOURCE
            or stats["vision_utils"] != offsets.VISION_UTILS
            or any(type(stats[k]) is not int for k in ("forwards", "images", "patches", "projections"))
            or stats["forwards"] != len(batches) + 1 or stats["images"] != len(rows) + batches[0]["n"]
            or stats["projections"] not in (0, stats["forwards"]) or stats["patches"] < 4 * stats["images"]
            or stats["patches"] % 4):
        raise ValueError("Unexpected vision offsets or patch counts")


def check_cpu(summary, manifest, rows, batches):
    """Accept only the isolated workstation recipe. Never substitute it for a GPU control."""
    import bench_ocr_cpu as cpu

    fixed = dict(cpu.SOFTWARE, device="cpu", threads=cpu.THREADS, interop_threads=1,
                 batch_size=cpu.SIZE, text_attention="sdpa", vision_attention="sdpa",
                 mrope_section=[16, 24, 24], script_sha256=CPU_RUNNER, loader_sha256=UNTRIMMED)
    if "adapter_sha256" in summary:
        fixed["adapter_script"] = cpu.ADAPTER
    keys = set(fixed) | {"repo", "revision", "prompt", "decode", "seed", "dtype", "input_sha256",
                         "timestamp", "load_seconds", "peak_rss_kib", "empty", "truncated", "warmup",
                         *bench.summarize(batches)}
    if "adapter_sha256" in summary:
        keys.add("adapter_sha256")
    if (cpu.digest(cpu.__file__) != CPU_RUNNER or cpu.digest(bench.__file__) != UNTRIMMED
            or summary.keys() != keys or any(summary[k] != v for k, v in fixed.items())
            or type(summary["peak_rss_kib"]) is not int or summary["peak_rss_kib"] < 1
            or not math.isfinite(summary["load_seconds"]) or summary["load_seconds"] <= 0):
        raise ValueError("Unexpected workstation runtime")
    cpu.validate(manifest)
    fields = {"id", "img", "image_sha256", "engine", "revision", "hyp", "raw_hyp",
              "tokens", "prompt_tokens", "truncated"}
    if any(row.keys() != fields for row in rows):
        raise ValueError("Unexpected workstation record fields")
    warm = summary["warmup"]
    if (not isinstance(warm, dict) or any(warm.get(k) != batches[0][k]
                                         for k in ("n", "padded_input_width", "tokens"))
            or not 0 < warm["generate_seconds"] <= warm["seconds"] < math.inf):
        raise ValueError("Inconsistent workstation warmup")


def load_run(directory, manifest, *, allow_trimmed=False, allow_adapter=False, allow_experiment=False,
             adapter_parents=("v1",), spotting=False, allow_offsets=False, cpu=False, token_probe=False):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    rows = read_rows(directory / "predictions.jsonl")
    trimmed = summary["script_sha256"] == TRIMMED
    prompt, decode = bench.PROMPT, bench.DECODE
    if (("token_probe" in summary) != token_probe
            or token_probe and (cpu or trimmed or spotting or allow_experiment or allow_offsets)):
        raise ValueError("Expected a separate token diagnostic")
    if cpu:
        if (summary["script_sha256"] != CPU_RUNNER or spotting or allow_offsets
                or allow_experiment or allow_trimmed):
            raise ValueError("Expected a dedicated CPU run")
    elif spotting:
        if (summary["script_sha256"] != SPOTTING_RUNNER or summary.get("loader_sha256") != UNTRIMMED
                or summary["batch_size"] != 1 or "adapter_sha256" in summary or "decode_experiment" in summary):
            raise ValueError("Unexpected spotting run")
        prompt, decode = "Spotting:", dict(bench.DECODE, max_new_tokens=512)
    elif not trimmed and summary["script_sha256"] != UNTRIMMED:
        raise ValueError("Unreviewed OCR runner")
    if "vision_offsets" in summary and (not allow_offsets or trimmed or spotting or "adapter_sha256" in summary):
        raise ValueError("Unexpected vision offset experiment")
    if "decode_experiment" in summary and (not allow_experiment or trimmed or "adapter_sha256" in summary):
        raise ValueError("Unexpected OCR cache experiment")
    if trimmed and not allow_trimmed:
        raise ValueError("This scorer needs untrimmed text")
    if "adapter_sha256" in summary:
        if (not allow_adapter or summary["repo"] not in {bench.MODELS[k].repo for k in adapter_parents}
                or not isinstance(summary["adapter_sha256"], str)
                or not re.fullmatch("[a-f0-9]{64}", summary["adapter_sha256"])):
            raise ValueError("Unexpected adapter")
    if (summary["repo"], summary["revision"]) not in {(s.repo, s.revision) for s in bench.MODELS.values()}:
        raise ValueError("Unknown OCR snapshot")
    if (summary["prompt"] != prompt or summary["seed"] != bench.SEED
            or json.dumps(summary["decode"], sort_keys=True) != json.dumps(decode, sort_keys=True)
            or summary["dtype"] != "torch.bfloat16"):
        raise ValueError("Unexpected generation settings")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if summary["input_sha256"] != digest:
        raise ValueError("Wrong input manifest or image hashes")
    if not manifest or len(manifest) != summary["n"] or len({r["id"] for r in manifest}) != len(manifest):
        raise ValueError("Missing or duplicate reference items")
    for expected, row in zip(manifest, rows, strict=True):
        if any(expected[k] != row[k] for k in expected):
            raise ValueError("Changed input record or order")
        if row["engine"] != summary["repo"] or row["revision"] != summary["revision"]:
            raise ValueError("Inconsistent model")
        if (type(row["tokens"]) is not int or not 1 <= row["tokens"] <= decode["max_new_tokens"]
                or type(row["truncated"]) is not bool
                or (row["truncated"] and row["tokens"] != decode["max_new_tokens"])):
            raise ValueError("Invalid generation counters")
        if not trimmed and (type(row["prompt_tokens"]) is not int or row["prompt_tokens"] < 1
                            or row["hyp"] != row["raw_hyp"].strip()):
            raise ValueError("Inconsistent decoding")
    if (sum(r["truncated"] for r in rows) != summary["truncated"]
            or sum(not r["hyp"] for r in rows) != summary["empty"]
            or sum(r["tokens"] for r in rows) != summary["tokens"]):
        raise ValueError("Prediction totals disagree with the run summary")
    batches = read_rows(directory / "batches.jsonl")
    check_batches(summary, rows, batches, trimmed)
    if cpu:
        check_cpu(summary, manifest, rows, batches)
    if allow_experiment or spotting or allow_offsets or token_probe:
        check_experiment(summary, rows, batches)
    if "vision_offsets" in summary:
        check_offsets(summary, batches, rows)
    return summary, rows


def measure(row):
    ref, hyp = norm(row["ref"]), norm(row["hyp"])
    counts = Counter(n=1, empty=int(not hyp), truncated=int(row["truncated"]))
    if not ref:
        if row["split"] != "negative":
            raise ValueError("Unexpected empty reference")
        counts.update(nonempty=int(bool(hyp)), alphanumeric=int(any(c.isalnum() for c in hyp)))
        return counts
    if row["split"] == "negative":
        raise ValueError("Text-free control with text")
    counts["exact"] = int(ref == hyp)
    for unit, x, y in [("cp", ref, hyp), ("g", seg(ref), seg(hyp)), ("w", ref.split(), hyp.split())]:
        counts[unit + "_err"] = levenshtein_ops(x, y)[0]
        counts[unit + "_ref"] = len(x)
    # Ignore separators only for this diagnostic. Bengali and Latin digits stay distinct.
    digits = "".join(c for c in ref if c.isdecimal())
    actual = "".join(c for c in hyp if c.isdecimal())
    # Convert each digit separately so a dropped leading zero still counts.
    changed_values = [int(c) for c in digits] != [int(c) for c in actual]
    counts.update(digit_lines=int(bool(digits)), digit_changes=int(bool(digits) and digits != actual),
                  digit_value_changes=int(bool(digits) and changed_values),
                  invented_digits=int(not digits and bool(actual)))
    return counts


def score(rows, baseline=None):
    groups = defaultdict(Counter)
    if baseline is None:
        baseline = rows
    for row, control in zip(rows, baseline, strict=True):
        if row["id"] != control["id"] or row["image_sha256"] != control["image_sha256"]:
            raise ValueError("Unpaired controls")
        counts = measure(row)
        counts.update(changed_raw=int(row["raw_hyp"] != control["raw_hyp"]),
                      changed_normalized=int(norm(row["hyp"]) != norm(control["hyp"])))
        for group in ("all", row["language"], row["condition"]):
            groups[group].update(counts)
    return groups


def comparison_settings(summary, experimental):
    keys = ["prompt", "decode", "dtype", "input_sha256", "script_sha256"]
    if experimental:
        keys += ["repo", "revision", "batch_size", "gpu", "gpu_uuid", "torch",
                 "cuda", "transformers", "text_attention", "vision_attention"]
    return tuple(summary[k] for k in keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Directory with the original rendered manifest")
    parser.add_argument("runs", nargs="+", type=Path, help="List the reference run first")
    parser.add_argument("--experimental", action="store_true", help="Accept pinned graph/static runs")
    args = parser.parse_args()
    manifest = read_rows(args.input / "manifest.jsonl")
    baseline = settings = None
    results = []
    for run in args.runs:
        summary, rows = load_run(run, manifest, allow_experiment=args.experimental)
        current = comparison_settings(summary, args.experimental)
        if settings is not None and current != settings:
            parser.error("Incompatible inputs, runner, model, hardware or generation settings")
        settings = current
        result = dict(repo=summary["repo"], revision=summary["revision"],
                      batch_size=summary["batch_size"], metrics=score(rows, baseline))
        if "decode_experiment" in summary:
            result["decode_experiment"] = summary["decode_experiment"]
        results.append(result)
        if baseline is None:
            baseline = rows
    for result in results:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
