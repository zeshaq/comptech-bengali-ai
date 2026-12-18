"""Benchmark pinned Gemma 4 releases offline. See README.md for lab isolation."""

import argparse
import json
import re
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from cases import SPLITS
from inference import ENGINES, decode
from score import (BATCH_SIZES, SCORER, case_fingerprint, decoding, fingerprint,
                   summarize, validate_settings)
from snapshot import CHECKPOINTS, verify


def prompt_ids(tokenizer, text):
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, enable_thinking=False,
        add_generation_prompt=True, return_dict=True,
    )
    return result["input_ids"]


def run(args):
    import torch
    from transformers import AutoTokenizer

    devices = torch.cuda.device_count()
    if not devices or devices > 2 or (args.checkpoint == "base" and devices != 2):
        raise ValueError("expose one GPU for vLLM Bangla or two for other configurations")
    out = args.output
    out.mkdir(mode=0o700, exist_ok=False)
    verify(args.checkpoint, args.manifest, args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id != 0:
        raise ValueError("expected Gemma padding token")
    cases = {name: SPLITS[name]() for name in args.splits}
    tokens = {name: [prompt_ids(tokenizer, case.prompt) for case in rows] for name, rows in cases.items()}
    generation = decoding(cases, args.guided)
    limits = generation["max_new_tokens"]
    if any(max(map(len, batch)) + limits[name] > 1024 for name, batch in tokens.items()):
        raise ValueError("prompt and generation budget exceed model context in this benchmark")
    packages = ["torch", "transformers", "tokenizers", "compressed-tensors"]
    packages.append("vllm" if args.engine == "vllm" else "accelerate")
    repo, revision, file_digest = CHECKPOINTS[args.checkpoint]
    engine_options = {}
    if args.cuda_graphs:
        engine_options["cuda_graphs"] = True
    if args.memory_fraction != 0.90:
        engine_options["memory_fraction"] = args.memory_fraction
    settings = {
        "started": datetime.now(timezone.utc).isoformat(), "code": args.commit,
        "repository": repo, "revision": revision, "file_digest": file_digest, "scorer": SCORER,
        "packages": {k: version(k) for k in packages}, "cuda": torch.version.cuda,
        "engine": args.engine, "batch_size": args.batch_size,
        "engine_options": engine_options,
        "gpus": [torch.cuda.get_device_name(i) for i in range(devices)],
        "decoding": generation,
        "splits": {
            name: {"cases": case_fingerprint(rows), "input_ids": fingerprint(tokens[name])}
            for name, rows in cases.items()
        },
    }
    validate_settings(settings)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    print("verified", repo, revision, settings["packages"])
    start = time.monotonic()
    engine = ENGINES[args.engine](args.snapshot, devices, args.batch_size, **engine_options)
    load_time = time.monotonic() - start
    # A separate prompt excludes lazy initialization from the first measured batch.
    start = time.monotonic()
    engine.generate([prompt_ids(tokenizer, "বাংলায় অভিবাদন জানাও।")], 8)
    if args.guided:
        engine.guided = True
    result = {"load_seconds": load_time, "warmup_seconds": time.monotonic() - start, "splits": {}}
    print("loaded", result)
    for name, rows in cases.items():
        batches = []
        with (out / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for i in range(0, len(rows), args.batch_size):
                chunk = rows[i:i + args.batch_size]
                inputs = tokens[name][i:i + args.batch_size]
                start = time.monotonic()
                outputs = engine.generate(inputs, limits[name])
                seconds = time.monotonic() - start
                predictions = [decode(tokenizer, case.key, ids)
                               for case, ids in zip(chunk, outputs, strict=True)]
                batch = {"seconds": seconds, "rows": predictions, "peak_allocated_MiB": engine.peaks()}
                print(json.dumps(batch, ensure_ascii=False), file=stream, flush=True)
                print(name, i + len(chunk), "/", len(rows), round(seconds, 3), "s", engine.peaks())
                batches.append(batch)
        with (out / f"{name}.evidence.jsonl").open("x", encoding="utf-8") as stream:
            result["splits"][name] = summarize(name, batches, stream)
        print(name, result["splits"][name]["counts"])
    result["peak_allocated_MiB"] = engine.peaks()
    result["ended"] = datetime.now(timezone.utc).isoformat()
    (out / "summary.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", required=True, help="full benchmark Git revision")
    parser.add_argument("--engine", choices=ENGINES, default="transformers")
    parser.add_argument("--batch-size", type=int, choices=BATCH_SIZES, default=1)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["smoke"])
    parser.add_argument("--guided", action="store_true", help="development-only vLLM JSON Schema trial")
    parser.add_argument("--cuda-graphs", action="store_true", help="capture vLLM decode graphs")
    parser.add_argument("--memory-fraction", type=float, choices=[0.82, 0.90], default=0.90,
                        help="target vLLM GPU memory utilization")
    args = parser.parse_args()
    if args.engine != "vllm" and (args.cuda_graphs or args.memory_fraction != 0.90):
        parser.error("GPU memory fraction and graph options require --engine vllm")
    if args.guided and (args.engine != "vllm" or args.splits != ["dev"]):
        parser.error("--guided requires --engine vllm --splits dev")
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("supply the benchmark's full Git revision")
    if len(set(args.splits)) != len(args.splits):
        parser.error("choose each split at most once")
    run(args)


if __name__ == "__main__":
    main()
