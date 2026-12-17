#!/usr/bin/env python3
"""Offline PaddleOCR-VL benchmark for the two pinned Bangla snapshots. See docs/OCR-BENCH.md."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time


@dataclass(frozen=True)
class Snapshot:
    repo: str
    revision: str
    digest: str


MODELS = {
    "base": Snapshot(
        "hasanmdsadadul/PaddleOCR-VL-1.6-Bangla",
        "1429249a4aff1455812af052e58701cf2462684c",
        "cba51f76f80f99609224ee589ff4cc65ac0ca92ca9ae6204d7d66d54654e54ed",
    ),
    "v1": Snapshot(
        "zeshaq/comptech-paddleocr-bangla",
        "89dff80b34cb7c70e914d75deb67d3ab414a3c02",
        "59e83d1b2b2146240b1cce70c6927354685038819bf6cce1e1db0eb2afe596d9",
    ),
}
PROMPT = "OCR:"
DECODE = dict(do_sample=False, max_new_tokens=256, use_cache=True)
SEED = 42


def verify_snapshot(lab: Path, snapshot: Snapshot) -> Path:
    """Bind all loader inputs to the checked Hub artifacts, without importing model code."""
    folder = lab / snapshot.repo.split("/")[1] / snapshot.revision
    digest = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected snapshot entry: {path.name}")
        if path.name in {"LICENSE", "LICENSE-PaddleOCR-VL-1.6", "README.md"}:
            continue
        with path.open("rb") as stream:
            digest.update(path.name.encode() + b"\0" + hashlib.file_digest(stream, "sha256").digest())
    if digest.hexdigest() != snapshot.digest:
        raise ValueError("Snapshot hash mismatch. Check for missing, extra or changed files.")
    return folder


def load_records(root: Path, limit: int | None = None) -> list[dict]:
    """Check inputs before loading the model. Commit to the exact bytes of each image."""
    root = root.resolve()
    records, seen = [], set()
    with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            key = row.get("id")
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"Missing or duplicate id at line {line_no}")
            seen.add(key)
            image = Path(row["img"])
            path = (root / image).resolve()
            if image.is_absolute() or ".." in image.parts or not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Expected a relative image path at line {line_no}")
            with path.open("rb") as source:
                sha = hashlib.file_digest(source, "sha256").hexdigest()
            if row.get("image_sha256", sha) != sha:
                raise ValueError(f"Image checksum mismatch at line {line_no}")
            records.append(dict(row, image_sha256=sha))
            if len(records) == limit:
                break
    if not records:
        raise ValueError("Empty manifest")
    return records


def configure(config):
    # In 5.14.1 the generic default-RoPE validator warns, but PaddleOCR's
    # attention reads this key and splits the head by mrope_section * 2.
    text = config.text_config
    rope = text.rope_parameters
    if (rope.get("mrope_section") != [16, 24, 24] or text.head_dim != 128
            or rope.get("rope_type") != "default" or rope.get("rope_theta") != 500000):
        raise ValueError("Unexpected PaddleOCR rotary configuration")
    config.vision_config.return_dict = True


def load_model(folder, torch, tr):
    local = dict(local_files_only=True, trust_remote_code=False)
    processor = tr.AutoProcessor.from_pretrained(folder, **local)
    processor.tokenizer.padding_side = "left"
    config = tr.AutoConfig.from_pretrained(folder, **local)
    configure(config)
    model, report = tr.PaddleOCRVLForConditionalGeneration.from_pretrained(
        folder, config=config, dtype=torch.bfloat16, device_map={"": 0},
        use_safetensors=True, output_loading_info=True, **local,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if report.get(key):
            raise RuntimeError(f"Loader reported {len(report[key])} {key}")
    if model.generation_config.eos_token_id != 2 or model.generation_config.pad_token_id != 0:
        raise ValueError("Unexpected generation tokens")
    return processor, model.eval()


def conversation(image):
    return [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": PROMPT},
    ]}]


def decode(processor, ids):
    # A short line in a batch gets padding *after* EOS. Count EOS once and
    # never count the padding as useful generated tokens.
    if 2 in ids:
        ids = ids[:ids.index(2) + 1]
        truncated = False
    else:
        if len(ids) != DECODE["max_new_tokens"]:
            raise ValueError("Generation ended early without EOS")
        truncated = True
    text = processor.decode(ids, skip_special_tokens=True)
    return dict(raw_hyp=text, hyp=text.strip(), tokens=len(ids), truncated=truncated)


def predict(processor, model, paths, torch):
    from PIL import Image

    start = time.perf_counter()
    batch = []
    for path in paths:
        with Image.open(path) as source:
            batch.append(conversation(source.convert("RGB")))
    x = processor.apply_chat_template(
        batch, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt", processor_kwargs={"padding": True},
    )
    prompt_tokens = x.attention_mask.sum(dim=1).tolist()
    x = x.to(model.device).to(torch.bfloat16)
    if "mm_token_type_ids" not in x or x.image_grid_thw.shape[0] != len(batch):
        raise ValueError("Expected one image and multimodal positions per sample")
    width = x.input_ids.shape[1]
    torch.cuda.synchronize()
    before = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**x, **DECODE)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - before
    outputs = [dict(decode(processor, ids), prompt_tokens=n)
               for ids, n in zip(generated[:, width:].tolist(), prompt_tokens, strict=True)]
    return outputs, dict(
        n=len(batch), padded_input_width=width,
        tokens=sum(row["tokens"] for row in outputs),
        generate_seconds=seconds, seconds=time.perf_counter() - start,
    )


def summarize(batches):
    n = sum(batch["n"] for batch in batches)
    tokens = sum(batch["tokens"] for batch in batches)
    durations = sorted(batch["seconds"] for batch in batches)
    seconds = sum(durations)
    generate_seconds = sum(batch["generate_seconds"] for batch in batches)
    return dict(
        n=n, tokens=tokens, seconds=seconds, generate_seconds=generate_seconds,
        images_per_second=n / seconds, tokens_per_second=tokens / seconds,
        batches=len(batches), batch_p50_seconds=durations[math.ceil(len(durations) * .50) - 1],
        batch_p95_seconds=durations[math.ceil(len(durations) * .95) - 1],
    )


def run(args, adapt=None):
    """Optionally apply an in-memory adapter and return its provenance in the summary."""
    import torch
    import transformers as tr

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one reserved GPU")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    snapshot = MODELS[args.model]
    folder = verify_snapshot(args.lab, snapshot)
    rows = load_records(args.input, args.limit)
    torch.manual_seed(SEED)
    start = time.perf_counter()
    processor, model = load_model(folder, torch, tr)
    extra = adapt(model) if adapt is not None else {}
    model.eval()
    torch.cuda.synchronize()
    summary = dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        repo=snapshot.repo, revision=snapshot.revision, seed=SEED,
        torch=torch.__version__, cuda=torch.version.cuda, transformers=tr.__version__,
        gpu=torch.cuda.get_device_name(), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        dtype=str(model.dtype), prompt=PROMPT,
        text_attention=model.config.text_config._attn_implementation,
        vision_attention=model.config.vision_config._attn_implementation,
        mrope_section=model.config.text_config.rope_parameters["mrope_section"],
        decode=DECODE, batch_size=args.batch_size, load_seconds=time.perf_counter() - start,
    )

    def infer(group):
        return predict(processor, model, [args.input / row["img"] for row in group], torch)

    _, summary["warmup"] = infer(rows[:args.batch_size])
    torch.cuda.reset_peak_memory_stats()
    batches = []
    empty = truncated = 0
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as predictions, \
            (args.out / "batches.jsonl").open("x", encoding="utf-8") as timings:
        for i in range(0, len(rows), args.batch_size):
            group = rows[i:i + args.batch_size]
            outputs, timing = infer(group)
            for row, output in zip(group, outputs, strict=True):
                empty += not output["hyp"]
                truncated += output["truncated"]
                result = dict(row, engine=snapshot.repo, revision=snapshot.revision, **output)
                print(json.dumps(result, ensure_ascii=False), file=predictions)
            predictions.flush()
            print(json.dumps(timing), file=timings, flush=True)
            batches.append(timing)
    summary.update(summarize(batches), empty=empty, truncated=truncated,
                   peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    if extra.keys() & summary.keys():
        raise ValueError("Adapter metadata collides with benchmark metadata")
    summary.update(extra)
    # An incomplete run has no summary and must not be scored.
    with (args.out / "summary.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(summary, indent=2), file=stream)
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory, must not exist")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
