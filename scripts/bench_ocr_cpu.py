"""Workstation CPU comparison. Run offline on anonymous images in private scratch space."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
import sys
import time

import bench_ocr as bench

LOADER = "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7"
ADAPTER = "7dbeb29802d3e68345a18f59c663e966a4a3106d125180be8ade765997867def"
SOFTWARE = dict(torch="2.14.0+cu132", transformers="5.25.1", pillow="13.0.0", tokenizers="0.23.3")
SIZE = 8
THREADS = 8


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def validate(rows):
    for row in rows:
        if (set(row) != {"id", "img", "image_sha256"} or not re.fullmatch("[0-9a-f]{64}", row["id"])
                or row["img"] not in {row["id"] + ext for ext in (".jpg", ".png")}):
            raise ValueError("Only anonymous image records are allowed")


def load(folder, torch, tr):
    """Use only the bundled implementation, local tokenizer and checked Safetensors."""
    local = dict(local_files_only=True, trust_remote_code=False)
    processor = tr.AutoProcessor.from_pretrained(folder, **local)
    processor.tokenizer.padding_side = "left"
    config = tr.AutoConfig.from_pretrained(folder, **local)
    bench.configure(config)
    model, report = tr.PaddleOCRVLForConditionalGeneration.from_pretrained(
        folder, config=config, dtype=torch.bfloat16, device_map={"": "cpu"},
        use_safetensors=True, output_loading_info=True, **local)
    if any(report.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete or changed loading report")
    if (model.device.type != "cpu" or model.dtype != torch.bfloat16
            or model.generation_config.eos_token_id != 2 or model.generation_config.pad_token_id != 0
            or model.config.text_config.rope_parameters["mrope_section"] != [16, 24, 24]
            or model.config.text_config._attn_implementation != "sdpa"
            or model.config.vision_config._attn_implementation != "sdpa"):
        raise ValueError("Unexpected CPU placement, generation or attention")
    return processor, model.eval()


def predict(processor, model, torch, folder, batch):
    from PIL import Image

    start = time.perf_counter()
    prompts = []
    for row in batch:
        with Image.open(folder / row["img"]) as im:
            prompts.append(bench.conversation(im.convert("RGB")))
    x = processor.apply_chat_template(prompts, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt", processor_kwargs={"padding": True})
    lengths = x.attention_mask.sum(dim=1).tolist()
    x = x.to(torch.bfloat16)
    if "mm_token_type_ids" not in x or len(x.image_grid_thw) != len(batch):
        raise ValueError("Expected one image and multimodal positions per prompt")
    width = x.input_ids.shape[1]
    before = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**x, **bench.DECODE)
    elapsed = time.perf_counter() - before
    if not torch.equal(outputs[:, :width], x.input_ids):
        raise ValueError("Prompt identity changed")
    answers = [dict(bench.decode(processor, ids), prompt_tokens=n)
               for ids, n in zip(outputs[:, width:].tolist(), lengths, strict=True)]
    return answers, dict(n=len(batch), padded_input_width=width, tokens=sum(a["tokens"] for a in answers),
                         generate_seconds=elapsed, seconds=time.perf_counter() - start)


def run(args):
    import torch
    import transformers as tr
    import PIL
    import tokenizers

    versions = dict(torch=str(torch.__version__), transformers=tr.__version__,
                    pillow=PIL.__version__, tokenizers=tokenizers.__version__)
    if (versions != SOFTWARE or digest(bench.__file__) != LOADER or torch.cuda.device_count()
            or torch.get_num_threads() != THREADS):
        raise ValueError("CPU comparison runtime or device mismatch")
    torch.set_num_interop_threads(1)
    snapshot = bench.MODELS[args.model]
    folder = bench.verify_snapshot(args.lab, snapshot)
    rows = bench.load_records(args.input)
    validate(rows)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.manual_seed(bench.SEED)
    meta = dict(versions, device="cpu", threads=THREADS, interop_threads=1, batch_size=SIZE,
                timestamp=datetime.now(timezone.utc).isoformat(), repo=snapshot.repo, revision=snapshot.revision,
                seed=bench.SEED, decode=bench.DECODE, prompt=bench.PROMPT, dtype="torch.bfloat16",
                vision_attention="sdpa", text_attention="sdpa", mrope_section=[16, 24, 24],
                input_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                script_sha256=digest(__file__), loader_sha256=LOADER)
    startup = time.perf_counter()
    processor, model = load(folder, torch, tr)
    if args.adapter is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune" / "ocr_adapter"))
        import adapter
        if digest(adapter.__file__) != ADAPTER:
            raise ValueError("Adapter code changed")
        meta.update(adapter.merge(model, args.adapter, snapshot.revision), adapter_script=ADAPTER)
        model.eval()
    meta["load_seconds"] = time.perf_counter() - startup
    warm, meta["warmup"] = predict(processor, model, torch, args.input, rows[:SIZE])
    batches = []
    empty = truncated = 0
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as predictions, \
            (args.out / "batches.jsonl").open("x", encoding="utf-8") as timings:
        for i in range(0, len(rows), SIZE):
            batch = rows[i:i + SIZE]
            answers, timing = predict(processor, model, torch, args.input, batch)
            if i == 0 and warm != answers:
                raise ValueError("Non-repeatable warmup")
            for row, answer in zip(batch, answers, strict=True):
                output = dict(row, engine=snapshot.repo, revision=snapshot.revision, **answer)
                print(json.dumps(output, ensure_ascii=False), file=predictions)
                empty += not answer["hyp"]
                truncated += answer["truncated"]
            predictions.flush()
            print(json.dumps(timing), file=timings, flush=True)
            batches.append(timing)
    meta.update(bench.summarize(batches), empty=empty, truncated=truncated,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (args.out / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: meta[k] for k in ("n", "tokens", "seconds", "truncated", "empty", "peak_rss_kib")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model", choices=bench.MODELS, required=True)
    run(parser.parse_args())
