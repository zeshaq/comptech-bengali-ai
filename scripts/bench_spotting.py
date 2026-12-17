"""Single-page native PaddleOCR-VL line localization on anonymous development PNGs."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

import bench_ocr as bench

PROMPT = "Spotting:"
DECODE = dict(do_sample=False, max_new_tokens=512, use_cache=True)


def decode(processor, tokens):
    """Retain native location markers. Exclude only terminal EOS from the decoded payload."""
    stopped = bool(tokens and tokens[-1] == 2)
    if (2 in tokens[:-1] or not 1 <= len(tokens) <= DECODE["max_new_tokens"]
            or (not stopped and len(tokens) < DECODE["max_new_tokens"])):
        raise ValueError("unexpected single-page generation boundary")
    body = tokens[:-1] if stopped else tokens
    raw = processor.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return dict(raw_hyp=raw, hyp=raw.strip(), tokens=len(tokens), truncated=not stopped)


def predict(processor, model, image_path, torch):
    from PIL import Image

    start = time.perf_counter()
    with Image.open(image_path) as image:
        if image.format != "PNG" or image.width * image.height > 1_003_520:
            raise ValueError("requires an unscaled fixture within the pinned pixel budget")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.convert("RGB")}, {"type": "text", "text": PROMPT}
        ]}]
    x = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt")
    width = x.input_ids.shape[1]
    if (x.attention_mask.sum().item() != width or x.image_grid_thw.shape[0] != 1
            or "mm_token_type_ids" not in x):
        raise ValueError("expected one image without prompt padding")
    x = x.to(model.device).to(torch.bfloat16)
    torch.cuda.synchronize()
    before = time.perf_counter()
    with torch.inference_mode():
        result = model.generate(**x, **DECODE)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - before
    record = decode(processor, result[0, width:].tolist())
    timing = dict(n=1, padded_input_width=width, tokens=record["tokens"],
                  generate_seconds=seconds, seconds=time.perf_counter() - start)
    return dict(record, prompt_tokens=width), timing


def run(args):
    import torch
    import transformers as tr

    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose one reserved device")
    snapshot = bench.MODELS[args.model]
    folder = bench.verify_snapshot(args.lab, snapshot)
    records = bench.load_records(args.input)
    if any(set(row) != {"id", "img", "image_sha256"} for row in records):
        raise ValueError("only anonymous image records allowed")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.manual_seed(bench.SEED)
    start = time.perf_counter()
    processor, model = bench.load_model(folder, torch, tr)
    summary = dict(timestamp=datetime.now(timezone.utc).isoformat(), prompt=PROMPT, decode=DECODE,
                   script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   loader_sha256=sha256(Path(bench.__file__).read_bytes()).hexdigest(),
                   input_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                   repo=snapshot.repo, revision=snapshot.revision, seed=bench.SEED, batch_size=1,
                   torch=torch.__version__, cuda=torch.version.cuda, transformers=tr.__version__,
                   gpu=torch.cuda.get_device_name(), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                   dtype=str(model.dtype), load_seconds=time.perf_counter() - start,
                   text_attention=model.config.text_config._attn_implementation,
                   vision_attention=model.config.vision_config._attn_implementation,
                   mrope_section=model.config.text_config.rope_parameters["mrope_section"])
    _, summary["warmup"] = predict(processor, model, args.input / records[0]["img"], torch)
    torch.cuda.reset_peak_memory_stats()
    batches = []
    empty = truncated = 0
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as out, \
            (args.out / "batches.jsonl").open("x", encoding="utf-8") as times:
        for row in records:
            response, timing = predict(processor, model, args.input / row["img"], torch)
            data = dict(row, engine=snapshot.repo, revision=snapshot.revision, **response)
            print(json.dumps(data, ensure_ascii=False), file=out, flush=True)
            print(json.dumps(timing), file=times, flush=True)
            empty += not response["hyp"]
            truncated += response["truncated"]
            batches.append(timing)
    summary.update(bench.summarize(batches), empty=empty, truncated=truncated,
                   peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", choices=bench.MODELS, required=True)
    run(parser.parse_args())
