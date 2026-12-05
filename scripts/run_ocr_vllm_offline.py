#!/usr/bin/env python3
"""Run Bengali OCR over the test-set with in-process vLLM (needed for official Qwen3-VL FP8)."""
from __future__ import annotations
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import os, json, time, sys
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None

MODEL_DIR = os.environ["MODEL_DIR"]
MODEL_NAME = os.environ.get("MODEL_NAME", "ocr")
TESTSET = Path(os.environ.get("TESTSET", "/eval/testset"))
OUT = Path(os.environ.get("OUT", f"/eval/results/{MODEL_NAME}.jsonl"))
KIND = os.environ.get("KIND", "line")
LIMIT = int(os.environ.get("LIMIT", "0"))
PROMPT = os.environ.get("PROMPT") or (
    "Transcribe every character in this image exactly, including Bengali conjunct letters "
    "(juktakkhor). Do not translate or add commentary. Output only the text."
)
MAX_NEW = int(os.environ.get("MAX_NEW_TOKENS", os.environ.get("MAX_TOKENS", "128")))
BATCH = max(1, int(os.environ.get("BATCH", "4")))
GPU_MEM = float(os.environ.get("GPU_MEM_UTIL", "0.85"))
MAX_LEN = int(os.environ.get("MAX_MODEL_LEN", "4096"))


def load_recs():
    recs = []
    for line in open(TESTSET / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if KIND != "all" and r["kind"] != KIND:
            continue
        recs.append(r)
    if LIMIT:
        recs = recs[:LIMIT]
    return recs


def make_input(processor, rec):
    img_path = TESTSET / rec["img"]
    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(img_path)},
        {"type": "text", "text": PROMPT},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    mm_data, mm_kwargs = {}, {}
    if process_vision_info is not None:
        unpacked = process_vision_info(
            messages,
            image_patch_size=getattr(processor.image_processor, "patch_size", 16),
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        if len(unpacked) == 3:
            image_inputs, video_inputs, video_kwargs = unpacked
            mm_kwargs = video_kwargs or {}
        else:
            image_inputs, video_inputs = unpacked[0], unpacked[1]
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            mm_data["video"] = video_inputs
    else:
        mm_data["image"] = [Image.open(img_path).convert("RGB")]
    item = {"prompt": text, "multi_modal_data": mm_data}
    if mm_kwargs:
        item["mm_processor_kwargs"] = mm_kwargs
    return item


def main():
    recs = load_recs()
    print(f"LOAD_VLLM {MODEL_DIR} name={MODEL_NAME} n={len(recs)} batch={BATCH} gpu_mem={GPU_MEM}", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    llm = LLM(
        model=MODEL_DIR,
        trust_remote_code=True,
        gpu_memory_utilization=GPU_MEM,
        enforce_eager=False,
        tensor_parallel_size=1,
        seed=0,
        max_model_len=MAX_LEN,
        limit_mm_per_prompt={"image": 1},
    )
    sampling = SamplingParams(temperature=0, max_tokens=MAX_NEW, top_k=-1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"n={len(recs)} out={OUT}", flush=True)
    t0 = time.time()
    done = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for start in range(0, len(recs), BATCH):
            chunk = recs[start:start + BATCH]
            inputs = [make_input(processor, rec) for rec in chunk]
            outputs = llm.generate(inputs, sampling)
            for rec, out in zip(chunk, outputs):
                hyp = (out.outputs[0].text if out.outputs else "").strip()
                rec2 = dict(rec)
                rec2["hyp"] = hyp
                rec2["engine"] = MODEL_NAME
                f.write(json.dumps(rec2, ensure_ascii=False) + "\n")
                last = hyp
            f.flush()
            done += len(chunk)
            print(f"  {done}/{len(recs)} elapsed={time.time()-t0:.1f}s last={last[:80]!r}", flush=True)
    print(f"ALL_DONE n={done} seconds={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
