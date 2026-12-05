#!/usr/bin/env python3
"""Run Bengali OCR over the test-set with Hugging Face transformers (GPU).

Env:
  MODEL_DIR   path to snapshot
  MODEL_NAME  label written into the jsonl
  TESTSET     default /eval/testset
  OUT         default /eval/results/<MODEL_NAME>.jsonl
  KIND        line|page|all  (default line)
  LIMIT       optional int
  TASK        default OCR:  (PaddleOCR-VL prompt). Set PROMPT to override with a free-text prompt.
  MAX_NEW_TOKENS  default 256
"""
from __future__ import annotations
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import os, json, time, sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = os.environ["MODEL_DIR"]
MODEL_NAME = os.environ.get("MODEL_NAME", "ocr")
TESTSET = Path(os.environ.get("TESTSET", "/eval/testset"))
OUT = Path(os.environ.get("OUT", f"/eval/results/{MODEL_NAME}.jsonl"))
KIND = os.environ.get("KIND", "line")
LIMIT = int(os.environ.get("LIMIT", "0"))
TASK = os.environ.get("TASK", "OCR:")
PROMPT = os.environ.get("PROMPT")  # if set, used instead of TASK
MAX_NEW = int(os.environ.get("MAX_NEW_TOKENS", "256"))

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

def main():
    print(f"LOAD {MODEL_DIR} cuda={torch.cuda.is_available()} name={MODEL_NAME}", flush=True)
    if torch.cuda.is_available():
        print("cuda available", torch.cuda.is_available(), flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(MODEL_DIR, trust_remote_code=True)
    # Prefer the repo's auto_map (PaddleOCR-VL ships custom modeling_*.py).
    # Newer transformers register a built-in paddleocr_vl that breaks on this checkpoint.
    auto_map = getattr(cfg, "auto_map", None) or {}
    use_auto = any("modeling_" in str(v) for v in (auto_map.values() if isinstance(auto_map, dict) else []))
    loader = AutoModel if use_auto else AutoModelForImageTextToText
    print(f"LOAD_WITH {loader.__name__} auto_map={auto_map}", flush=True)
    model = loader.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, config=cfg
    )
    model.eval()
    device = next(model.parameters()).device
    recs = load_recs()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"n={len(recs)} out={OUT} task={PROMPT or TASK}", flush=True)
    t0 = time.time()
    with open(OUT, "w", encoding="utf-8") as f:
        for i, rec in enumerate(recs, 1):
            img = Image.open(TESTSET / rec["img"]).convert("RGB")
            if rec.get("kind") == "page" and not PROMPT:
                text = "OCR:"
            else:
                text = PROMPT or TASK
            messages = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": text},
            ]}]
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            )
            inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False, use_cache=True)
            in_len = inputs["input_ids"].shape[1]
            hyp = processor.decode(out[0, in_len:], skip_special_tokens=True).strip()
            rec2 = dict(rec)
            rec2["hyp"] = hyp
            rec2["engine"] = MODEL_NAME
            f.write(json.dumps(rec2, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(recs):
                print(f"  {i}/{len(recs)} elapsed={time.time()-t0:.1f}s last={hyp[:80]!r}", flush=True)
    print(f"ALL_DONE n={len(recs)} seconds={time.time()-t0:.1f}", flush=True)

if __name__ == "__main__":
    main()
