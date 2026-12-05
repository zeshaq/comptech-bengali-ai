from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
"""Merge LoRA adapter into bf16 Gemma 4 31B (CPU), save, then FP8_DYNAMIC via llmcompressor model_free_ptq (RedHatAI recipe).
PYTHONPATH=/ft/pylib-quant. Resumable: skips stages whose DONE marker exists."""
import os, time, shutil, glob, json, torch
BASE = os.environ.get("BASE_DIR", "/ft/base/google/gemma-4-31B-it")
ADAPTER = os.environ.get("ADAPTER", "/ft/runs/r1/adapter")
MERGED = os.environ.get("MERGED", "/ft/out/gemma-4-31B-it-bn-BD-ft"); FP8 = os.environ.get("FP8DIR", "/ft/out/gemma-4-31B-it-bn-BD-ft-FP8")
def log(*a): print(time.strftime("%F %T"), *a, flush=True)
COPY = ["chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "special_tokens_map.json", "preprocessor_config.json"]
if not os.path.exists(MERGED + "/.merge_ok"):
    from transformers import AutoModelForImageTextToText
    from peft import PeftModel
    t0 = time.time()
    m = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
    log("base loaded", f"{time.time()-t0:.0f}s")
    m = PeftModel.from_pretrained(m, ADAPTER); m = m.merge_and_unload()
    log("merged", f"{time.time()-t0:.0f}s")
    shutil.rmtree(MERGED, ignore_errors=True)
    m.save_pretrained(MERGED, safe_serialization=True, max_shard_size="5GB")
    for f in COPY:
        if os.path.exists(os.path.join(BASE, f)): shutil.copy(os.path.join(BASE, f), os.path.join(MERGED, f))
    open(MERGED + "/.merge_ok", "w").write(time.strftime("%FT%T")); log("saved merged", MERGED, f"{time.time()-t0:.0f}s")
    del m
if not os.path.exists(FP8 + "/.fp8_ok"):
    from llmcompressor import model_free_ptq
    t0 = time.time(); shutil.rmtree(FP8, ignore_errors=True)
    model_free_ptq(model_stub=MERGED, save_directory=FP8, scheme="FP8_DYNAMIC",
                   ignore=["re:.*vision.*", "lm_head", "re:.*embed_tokens.*"], max_workers=int(os.environ.get("WORKERS", "8")), device="cuda:0" if torch.cuda.is_available() else "cpu")
    for f in COPY:
        if os.path.exists(os.path.join(MERGED, f)) and not os.path.exists(os.path.join(FP8, f)): shutil.copy(os.path.join(MERGED, f), os.path.join(FP8, f))
    open(FP8 + "/.fp8_ok", "w").write(time.strftime("%FT%T")); log("fp8 done", FP8, f"{time.time()-t0:.0f}s")
open(FP8 + "/.extract_ok", "w").write("local")
log("ALL DONE")
