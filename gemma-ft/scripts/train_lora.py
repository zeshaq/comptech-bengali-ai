from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
# -*- coding: utf-8 -*-
"""QLoRA SFT of Gemma 4 31B IT on bn-BD data. torchrun --nproc_per_node=2 (DDP, each rank holds a 4-bit copy).
Data: JSONL rows {"messages":[{"role":"user","content":..},{"role":"assistant","content":..}]}; loss on assistant tokens only.
Resumable via Trainer checkpoints in OUTDIR."""
import os, json, math, time, random, glob, torch
from transformers import (AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig, Trainer, TrainingArguments, TrainerCallback)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

BASE = os.environ.get("BASE_DIR", "/ft/base/google/gemma-4-31B-it")
DATA = os.environ.get("DATA", "/ft/data/train.jsonl"); VAL = os.environ.get("VAL", "/ft/data/val.jsonl")
OUT = os.environ.get("OUTDIR", "/ft/runs/r1")
MAXLEN = int(os.environ.get("MAXLEN", "2048")); R = int(os.environ.get("LORA_R", "32"))
LR = float(os.environ.get("LR", "1e-4")); EPOCHS = float(os.environ.get("EPOCHS", "1")); GA = int(os.environ.get("GA", "16"))
QUANT = os.environ.get("QUANT", "4bit")
rank = int(os.environ.get("LOCAL_RANK", "0"))
torch.cuda.set_device(rank)
def log(*a):
    if rank == 0: print(time.strftime("%F %T"), *a, flush=True)

tok = AutoTokenizer.from_pretrained(BASE)
def encode(row):
    msgs = row["messages"]; user = msgs[:-1]; ans = msgs[-1]["content"].strip()
    p = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ai = tok(ans + "<turn|>\n", add_special_tokens=False)["input_ids"]
    ids = (pi + ai)[:MAXLEN]; lab = ([-100] * len(pi) + ai)[:MAXLEN]
    return dict(input_ids=ids, labels=lab)
def load(path):
    rows = [json.loads(x) for x in open(path, encoding="utf-8")]
    enc = [encode(r) for r in rows]
    return [e for e in enc if any(l != -100 for l in e["labels"])]
train = load(DATA); val = load(VAL) if os.path.exists(VAL) else []
log("train", len(train), "val", len(val), "tokens", sum(len(e["input_ids"]) for e in train), "sup_tokens", sum(sum(l != -100 for l in e["labels"]) for e in train))
if rank == 0:
    log("sample decode:", tok.decode(train[0]["input_ids"])[:600].replace("\n", "⏎"))

def collate(b):
    n = max(len(x["input_ids"]) for x in b)
    ids = torch.full((len(b), n), tok.pad_token_id, dtype=torch.long); lab = torch.full((len(b), n), -100, dtype=torch.long); att = torch.zeros((len(b), n), dtype=torch.long)
    for i, x in enumerate(b):
        L = len(x["input_ids"]); ids[i, :L] = torch.tensor(x["input_ids"]); lab[i, :L] = torch.tensor(x["labels"]); att[i, :L] = 1
    return dict(input_ids=ids, labels=lab, attention_mask=att)

kw = dict(dtype=torch.bfloat16, device_map={"": rank}, attn_implementation=os.environ.get("ATTN", "sdpa"))
if QUANT == "4bit":
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                                   llm_int8_skip_modules=["vision_tower", "embed_vision", "audio_tower", "embed_audio", "lm_head"])
t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(BASE, **kw)
log("loaded", type(model).__name__, f"{time.time()-t0:.0f}s", "mem GB", torch.cuda.memory_allocated() / 1e9)
model.config.use_cache = False
if QUANT == "4bit":
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
# LoRA only on the language model's attention + MLP projections
names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Module) and n.split(".")[-1] in
         ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") and "language_model" in n]
log("lora target modules", len(names), names[:3])
cfg = LoraConfig(r=R, lora_alpha=int(os.environ.get("LORA_ALPHA", str(R))), lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=names)
model = get_peft_model(model, cfg)
if rank == 0: model.print_trainable_parameters()

class LogCB(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **k):
        if rank == 0 and logs:
            with open(os.path.join(OUT, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(dict(step=state.global_step, max_steps=state.max_steps, t=time.time(), **logs)) + "\n")
os.makedirs(OUT, exist_ok=True)
import inspect
_TA = set(inspect.signature(TrainingArguments.__init__).parameters)
def TA(**k):
    if "warmup_ratio" in k and "warmup_ratio" not in _TA: k["warmup_steps"] = k.pop("warmup_ratio")
    if "eval_strategy" in k and "eval_strategy" not in _TA: k["evaluation_strategy"] = k.pop("eval_strategy")
    drop = [x for x in k if x not in _TA]
    log("TrainingArguments dropped", drop)
    return TrainingArguments(**{a: b for a, b in k.items() if a in _TA})
args = TA(output_dir=OUT, per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=GA,
    num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0, max_grad_norm=1.0,
    bf16=True, logging_steps=5, save_strategy="steps", save_steps=int(os.environ.get("SAVE_STEPS", "50")), save_total_limit=3,
    eval_strategy="steps" if val else "no", eval_steps=int(os.environ.get("EVAL_STEPS", "100")),
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, ddp_find_unused_parameters=False,
    dataloader_num_workers=2, report_to=[], remove_unused_columns=False, optim="paged_adamw_8bit" if QUANT == "4bit" else "adamw_torch",
    seed=42)
tr = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val or None, data_collator=collate, callbacks=[LogCB()])
ck = sorted(glob.glob(os.path.join(OUT, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
t0 = time.time()
tr.train(resume_from_checkpoint=ck[-1] if ck else None)
if rank == 0:
    model.save_pretrained(os.path.join(OUT, "adapter")); tok.save_pretrained(os.path.join(OUT, "adapter"))
    json.dump(dict(train_secs=time.time() - t0, n_train=len(train), n_val=len(val), r=R, lr=LR, epochs=EPOCHS, ga=GA, maxlen=MAXLEN, quant=QUANT,
                   world=int(os.environ.get("WORLD_SIZE", "1"))), open(os.path.join(OUT, "train_meta.json"), "w"), indent=1)
    open(os.path.join(OUT, "DONE"), "w").write(time.strftime("%FT%T"))
    log("TRAIN DONE", f"{time.time()-t0:.0f}s")
