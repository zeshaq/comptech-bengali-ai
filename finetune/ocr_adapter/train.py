"""Train on the BPS2025 train partition only. No test data or network required."""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

from PIL import Image
import torch
import transformers as tr

import adapter
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import bench_ocr as bench

SEED = 1217
LR = 0.0002
BATCH = 8
EPOCHS = 2
TRAIN_SHA = "def5777795dbd66272c29b674fe4b2d063dcaa394694c50d59713131a6419138"
DEV_SHA = "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff"


def load_split(folder, expected):
    if adapter.digest(folder / "manifest.jsonl") != expected:
        raise ValueError("unexpected split or manifest revision")
    return bench.load_records(folder)


def target_mask(ids, answers):
    """With left padding the assistant ends at the last column. Include EOS."""
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for row, tokens, active in zip(ids, answers, mask, strict=True):
        target = tokens + [2]
        start = len(row) - len(target)
        if not tokens or start < 1 or row[start:].tolist() != target:
            raise ValueError("assistant tokens differ from target")
        active[start:] = True
    return mask


def loss(model, processor, folder, batch):
    chats = []
    for row in batch:
        with Image.open(folder / row["img"]) as image:
            chat = bench.conversation(image.convert("RGB"))
        chat.append({"role": "assistant", "content": [{"type": "text", "text": row["ref"]}]})
        chats.append(chat)
    x = processor.apply_chat_template(
        chats, add_generation_prompt=False, tokenize=True, return_dict=True,
        return_tensors="pt", processor_kwargs={"padding": True})
    answers = processor.tokenizer([r["ref"] for r in batch], add_special_tokens=False).input_ids
    mask = target_mask(x.input_ids, answers).to(model.device)
    x = x.to(model.device).to(torch.bfloat16)
    hidden = model.model(**x, use_cache=False).last_hidden_state
    # Project only features predicting answer tokens, avoiding full prompt x vocab logits.
    logits = model.lm_head(hidden[:, :-1][mask[:, 1:]])
    target = x.input_ids[mask]
    return torch.nn.functional.cross_entropy(logits.float(), target), target.numel()


def batches(rows):
    for i in range(0, len(rows), BATCH):
        yield rows[i:i + BATCH]


def run(args):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one reserved GPU")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    train = load_split(args.data / "train", TRAIN_SHA)
    dev = load_split(args.data / "dev", DEV_SHA)
    if {r["writer"] for r in train} & {r["writer"] for r in dev}:
        raise ValueError("writer overlap")
    snapshot = bench.MODELS["v1"]
    folder = bench.verify_snapshot(args.lab, snapshot)
    processor, model = bench.load_model(folder, torch, tr)
    params = adapter.attach(model)
    optimizer = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.01)
    steps = math.ceil(len(train) / BATCH) * EPOCHS
    config = dict(base_revision=snapshot.revision, torch=torch.__version__,
                  transformers=tr.__version__, gpu=torch.cuda.get_device_name(),
                  cuda=torch.version.cuda, seed=SEED, batch=BATCH, epochs=EPOCHS,
                  steps=steps, lr=LR, rank=adapter.RANK, train_sha256=TRAIN_SHA, dev_sha256=DEV_SHA,
                  trainable=sum(p.numel() for p in params.values()),
                  scripts={Path(f).name: adapter.digest(f)
                           for f in (__file__, adapter.__file__, bench.__file__)})
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config))
    start = time.monotonic()
    step = 0
    metrics = []
    for epoch in range(EPOCHS):
        rng.shuffle(train)
        model.train()
        total = count = 0
        for batch in batches(train):
            step += 1
            rate = LR * min(step / 30, 1.0) * (1 + math.cos(math.pi * step / steps)) / 2
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            value, n = loss(model, processor, args.data / "train", batch)
            value.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            total += value.item() * n
            count += n
            if step == 1 or step % 25 == 0:
                print(step, "train nll", total / count, "seconds", time.monotonic() - start)
        model.eval()
        with torch.inference_mode():
            dev_total = dev_count = 0
            for batch in batches(dev):
                value, n = loss(model, processor, args.data / "dev", batch)
                dev_total += value.item() * n
                dev_count += n
        if not math.isfinite(dev_total):
            raise ValueError("nonfinite validation loss")
        metrics.append(dict(epoch=epoch + 1, train_nll=total / count, dev_nll=dev_total / dev_count))
        print(metrics[-1])
    path = args.out / "adapter.safetensors"
    adapter.save(params, path, snapshot.revision)
    seconds = time.monotonic() - start
    config.update(metrics=metrics, seconds=seconds, examples_per_second=EPOCHS * len(train) / seconds,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  adapter_sha256=adapter.digest(path))
    (args.out / "training.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
