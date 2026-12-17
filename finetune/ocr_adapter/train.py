"""Train on pinned development partitions only. No test data or network required."""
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
TRAIN_SHA = "09ad1cfb2e410a363125c771d524f98ff05973b0e451896f860e3a85e19071e1"
DEV_SHA = "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff"


def load_split(folder, expected):
    if adapter.digest(folder / "manifest.jsonl") != expected:
        raise ValueError("unexpected split or manifest revision")
    return bench.load_records(folder)


BPS = ("bps", "train", TRAIN_SHA, "dev", DEV_SHA)
REHEARSAL = (
    ("bn", "rehearsal/train", "6e23883e82e5f4e10fbfb60e0d78ae85678045883ef734d8857af964084d91db",
     "rehearsal/val", "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521"),
    ("paper", "paper/train", "34cdc30fec99bed04f968ef9106d1b2196950ef09fbcc6b390032a8d6d2a1106",
     "paper/dev", "7228779cdeefbbb2dbdeba92b04e4fcb340bb66dd1259b1dcab578d1dfbfb2b3"),
)


FIELD_SHA = "4fed1d934f7932f5045d57dd2cdad2431955d0d732f20bf076bfb57e2b341542"


def validate_label(row, tag, field_training=False):
    if tag == "paper":
        if row["split"] == "negative" and row["ref"] == "":
            return
        if field_training and row["split"] == "synthetic" and row["ref"].strip():
            return
        raise ValueError("wrong control target or split")
    if not row["ref"].strip():
        raise ValueError("only generated paper controls can have empty targets")


def partitions(data, rehearsal, full=False, fields=False):
    sources = [BPS, *REHEARSAL] if rehearsal else [BPS]
    if full:
        if not rehearsal:
            raise ValueError("full BN training requires --rehearsal")
        tag, folder, _, val, ref = REHEARSAL[0]
        sources[1] = (tag, folder, "4187f02ad4109b586652f641eb7ce6301119130cf17c7138ab28b65c02b97619", val, ref)
    if fields:
        if not rehearsal:
            raise ValueError("short printed fields require --rehearsal")
        tag, folder, _, val, ref = REHEARSAL[1]
        sources[2] = (tag, folder, FIELD_SHA, val, ref)
    train, dev = [], {}
    for tag, train_dir, train_sha, dev_dir, dev_sha in sources:
        dev[tag] = []
        for dest, prefix, sha in [(train, train_dir, train_sha), (dev[tag], dev_dir, dev_sha)]:
            for row in load_split(data / prefix, sha):
                validate_label(row, tag, fields and dest is train)
                dest.append(dict(row, img=prefix + "/" + row["img"]))
    for field in ("writer", "id", "image_sha256"):
        if {r[field] for r in train} & {r[field] for rows in dev.values() for r in rows}:
            raise ValueError(f"overlapping {field}")
    return train, dev, sources


def target_mask(ids, answers):
    """With left padding the assistant ends at the last column. Include EOS."""
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for row, tokens, active in zip(ids, answers, mask, strict=True):
        target = tokens + [2]
        start = len(row) - len(target)
        if start < 1 or row[start:].tolist() != target:
            raise ValueError("assistant tokens differ from target")
        active[start:] = True
    return mask


def encode(processor, folder, batch, verify_prefix=False):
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
    if any(bool(ids) != bool(row["ref"]) for row, ids in zip(batch, answers, strict=True)):
        raise ValueError("empty target tokenization mismatch")
    mask = target_mask(x.input_ids, answers)
    if verify_prefix:
        prompt = processor.apply_chat_template(
            [chat[:-1] for chat in chats], add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", processor_kwargs={"padding": True})
        for i, row in enumerate(batch):
            prefix = x.input_ids[i][x.attention_mask[i].bool() & ~mask[i]]
            expected = prompt.input_ids[i][prompt.attention_mask[i].bool()]
            if not torch.equal(prefix, expected):
                raise ValueError("training and inference prompt differ")
            if row["ref"] == "" and x.input_ids[i][mask[i]].tolist() != [2]:
                raise ValueError("paper control must supervise EOS alone")
    return x, mask


def loss(model, processor, folder, batch, prepared=None):
    x, mask = encode(processor, folder, batch) if prepared is None else prepared.take()
    mask = mask.to(model.device)
    x = x.to(model.device).to(torch.bfloat16)
    hidden = model.model(**x, use_cache=False).last_hidden_state
    # Project only features predicting answer tokens, avoiding full prompt x vocab logits.
    logits = model.lm_head(hidden[:, :-1][mask[:, 1:]])
    target = x.input_ids[mask]
    return torch.nn.functional.cross_entropy(logits.float(), target), target.numel()


def batches(rows):
    for i in range(0, len(rows), BATCH):
        yield rows[i:i + BATCH]


def probes(rows, sources):
    result = [next(r for r in rows if r["img"].startswith(source[1] + "/")) for source in sources]
    if any(source[2] == FIELD_SHA for source in sources):
        # Verify a positive field and an EOS-only target during the same preflight.
        result = result[:-1] + [next(r for r in rows if r.get("split") == split)
                               for split in ("negative", "synthetic")]
    return result


def run(args, inputs=None):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one reserved GPU")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    train, dev, sources = partitions(args.data, args.rehearsal, args.full, args.fields)
    snapshot = bench.MODELS[args.model]
    folder = bench.verify_snapshot(args.lab, snapshot)
    processor, model = bench.load_model(folder, torch, tr)
    probe = probes(train, sources)
    _, mask = encode(processor, args.data, probe, verify_prefix=True)
    print("verified prefix and answer lengths", mask.sum(dim=1).tolist())
    params = adapter.attach(model, args.vision_tail)
    optimizer = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.01)
    steps = math.ceil(len(train) / BATCH) * EPOCHS
    config = dict(base_revision=snapshot.revision, repository=snapshot.repo, torch=torch.__version__,
                  transformers=tr.__version__, gpu=torch.cuda.get_device_name(),
                  gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                  cuda=torch.version.cuda, seed=SEED, batch=BATCH, epochs=EPOCHS,
                  steps=steps, lr=LR, rank=adapter.RANK, sources=sources, examples=len(train),
                  trainable=sum(p.numel() for p in params.values()),
                  scripts={Path(f).name: adapter.digest(f)
                           for f in (__file__, adapter.__file__, bench.__file__)})
    if args.vision_tail:
        config["vision_tail"] = True
    if inputs is not None:
        config["input_pipeline"] = inputs.metadata()

    def steps_for(rows):
        if inputs is None:
            return ((batch, None) for batch in batches(rows))
        return inputs.stream(batches(rows), lambda batch: encode(processor, args.data, batch))

    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config))
    start = time.monotonic()
    step = 0
    metrics = []
    for epoch in range(EPOCHS):
        rng.shuffle(train)
        model.train()
        total = count = blank_count = 0
        for batch, prepared in steps_for(train):
            step += 1
            rate = LR * min(step / 30, 1.0) * (1 + math.cos(math.pi * step / steps)) / 2
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            value, n = loss(model, processor, args.data, batch, prepared)
            value.backward()
            if args.vision_tail and step == 1:
                adapter.check_vision_grads(params)
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            total += value.item() * n
            count += n
            blank_count += sum(row["ref"] == "" for row in batch)
            if step == 1 or step % 25 == 0:
                print(step, "train nll", total / count, "seconds", time.monotonic() - start)
        model.eval()
        validation = {}
        with torch.inference_mode():
            for tag, rows in dev.items():
                dev_total = dev_count = 0
                for batch, prepared in steps_for(rows):
                    value, n = loss(model, processor, args.data, batch, prepared)
                    dev_total += value.item() * n
                    dev_count += n
                if not math.isfinite(dev_total):
                    raise ValueError("nonfinite validation loss")
                validation[tag] = dev_total / dev_count
        metrics.append(dict(epoch=epoch + 1, train_nll=total / count, dev_nll=validation,
                            targets=count, paper_targets=blank_count))
        print(metrics[-1])
    path = args.out / "adapter.safetensors"
    adapter.save(params, path, snapshot.revision, args.vision_tail)
    seconds = time.monotonic() - start
    config.update(metrics=metrics, seconds=seconds, examples_per_second=EPOCHS * len(train) / seconds,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  adapter_sha256=adapter.digest(path))
    if inputs is not None:
        config["input_timing"] = inputs.summary()
    (args.out / "training.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config))


def arguments(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    for key in ("lab", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rehearsal", action="store_true", help="include v1 line replay and paper controls")
    parser.add_argument("--full", action="store_true", help="use the full verified BN training manifest")
    parser.add_argument("--fields", action="store_true", help="replace half the training blanks with printed fields")
    parser.add_argument("--vision-tail", action="store_true",
                        help="also adapt the last four vision self-attention blocks")
    parser.add_argument("--model", choices=bench.MODELS, default="v1", help="frozen parent snapshot")
    return parser


if __name__ == "__main__":
    run(arguments().parse_args())
