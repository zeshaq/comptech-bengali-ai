"""Blind, single-process greedy inference. The GPU never receives the text mapping."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import load_file

import line_crnn as net
import order


BATCH = 32


def load_state(lock, pin, state, tag):
    net.check(net.digest(lock) == pin, "Lock mismatch")
    record = json.loads(lock.read_bytes())
    env = net.environment()
    net.check(record["env"] == env and record["loader"] == net.digest(Path(__file__))
              and record["version"] == net.NAME and record["inputs"] == net.BLIND_PIN, "Runtime mismatch")
    pins = record["models"][tag]
    for key, name in (("config", "config.json"), ("training", "training.json"), ("weights", "lines.safetensors")):
        net.check(pins[key] == net.digest(state / name), "Unrecognized model")
    model = json.loads((state / "config.json").read_bytes())
    net.check(model["env"] == env and model["arm"] in net.ARMS and
              f"{model['arm']}-{model['seed']}" == tag, "Incorrect arm")
    reader = net.LineReader()
    reader.load_state_dict(load_file(state / "lines.safetensors"))
    return reader.eval().cuda(), model["arm"], pins


def rows(width, offset, paths, arm):
    net.check(arm in net.ARMS, "Unexpected arm")
    decode = order.logical if arm == "logical" else order.decode
    data = []
    for slot, path in enumerate(paths, offset):
        net.check(len(path) == width//4 and all(type(v) is int and 0 <= v < order.CLASSES for v in path),
                  "Unexpected argmax path")
        collapsed = net.greedy(path)
        logical, bad = decode(collapsed)
        net.check(len(logical) == len(collapsed), "Dropped a symbol")
        data.append((dict(bucket=width, slot=slot, ids=logical),
                     dict(bucket=width, slot=slot, path=path, malformed=bad)))
    return data


@torch.inference_mode()
def run(args):
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    arrays = net.load(args.blind, False)
    t0 = time.perf_counter()
    model, arm, pins = load_state(args.lock, args.pin, args.checkpoint, args.tag)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-t0
    args.out.mkdir(mode=0o700, exist_ok=False)

    def decode(images):
        logits = model(net.transform(images.cuda()))
        net.check(torch.isfinite(logits).all().item(), "Nonfinite prediction")
        return logits.argmax(-1).tolist()

    warm = time.perf_counter()
    for data in arrays.values():
        decode(data[:BATCH])
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter()-warm
    torch.cuda.reset_peak_memory_stats()
    start = datetime.now(timezone.utc).isoformat()
    records, batches = [], []
    for width, array in arrays.items():
        for j in range(0, len(array), BATCH):
            t = time.perf_counter()
            paths = decode(array[j:j+BATCH])
            records.extend(rows(width, j, paths, arm))
            torch.cuda.synchronize()
            batches.append(dict(width=width, n=len(paths), seconds=time.perf_counter()-t))
    pred = args.out / "predictions.jsonl"
    raw = args.out / "paths.jsonl"
    with pred.open("x") as dst, raw.open("x") as trace:
        for text, indexes in records:
            print(json.dumps(text, sort_keys=True), file=dst)
            print(json.dumps(indexes, sort_keys=True), file=trace)
    net.write(args.out / "summary.json", dict(start=start, env=net.environment(), inputs=net.BLIND_PIN,
              lock=args.pin, pins=pins, tag=args.tag, source=net.digest(Path(__file__)), batch=BATCH,
              predictions=net.digest(pred), paths=net.digest(raw), batches=batches, n=len(records),
              load_seconds=load_seconds, warmup_seconds=warmup_seconds,
              malformed=sum(r["malformed"] for _, r in records), peak_allocated=torch.cuda.max_memory_allocated(),
              peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("checkpoint", "out", "lock", "blind"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--tag", required=True)
    run(p.parse_args())
