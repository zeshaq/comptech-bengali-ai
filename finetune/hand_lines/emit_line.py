"""Collect FP32 frame emissions using only frozen logical states and blind arrays."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import read_line as old
from read_line import net, order

LOCK = "2e76ae432db648b53bbfbbdd34331f650c5787f124492c2a27f6077b8c1a0d01"


def verify(values, width, count):
    net.check(values.shape == (count, width//4, order.CLASSES)
              and values.dtype == np.float32 and np.isfinite(values).all(), "Invalid emissions")


@torch.inference_mode()
def run(args):
    net.check(os.environ.get("HF_HUB_OFFLINE") == "1" and not args.out.exists()
              and not args.out.is_symlink() and not any((p/".git").exists() for p in args.out.resolve().parents),
              "Fresh private offline output required")
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()
    arrays = net.load(args.blind, False)
    prep = time.perf_counter()-t0
    tag = f"logical-{args.seed}"
    t0 = time.perf_counter()
    model, arm, pins = old.load_state(args.lock, LOCK, args.checkpoint, tag)
    torch.cuda.synchronize()
    loaded = time.perf_counter()-t0
    net.check(arm == "logical" and old.BATCH == 32, "Unexpected replay arm")
    args.out.mkdir(mode=0o700)

    def forward(images):
        values = model(net.transform(images.cuda()))
        net.check(values.dtype == torch.float32 and torch.isfinite(values).all().item(), "Nonfinite prediction")
        return values, values.argmax(-1).tolist()

    t0 = time.perf_counter()
    for data in arrays.values():
        forward(data[:old.BATCH])
    torch.cuda.synchronize()
    warm = time.perf_counter()-t0
    torch.cuda.reset_peak_memory_stats()
    start = datetime.now(timezone.utc).isoformat()
    hashes, batches, records = {}, [], []
    for width, src in arrays.items():
        rows = []
        for j in range(0, len(src), old.BATCH):
            t0 = time.perf_counter()
            values, paths = forward(src[j:j+old.BATCH])
            records.extend(old.rows(width, j, paths, arm))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            rows.append(values.cpu().numpy())
            t2 = time.perf_counter()
            net.check(rows[-1].argmax(-1).tolist() == paths, "Device path mismatch")
            batches.append(dict(width=width, n=len(paths), seconds=t1-t0, copy_seconds=t2-t1))
            del values
        full = np.ascontiguousarray(np.concatenate(rows))
        verify(full, width, len(src))
        path = args.out/f"logits_{width}.npy"
        np.save(path, full, allow_pickle=False)
        hashes[path.name] = net.digest(path)
    for i, key in enumerate(("predictions.jsonl", "paths.jsonl")):
        path = args.out/key
        with path.open("x", encoding="utf8") as f:
            for pair in records:
                print(json.dumps(pair[i], sort_keys=True), file=f)
        hashes[key] = net.digest(path)
    net.check(len(records) == 702, "Incomplete emission collection")
    net.write(args.out/"summary.json", dict(start=start, env=net.environment(), inputs=net.BLIND_PIN,
              lock=LOCK, pins=pins, tag=tag, source=net.digest(Path(__file__)), batch=old.BATCH,
              files=hashes, batches=batches, n=len(records), prep_seconds=prep,
              load_seconds=loaded, warmup_seconds=warm, dtype="float32", tf32=False,
              peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("checkpoint","out","lock","blind"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--seed",type=int,choices=(1217,1218,1219),required=True)
    run(p.parse_args())
