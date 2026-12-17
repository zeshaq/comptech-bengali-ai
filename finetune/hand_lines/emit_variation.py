"""Collect the 12 sealed logical handwriting fits, one tag per offline GPU process.

The caller checks the chronological order of processes and the full training
receipts. This observer binds the complete schedule and its one checkpoint
before opening any diagnostic arrays. Only numeric paths and logits leave
the process. The earlier emission runner has a different fixed lock and tag
scheme, so use its verifier and the original row encoder without rebinding it.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

import emit_line as archive
import read_line as reader
from read_line import net, order

TAGS = (
    "original-1217", "shape-1217", "both-1217", "stroke-1217",
    "shape-1218", "stroke-1218", "original-1218", "both-1218",
    "stroke-1219", "both-1219", "shape-1219", "original-1219",
)
GPU = "b6199613-49c6-6fcb-4e28-4115d6bda130"
EMITTER = "d32091d42249e06167dc7352afc01e960a1cbba566a6e0095cf55cbd278c93b2"
LOADER = "564226ce906947cc02086ea7382d298ad6fe833dad2c16f51d0fba13946b0da6"
TRAINING = {
    "line_crnn.py": "5548d8325bd40ba955d31752b6d937bbc20a6b27af8e951ebde3439f6ceac777",
    "fit_line.py": "4e9acb7efd818aef35c9e7d4f2f375949e9100d1bd6d52ed8eb2a54b9559a580",
    "order.py": "69df9db0c1be00f6a67620cdcc0b1cb01613255e3ed90cd227eb2e14e7738f54",
    "writer_variation.py": "3bd5cd7dfac47bf6e1d2bc26345ca678de743d8a4510e252468d4e657326fcba",
    "fit_variation.py": "e27379f4903f38b1e19c41a1219fd817b60175c7ce8cead4d7a21d631e1fcf87",
}
check = net.check


def _document(path, pin):
    def unique(pairs):
        obj = dict(pairs)
        check(len(pairs) == len(obj), "Duplicate receipt key")
        return obj

    check(path.is_file() and not path.is_symlink(), "Missing receipt")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "Receipt digest mismatch")
    doc = json.loads(raw, object_pairs_hook=unique, parse_constant=lambda x: check(False, "Nonfinite receipt"))
    check(type(doc) is dict, "Expected receipt object")
    return doc


def verify(args):
    lock = _document(args.lock, args.pin)
    check(lock.get("schedule") == list(TAGS) and args.tag in TAGS
          and type(lock.get("models")) is dict and lock["models"].keys() == set(TAGS), "Wrong study roster")
    for entry in lock["models"].values():
        check(type(entry) is dict and entry.keys() == {"config", "training", "weights"}
              and all(type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) for v in entry.values()),
              "Malformed checkpoint receipt")
    check(len({v["weights"] for v in lock["models"].values()}) == len(TAGS), "Repeated final model")
    check(lock.get("observer") == net.digest(Path(__file__)) and
          lock.get("emitter") == EMITTER == net.digest(Path(archive.__file__)) and
          lock.get("loader") == LOADER == net.digest(Path(reader.__file__)) and
          all(net.digest(Path(module.__file__)) == TRAINING[name]
              for module,name in ((net,"line_crnn.py"), (order,"order.py"))), "Changed observer source")
    check(lock.get("version") == net.NAME and lock.get("inputs") == net.BLIND_PIN and
          reader.BATCH == 32 and order.CLASSES == 165, "Unexpected study settings")
    env = net.environment()
    check(lock.get("env") == env and env["gpu"] == GPU and env["cuda"] == "12.8", "Unrecognized runtime")
    check(not args.checkpoint.is_symlink() and args.checkpoint.is_dir(), "Use a checkpoint directory")
    pins = lock["models"][args.tag]
    config = _document(args.checkpoint/"config.json", pins["config"])
    training = _document(args.checkpoint/"training.json", pins["training"])
    condition, seed = args.tag.split("-")
    expected = dict(env=env, version=net.NAME, inputs=net.TRAIN_PIN, scripts=TRAINING, condition=condition,
                    seed=int(seed), extra_seed=int(seed)+61000, arm="logical", dtype="bfloat16", tf32=False,
                    n=11234, params=6766725, batch=64, warmup_steps=537, peak_lr=.0012)
    check(all(type(config.get(k)) is type(v) and config[k] == v for k,v in expected.items()) and
          all(training.get(k) == v for k,v in config.items()), "Wrong training condition or procedure")
    check(training.get("steps") == 11456 and len(training.get("epochs", ())) == 64
          and all(e["epoch"] == i and e["steps"] == i*179 for i,e in enumerate(training["epochs"],1))
          and training.get("weights") == pins["weights"] == net.digest(args.checkpoint/"lines.safetensors"),
          "Unverified final state")
    return dict(env=env, inputs=net.BLIND_PIN, lock=args.pin, pins=pins, tag=args.tag,
                source=lock["observer"], loader=LOADER, emitter=EMITTER, condition=condition,
                seed=int(seed), arm="logical")


def restore(folder, pin):
    """Strict FP32 state loading, including integer batch-normalization counters."""
    model = net.LineReader()
    path = folder/"lines.safetensors"
    state = reader.load_file(path, device="cpu")
    expected = model.state_dict()
    check(state.keys() == expected.keys() and
          all(x.shape == expected[k].shape and x.dtype == expected[k].dtype and torch.isfinite(x).all().item()
              for k,x in state.items()), "Invalid model tensors")
    model.load_state_dict(state, strict=True)
    check(net.digest(path) == pin, "Checkpoint changed during loading")
    return model.eval().cuda()


def collect(model, arrays, out):
    """Same three warmups, width order, final partial batches and margin frames as #56."""
    check(not model.training and list(arrays) == list(net.BLIND) and
          all(src.shape == (net.BLIND[w],48,w) and src.dtype == torch.uint8 for w,src in arrays.items()),
          "Changed observation schedule")

    def forward(images):
        values = model(net.transform(images.cuda()))
        check(values.shape == (len(images), images.shape[-1]//4, order.CLASSES)
              and values.dtype == torch.float32 and torch.isfinite(values).all().item(), "Invalid prediction")
        return values, values.argmax(-1).tolist()

    t0 = time.perf_counter()
    for src in arrays.values():
        forward(src[:reader.BATCH])
    torch.cuda.synchronize()
    warm = time.perf_counter()-t0
    torch.cuda.reset_peak_memory_stats()
    start = datetime.now(timezone.utc).isoformat()
    hashes, batches, records = {}, [], []
    for width, src in arrays.items():
        parts = []
        for offset in range(0, len(src), reader.BATCH):
            t0 = time.perf_counter()
            values, paths = forward(src[offset:offset+reader.BATCH])
            records.extend(reader.rows(width, offset, paths, "logical"))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            parts.append(values.cpu().numpy())
            t2 = time.perf_counter()
            check(parts[-1].argmax(-1).tolist() == paths, "Device path mismatch")
            batches.append(dict(width=width, n=len(paths), seconds=t1-t0, copy_seconds=t2-t1))
            del values
        full = np.ascontiguousarray(np.concatenate(parts))
        archive.verify(full, width, len(src))
        path = out/f"logits_{width}.npy"
        with path.open("xb") as f:
            np.save(f, full, allow_pickle=False)
        hashes[path.name] = net.digest(path)
    check(len(records) == 702, "Incomplete observation")
    for index,name in enumerate(("predictions.jsonl", "paths.jsonl")):
        path = out/name
        with path.open("x", encoding="utf8") as f:
            for pair in records:
                print(json.dumps(pair[index], sort_keys=True), file=f)
        hashes[name] = net.digest(path)
    return dict(start=start, batch=reader.BATCH, files=hashes, batches=batches, n=len(records),
                malformed=sum(raw["malformed"] for _,raw in records), warmup_seconds=warm,
                dtype="float32", tf32=False, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


@torch.inference_mode()
def run(args):
    check(os.environ.get("HF_HUB_OFFLINE") == "1" and not args.out.exists() and not args.out.is_symlink()
          and not any((p/".git").exists() for p in args.out.resolve().parents)
          and all(not args.out.resolve().is_relative_to(folder.resolve()) for folder in (args.blind,args.checkpoint)),
          "Fresh private offline output required")
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # As in the earlier observer, charge model receipt checks to load time.
    load_start = time.perf_counter()
    identity = verify(args)
    t0 = time.perf_counter()
    arrays = net.load(args.blind, False)
    prep = time.perf_counter()-t0
    model = restore(args.checkpoint, identity["pins"]["weights"])
    torch.cuda.synchronize()
    loaded = time.perf_counter()-load_start-prep
    args.out.mkdir(mode=0o700)
    stats = collect(model, arrays, args.out)
    net.write(args.out/"summary.json", dict(**identity, **stats, prep_seconds=prep, load_seconds=loaded))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("checkpoint", "out", "blind", "lock"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--tag", choices=TAGS, required=True)
    run(parser.parse_args())
