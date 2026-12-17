"""Blind development predictions from one frozen digit recognizer and one field classifier."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import __version__ as pillow
import torch
from safetensors.torch import load_file

import hand_ctc as h
import read_hand
import route_fit as training

READER = "82efcf7061d6b394b29a7237516368290ffe364dc5e42bcf6ebcf2711dd32bce"
LOADER = "0d352f32919498923c8713f619adcb360b92bbf24852a5324bdd25b1e3b0c597"
BLIND = "1b1b5b43520551a72e45f41fd66de34310c20679f2ecd26ef1936008b84eab0e"
N = 3444
TAGS = tuple(f"{a}-{s}" for a in training.NEG for s in h.SEEDS)


def load(lock, pin, tag, checkpoint):
    h.check(h.digest(lock) == pin, "Wrong router lock")
    spec = json.loads(lock.read_bytes())
    h.check(set(spec["models"]) == set(TAGS) and tag in TAGS
            and spec["reader"] == READER and spec["loader"] == h.digest(Path(__file__))
            and spec["inputs"] == BLIND and spec["env"] == h.environment()
            and spec["scripts"] == training.scripts(), "Changed comparison, device or code")
    seal = spec["models"][tag]
    weights = checkpoint / "router.safetensors"
    report = checkpoint / "training.json"
    h.check(h.digest(weights) == seal["weights"] and h.digest(report) == seal["training"],
            "Changed classifier artifacts")
    record = json.loads(report.read_bytes())
    h.check(record["version"] == training.VERSION and record["env"] == spec["env"]
            and f"{record['arm']}-{record['seed']}" == tag and record["scripts"] == spec["scripts"]
            and record["weights"] == seal["weights"], "Mismatched classifier")
    net = training.Router()
    net.load_state_dict(load_file(weights), strict=True)
    return net.cuda().eval(), seal


@torch.inference_mode()
def measure(reader, gate, ids, images):
    """Same batch order for both networks. Include pixel transfer, CTC and gate readback."""
    def predict(batch):
        x = h.ink_tensor(torch.from_numpy(batch).cuda())
        readings = h.predictions(reader(x))
        logits = gate(x)
        h.check(torch.isfinite(logits).all().item(), "Invalid classifier output")
        return readings, logits.sigmoid().tolist()

    predict(np.full((read_hand.BATCH, h.HEIGHT, h.WIDTH), 255, dtype=np.uint8))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, rows = [], []
    size = read_hand.BATCH
    stamp = datetime.now(timezone.utc).isoformat()
    for i in range(0, len(images), size):
        begin = time.perf_counter()
        readings, probabilities = predict(images[i:i+size])
        rows.extend(dict(id=k, hyp=s, ctc=p, gate=g)
                    for k, (s, p), g in zip(ids[i:i+size], readings, probabilities, strict=True))
        torch.cuda.synchronize()
        times.append(time.perf_counter()-begin)
    h.check(len(rows) == len(ids) == len(images), "Missing predictions")
    return rows, stamp, times


def run(args):
    h.check(h.digest(Path(read_hand.__file__)) == LOADER and read_hand.BATCH == 128
            and torch.cuda.device_count() == 1, "Changed loader or device count")
    torch.manual_seed(1217)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    reader_tag = "varied-" + args.tag.split("-")[1]
    reader, reader_pins = read_hand.load_state(args.reader_lock, READER, reader_tag, args.reader)
    gate, gate_pins = load(args.lock, args.pin, args.tag, args.router)
    ids, images = read_hand.prepare(args.input, N, BLIND, True)
    rows, stamp, times = measure(reader, gate, ids, images)
    args.out.mkdir(mode=0o700, exist_ok=False)
    path = args.out / "predictions.jsonl"
    with path.open("x", encoding="utf-8") as dst:
        for row in rows:
            print(json.dumps(row, sort_keys=True, allow_nan=False, ensure_ascii=False), file=dst)
    h.write_json(args.out/"summary.json",
                 dict(tag=args.tag, reader_tag=reader_tag, loader=h.digest(Path(__file__)), env=h.environment(),
                      inputs=BLIND, fitted=sha256(images).hexdigest(), reader=READER, reader_pins=reader_pins,
                      lock=args.pin, pins=gate_pins, predictions=h.digest(path), pillow=pillow,
                      n=N, batch=read_hand.BATCH, start=stamp, batch_seconds=times,
                      peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("input", "out", "reader-lock", "reader", "lock", "router"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--tag", choices=TAGS, required=True)
    run(cli.parse_args())
