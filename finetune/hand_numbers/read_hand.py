"""Blind offline reading of three frozen field panels. No page or word coordinates."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image, __version__ as pillow
from safetensors.torch import load_file
import torch

import hand_ctc as h


PANELS = {
    "transfer": (2280, "a83fd9ef1fed3808e81ac5dfc139d18fca4796eba3f27c057cfb0124f0cee422"),
    "bps": (328, "7ff02a6ff3e0f64bf652a2cd493744e450009bfcd6063a109eea10d3640814c0"),
    "negative": (256, "e7ca30324f5bbb2f629b706b042069eb70f2f2fefbbdd1971115daafc8068173"),
}
BATCH = 128


def fit(im):
    w, ht = im.size
    h.check(im.format == "PNG" and im.mode == "L" and im.n_frames == 1 and
            "transparency" not in im.info and 1 <= w <= 1024 and 1 <= ht <= 256, "Expected gray PNG")
    scale = min(h.HEIGHT / ht, h.WIDTH / w)
    width, height = max(1, round(w * scale)), max(1, round(ht * scale))
    canvas = Image.new("L", (h.WIDTH, h.HEIGHT), color=255)
    canvas.paste(im.resize((width, height), Image.Resampling.LANCZOS),
                 ((h.WIDTH-width)//2, (h.HEIGHT-height)//2))
    return np.asarray(canvas, dtype=np.uint8)


def prepare(root, n, pin, sized):
    manifest = root / "manifest.jsonl"
    h.check(not root.is_symlink() and h.digest(manifest) == pin, "Changed blind input")
    rows = [json.loads(row) for row in manifest.read_bytes().splitlines()]
    h.check(len(rows) == n and n > 0, "Unexpected input count")
    fields = {"id", "img", "image_sha256"} | ({"width", "height"} if sized else set())
    seen = set()
    images = np.empty((n, h.HEIGHT, h.WIDTH), dtype=np.uint8)
    for i, row in enumerate(rows):
        k = row["id"]
        h.check(set(row) == fields and re.fullmatch("[a-f0-9]{64}", k)
                and k == row["image_sha256"] and k not in seen and row["img"] == k+".png", "Invalid row")
        seen.add(k)
        path = root / row["img"]
        h.check(not path.is_symlink() and path.is_file(), "Missing field image")
        raw = path.read_bytes()
        h.check(sha256(raw).hexdigest() == k, "Changed field pixels")
        with Image.open(BytesIO(raw)) as im:
            h.check(not sized or im.size == (row["width"], row["height"]), "Changed field size")
            images[i] = fit(im)
    h.check({p.name for p in root.iterdir()} == {"manifest.jsonl", *(k+".png" for k in seen)},
            "Unexpected blind input file")
    return [r["id"] for r in rows], images


def load_state(model, lock_sha, tag, checkpoint):
    h.check(h.digest(model) == lock_sha, "Wrong six-model lock")
    lock = json.loads(model.read_bytes())
    h.check(set(lock["models"]) == {f"{a}-{s}" for a in h.ARMS for s in h.SEEDS}
            and lock["source"] == h.digest(Path(h.__file__)), "Changed experiment")
    expected = lock["models"][tag]
    f = checkpoint / "field.safetensors"
    report = checkpoint / "training.json"
    h.check(h.digest(f) == expected["weights"] and h.digest(report) == expected["training"],
            "Changed state or report")
    rec = json.loads(report.read_bytes())
    h.check(rec["version"] == h.VERSION and rec["weights"] == expected["weights"]
            and f"{rec['arm']}-{rec['seed']}" == tag and rec["env"] == h.environment(),
            "Training runtime or model mismatch")
    net = h.FieldModel()
    net.load_state_dict(load_file(f))
    return net.eval().cuda(), expected


@torch.inference_mode()
def measure(model, images):
    """Include transfer, greedy decoding and CTC sum. No image I/O or model load."""
    def run(batch):
        x = h.ink_tensor(torch.from_numpy(batch).cuda())
        return h.predictions(model(x))
    run(images[:BATCH])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds, rows = [], []
    for offset in range(0, len(images), BATCH):
        t = time.perf_counter()
        rows.extend(run(images[offset:offset+BATCH]))
        torch.cuda.synchronize()
        seconds.append(time.perf_counter()-t)
    return rows, seconds


def infer(args):
    h.check(torch.cuda.device_count() == 1, "Expected one device")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(1217)
    t0 = time.perf_counter()
    model, pins = load_state(args.lock, args.pin, args.tag, args.checkpoint)
    torch.cuda.synchronize()
    load = time.perf_counter() - t0
    args.out.mkdir(mode=0o700, exist_ok=False)
    results = {}
    for panel, (n, pin) in PANELS.items():
        ts = time.perf_counter()
        ids, images = prepare(args.inputs / panel, n, pin, panel != "bps")
        cpu_time = time.perf_counter()-ts
        start = datetime.now(timezone.utc).isoformat()
        rows, seconds = measure(model, images)
        file = args.out / (panel + ".jsonl")
        with file.open("x", encoding="utf-8") as dst:
            for key, (text, p) in zip(ids, rows, strict=True):
                dst.write(json.dumps(dict(id=key, hyp=text, ctc=p), ensure_ascii=False,
                                     allow_nan=False, sort_keys=True) + "\n")
        results[panel] = dict(n=n, inputs=pin, fitted=sha256(images).hexdigest(), start=start,
                              predictions=h.digest(file), preparation_seconds=cpu_time, batches=seconds,
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved())
    record = dict(tag=args.tag, lock=args.pin, version=h.VERSION, pins=pins,
                  env=h.environment(), loader=h.digest(Path(__file__)), pillow=pillow,
                  numpy=np.__version__, batch=BATCH, load_seconds=load, data=results)
    h.write_json(args.out / "summary.json", record)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", type=Path, required=True)
    infer(p.parse_args())
