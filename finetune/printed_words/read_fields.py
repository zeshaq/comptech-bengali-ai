"""Paired printed-field study on supplied single crops. No field detection or correction."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image

import ink
from ink import Line, digest, require

BATCH = 32
SEED = 1217
MODES = ("standard", "field")
PINS = {
    "read_scratch.py": "08ba37f09c1fe3034ddf391d9b74f0c96bae639a26c1f2c361f7edb4baa18737",
    "scratch_net.py": "cb7b878c036c4cd407e60c594684d551213c8ea8a7a3c78fac44c5075799d1cd",
    "ink.py": "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172",
}
# numbers42/models.lock SHA-256 b730c7a0629f5ae465eb6f127e06169a93857160bab4411b267a9634a592f487
MODELS = {
    "numbers42-homogeneous-1217": "1f756f16b27a84ae4cd16209e8e30988767a76708ac813cbb71ad5ab2717aa0f",
    "numbers42-homogeneous-1218": "00d5e83e7c0037de3278078f3d1ab5077e6e5b76c0ebea5fba42823af8586655",
    "numbers42-homogeneous-1219": "3beba2eeb0ead683dc201616bcce7bb05eab09ccc4d02fee74611da1840b14a7",
    "numbers42-mixed-1217": "43750eba91cbe32417025bf8860e3fd51320809e121e74b534e94f455579e30a",
    "numbers42-mixed-1218": "c8b5af8c9cd3eb2605119a6cc9d4cd52f24f65eed6244ce805746e587fa0e863",
    "numbers42-mixed-1219": "7d7f98db0cb32ba7a7e72c739accd762a85f26d678ce385bd8153eff883588ac",
    "numbers42-replay-1217": "4d39be97c938a32ffc3654688926a8f233880a3e7e43ad00d1311b802afebb87",
    "numbers42-replay-1218": "4f1b021ed4d364f14cadd464744c41bcd1e31667bd1614df71ac368a7c3ab45b",
    "numbers42-replay-1219": "1e6194cfdac2869e3bb85841353d3b3210b572bc7d1a3269ed9e4e90d465fdd7",
    "syllable-27": "ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2",
}


def sources(read, net):
    paths = [Path(p) for p in (__file__, ink.__file__, read.__file__, net.__file__)]
    require(all(p.is_file() and not p.is_symlink() and p.resolve().parent == paths[0].resolve().parent
                for p in paths), "Use the reviewed local bundle")
    result = {p.name: digest(p) for p in paths}
    require(all(result.get(k) == pin for k, pin in PINS.items()), "Changed inference code")
    return result


def unique(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "Duplicate manifest key")
    return fields


def validate(args):
    require(args.tag in MODELS and args.model_sha256 == MODELS[args.tag] and
            args.mode in MODES and args.batch == BATCH, "Wrong checkpoint, mode or batch")
    require(not args.out.is_symlink() and not args.out.exists() and
            args.input.resolve() not in args.out.resolve().parents and
            all(not (p / ".git").exists() for p in args.out.resolve().parents), "Use a fresh private output")
    path = args.input / "manifest.jsonl"
    require(not args.input.is_symlink() and path.is_file() and not path.is_symlink(), "Missing blind manifest")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == args.input_sha256, "Changed input manifest")
    items = [json.loads(b, object_pairs_hook=unique) for b in raw.splitlines()]
    for r in items:
        require(isinstance(r, dict) and r.keys() == ink.KEYS and type(r["width"]) is type(r["height"]) is int
                and 4 <= r["width"] <= 2048 and 4 <= r["height"] <= 256
                and isinstance(r["id"], str) and re.fullmatch("[0-9a-f]{64}", r["id"])
                and r["id"] == r["image_sha256"] and r["img"] == r["id"] + ".png", "Invalid blind identity")
    require(items and len({r["id"] for r in items}) == len(items) and
            {"manifest.jsonl", *(r["img"] for r in items)} == {p.name for p in args.input.iterdir()},
            "Empty, duplicate or unexpected inputs")
    return items


def load_image(folder, item):
    """Use the original grayscale samples. Convert opaque RGB to L exactly once."""
    path = folder / item["img"]
    require(path.is_file() and not path.is_symlink(), "Expected regular image")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == item["image_sha256"], "Image bytes changed")
    with Image.open(BytesIO(raw)) as im:
        require(im.format == "PNG" and im.mode in ("L", "RGB") and im.size == (item["width"], item["height"])
                and im.n_frames == 1 and "transparency" not in im.info, "Expected one opaque L or RGB PNG")
        return np.asarray(im if im.mode == "L" else im.convert("L")), im.mode == "RGB"


def observe(pixels, mode):
    require(mode in MODES, "Expected standard or field mode")
    line = Line.observe(pixels)
    # An empty candidate list suppresses the cut head. regions([]) still uses
    # the original mask and computes the exact occupied rows inside the extent.
    return line if mode == "standard" else replace(line, gaps=[])


def widths(rows):
    """Audit the unchanged Line.word resize and frame formula from emitted boxes."""
    wide_regions = wide_fields = max_frame_regions = 0
    for row in rows:
        compressed = 0
        for word in row["words"]:
            x, y, u, v = word["box"]
            natural = round((u - x) * (ink.HEIGHT - 4) / (v - y))
            width = min(ink.WIDTH - 8, max(16, natural))
            compressed += natural > width
            max_frame_regions += (width + 11) // 4 == ink.WIDTH // 4
        wide_regions += compressed
        wide_fields += bool(compressed)
    return dict(wide_regions=wide_regions, wide_fields=wide_fields, max_frame_regions=max_frame_regions)


def collect(folder, items, mode, predict, synchronize):
    rows, times, rgb = [], [], 0
    for start in range(0, len(items), BATCH):
        begin = time.monotonic()
        batch = items[start:start+BATCH]
        lines = []
        for item in batch:
            pixels, color = load_image(folder, item)
            rgb += color
            lines.append(observe(pixels, mode))
        output = predict(lines)
        rows.extend(dict(item, words=words) for item, words in zip(batch, output, strict=True))
        synchronize()
        times.append(time.monotonic() - begin)
    return rows, times, rgb


def write(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True), file=stream)


def run(args):
    import read_scratch as read
    import scratch_net
    import torch

    scripts = sources(read, scratch_net)
    items = validate(args)
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8", "Use one reserved L40S")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.backends.cudnn.allow_tf32, "Unexpected convolution settings")
    started = datetime.now(timezone.utc).isoformat()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    model, cfg = read.load(args.model, args.model_sha256, device)
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - start

    def predict(lines):
        return read.predict(model, lines, device)

    pattern = np.full((48, 130), 238, dtype=np.uint8)
    pattern[12:37, 10:55] = 36
    pattern[19:37, 73:118] = 32
    predict([observe(pattern, args.mode)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows, times, rgb = collect(args.input, items, args.mode, predict, torch.cuda.synchronize)
    path = args.out / "predictions.jsonl"
    write(path, rows)
    seconds = math.fsum(times)
    pct = lambda q: sorted(times)[math.ceil(q * len(times)) - 1]
    info = dict(tag=args.tag, score_kind="ctc", model_sha256=args.model_sha256, input_sha256=args.input_sha256,
                predictions_sha256=digest(path), script_sha256=scripts["read_fields.py"], scripts=scripts,
                training_scripts=cfg["scripts"], stage=cfg["stage"], mode=args.mode, seed=SEED,
                batch=BATCH, n=len(items), regions=sum(len(r["words"]) for r in rows), rgb=rgb, **widths(rows),
                timestamp=started, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=str(torch.cuda.get_device_properties(0).uuid), gpu_name=torch.cuda.get_device_name(),
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                load_seconds=load_seconds, batch_seconds=times, seconds=seconds, lines_s=len(items)/seconds,
                batch_p50=pct(.5), batch_p95=pct(.95), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with (args.out / "summary.json").open("x") as stream:
        print(json.dumps(info, allow_nan=False, sort_keys=True), file=stream)
    print("Validated inputs", len(items), "mode", args.mode, "regions", info["regions"], "seconds", seconds)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("model", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("tag", "model-sha256", "input-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--mode", choices=MODES, required=True)
    run(parser.parse_args())
