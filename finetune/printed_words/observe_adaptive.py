"""Offline boundary ablations on blind line crops using the fixed syllable-27 recognizer."""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import time

import numpy as np

import adaptive_ink
from adaptive_ink import AdaptiveLine, MODES
from ink import KEYS, digest, load_image, manifest, require

TAG = "syllable-27-adaptive"
MODEL = "ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2"
CONFIG = "7eb2fdf097b9f2cf38adf9f519379438999d4e3a915c0bf1dad56a6de15323ce"
TRAINING = "26061cdd2cf02d36f36342839b3d9a4f1a2fcbf44e8a29f1d2080fc50d1b8064"
COLLECTOR = "0d3df3e77ab18f58ffcebdbd7236f16034c3e7417e14c73f6ec764aa5d475fd5"
ADAPTIVE = "95d4844a384727eb12bd4cc7b4e8fc3681faf1bac92f7e4257ece556df286319"
BATCH = 32


def scripts(collector):
    source, observer, adapter = map(Path, (__file__, collector.__file__, adaptive_ink.__file__))
    require(all(not p.is_symlink() and p.resolve().parent == source.resolve().parent
                for p in (source, observer, adapter)) and digest(observer) == COLLECTOR
            and digest(adapter) == ADAPTIVE, "Use the reviewed boundary bundle")
    return {**collector.scripts(), source.name: digest(source), adapter.name: ADAPTIVE}


def validate(args):
    require(args.tag == TAG and args.model_sha256 == MODEL and args.batch == BATCH and args.mode in MODES,
            "Use a registered mode with the fixed model and batch")
    require(re.fullmatch("[0-9a-f]{64}", args.input_sha256) and not args.out.is_symlink()
            and not args.out.exists() and not any((d / ".git").exists() for d in args.out.resolve().parents),
            "Use a fresh private destination and a frozen input digest")
    items = manifest(args.input, args.input_sha256)
    for r in items:
        require(set(r) == KEYS and type(r["width"]) is type(r["height"]) is int
                and 4 <= r["width"] <= 2048 and 4 <= r["height"] <= 256
                and r["id"] == r["image_sha256"] and re.fullmatch("[0-9a-f]{64}", r["id"])
                and r["img"] == r["id"] + ".png", "Use blind image identities only")
    return items


def collect(folder, items, mode, observe, synchronize):
    """Keep input order through the partial final batch. Do not trim or filter predictions."""
    rows, timings = [], []
    for start in range(0, len(items), BATCH):
        begin = time.monotonic()
        batch = items[start:start+BATCH]
        lines = [AdaptiveLine.observe(load_image(folder, item), mode) for item in batch]
        outputs = observe(lines)
        rows.extend(dict(item, **record) for item, record in zip(batch, outputs, strict=True))
        synchronize()
        timings.append(time.monotonic() - begin)
    return rows, timings


def run(args):
    import observe_confidence as collector
    from observe_confidence import torch

    sources, items = scripts(collector), validate(args)
    require(digest(args.model / "config.json") == CONFIG and digest(args.model / "training.json") == TRAINING,
            "Unreviewed model configuration or training report")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8", "Use a reserved lab device")
    device = torch.device("cuda")
    torch.manual_seed(collector.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    started = datetime.now(timezone.utc).isoformat()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    model, cfg = collector.read.load(args.model, MODEL, device)
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - start
    pattern = np.full((48, 130), 238, dtype=np.uint8)
    pattern[12:37, 10:55] = 36
    pattern[19:37, 73:118] = 32
    collector.read.predict(model, [AdaptiveLine.observe(pattern, args.mode)], device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows, timings = collect(args.input, items, args.mode,
                            lambda lines: collector.observe(model, lines, device), torch.cuda.synchronize)
    path = args.out / "observations.jsonl"
    projection = collector.write_observations(path, rows)
    elapsed = math.fsum(timings)
    pct = lambda q: sorted(timings)[math.ceil(q * len(timings)) - 1]
    settings = dict(seed=collector.SEED, cudnn_benchmark=torch.backends.cudnn.benchmark,
                    matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32, cut_threshold=0, gap_batch=1024,
                    word_batch=192, adaptive_mask=args.mode in ("mask", "both"),
                    adaptive_gap=args.mode in ("gap", "both"))
    report = dict(tag=TAG, mode=args.mode, score_kind="ctc", model_sha256=MODEL,
                  input_sha256=args.input_sha256, observations_sha256=digest(path), predictions_sha256=projection,
                  scripts=sources, script_sha256=sources[Path(__file__).name], training_scripts=cfg["scripts"],
                  stage=cfg["stage"], config_sha256=CONFIG, training_sha256=TRAINING, settings=settings,
                  batch=BATCH, n=len(items), regions=sum(len(r["words"]) for r in rows),
                  gaps=sum(len(r["gaps"]) for r in rows), timestamp=started,
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=str(torch.cuda.get_device_properties(0).uuid),
                  gpu_name=torch.cuda.get_device_name(), load_seconds=load_seconds, batch_seconds=timings,
                  seconds=elapsed, lines_s=len(items)/elapsed, batch_p50=pct(.5), batch_p95=pct(.95),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with (args.out / "summary.json").open("xb") as stream:
        stream.write(collector.encode(report))
    print("Observed", report["n"], "mode", args.mode, "regions", report["regions"], "seconds", elapsed)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("model", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("tag", "model-sha256", "input-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--mode", choices=MODES, default="both")
    run(parser.parse_args())
