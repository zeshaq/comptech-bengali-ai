"""Blind syllable-27 observations from the unchanged printed-word predictor."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

import ink
import read_scratch as read
import scratch_net
from ink import KEYS, Line, digest, load_image, manifest, require

MODEL = "ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2"
TAG = "syllable-27"
BATCH = 32
SEED = 1217
PINS = {
    "read_scratch.py": "08ba37f09c1fe3034ddf391d9b74f0c96bae639a26c1f2c361f7edb4baa18737",
    "scratch_net.py": "cb7b878c036c4cd407e60c594684d551213c8ea8a7a3c78fac44c5075799d1cd",
    "ink.py": "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172",
}


def scripts():
    sources = [Path(p) for p in (__file__, read.__file__, scratch_net.__file__, ink.__file__)]
    require(all(not p.is_symlink() and p.resolve().parent == sources[0].resolve().parent for p in sources),
            "Use one reviewed script directory")
    result = {p.name: digest(p) for p in sources}
    require(all(result.get(name) == pin for name, pin in PINS.items()), "Changed prediction code")
    return result


def observe(model, lines, device):
    """Record every raw gap logit once, including all rejected boundaries."""
    logits = []

    def capture(module, inputs, output):
        require(output.ndim == 1 and len(output) == len(inputs[1]), "Unexpected gap output")
        logits.extend(output.detach().tolist())
        # Returning None leaves the model output unchanged.

    hook = model.cuts.register_forward_hook(capture)
    try:
        results = read.predict(model, lines, device)
    finally:
        hook.remove()
    require(len(logits) == sum(len(line.gaps) for line in lines) and all(map(math.isfinite, logits)),
            "Missing or invalid gap observations")
    rows = []
    cursor = 0
    for line, words in zip(lines, results, strict=True):
        end = cursor + len(line.gaps)
        scores = logits[cursor:end]
        cursor = end
        require(line.regions([s >= 0 for s in scores]) == [word["box"] for word in words],
                "Captured boundaries disagree with word boxes")
        gaps = [[a, b, s] for (a, b), s in zip(line.gaps, scores, strict=True)]
        contrast = int(line.pixels.max()) - int(line.pixels.min())
        rows.append(dict(words=words, extent=list(line.extent), contrast=contrast, gaps=gaps))
    return rows


def encode(row):
    return (json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode("utf-8")


def write_observations(path, rows):
    """Hash the original read_scratch projection without supplying any prior predictions."""
    projected = sha256()
    with path.open("xb") as output:
        for row in rows:
            output.write(encode(row))
            projected.update(encode({k: row[k] for k in (*KEYS, "words")}))
    return projected.hexdigest()


def validate(args):
    require(args.tag == TAG and args.batch == BATCH and args.model_sha256 == MODEL,
            "Use the fixed syllable-27 checkpoint and batch")
    require(re.fullmatch("[0-9a-f]{64}", args.input_sha256)
            and not args.out.is_symlink() and not args.out.exists()
            and not any((d / ".git").exists() for d in args.out.resolve().parents),
            "Expected input digest and fresh private output outside Git")
    items = manifest(args.input, args.input_sha256)
    require(all(set(item) == KEYS and type(item["width"]) is int and type(item["height"]) is int
                for item in items), "Expected blind image identities only")
    return items


def run(args):
    sources = scripts()
    items = validate(args)
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.__version__ == "2.8.0+cu128", "Use a reserved lab device")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    started = datetime.now(timezone.utc).isoformat()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    model, cfg = read.load(args.model, args.model_sha256, device)
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - start
    require(cfg.get("extension", {}).get("mode") == "syllables", "Unexpected training configuration")
    # Same invented warm-up as read_scratch.run. No captured logits enter the measured batches.
    pattern = np.full((48, 130), 238, dtype=np.uint8)
    pattern[12:37, 10:55] = 36
    pattern[19:37, 73:118] = 32
    read.predict(model, [Line.observe(pattern)], device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows, timings = [], []
    for i in range(0, len(items), args.batch):
        begin = time.monotonic()
        batch = items[i:i + args.batch]
        lines = [Line.observe(load_image(args.input, item)) for item in batch]
        output = observe(model, lines, device)
        rows.extend(dict(item, **obs) for item, obs in zip(batch, output, strict=True))
        torch.cuda.synchronize()
        timings.append(time.monotonic() - begin)
    path = args.out / "observations.jsonl"
    projection = write_observations(path, rows)
    elapsed = math.fsum(timings)
    pct = lambda q: sorted(timings)[math.ceil(q * len(timings)) - 1]
    settings = dict(seed=SEED, cudnn_benchmark=torch.backends.cudnn.benchmark,
                    matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32, cut_threshold=0, gap_batch=1024, word_batch=192)
    report = dict(tag=args.tag, score_kind="ctc", model_sha256=args.model_sha256,
                  input_sha256=args.input_sha256, observations_sha256=digest(path), predictions_sha256=projection,
                  scripts=sources, script_sha256=sources[Path(__file__).name], training_scripts=cfg["scripts"],
                  stage=cfg["stage"], config_sha256=digest(args.model / "config.json"),
                  training_sha256=digest(args.model / "training.json"), settings=settings,
                  batch=args.batch, n=len(items), regions=sum(len(r["words"]) for r in rows),
                  gaps=sum(len(r["gaps"]) for r in rows), timestamp=started,
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=str(torch.cuda.get_device_properties(0).uuid),
                  gpu_name=torch.cuda.get_device_name(), load_seconds=load_seconds, batch_seconds=timings,
                  seconds=elapsed, lines_s=len(items)/elapsed, batch_p50=pct(.5), batch_p95=pct(.95),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with (args.out / "summary.json").open("xb") as stream:
        stream.write(encode(report))
    print("Observed", report["n"], "regions", report["regions"], "gaps", report["gaps"], "seconds", elapsed)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("tag", "model-sha256", "input-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch", type=int, default=BATCH)
    run(parser.parse_args())
