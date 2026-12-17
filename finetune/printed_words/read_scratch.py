"""Blind local line prediction. Each region comes from a learned gap decision and observed ink."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
from safetensors import safe_open
import torch

from ink import Line, digest, load_image, manifest, require
from scratch_net import ARCH, PrintedModel, readings


def load(parent, expected, device):
    path = parent / "printed.safetensors"
    config = parent / "config.json"
    report = parent / "training.json"
    require(all(p.is_file() and not p.is_symlink() for p in (path, config, report)), "Missing model files")
    require(digest(path) == expected, "Unreviewed model")
    info = json.loads(config.read_bytes())
    meta = json.loads(report.read_bytes())
    require(meta["model_sha256"] == expected and info["architecture"] == ARCH
            and all(meta.get(k) == v for k, v in info.items())
            and len(meta["recognition"]) == info["epochs"]
            and len(meta["boundaries"]) == info["boundary_epochs"], "Incomplete training report")
    for name in ("ink.py", "scratch_net.py"):
        require(digest(Path(__file__).with_name(name)) == info["scripts"][name], "Incompatible inference code")
    with safe_open(path, framework="pt", device="cpu") as weights:
        require(weights.metadata() == dict(architecture=ARCH, alphabet=info["alphabet"],
                                           training=info["stage"], config_sha256=digest(config)),
                "Unbound model metadata")
        model = PrintedModel(info["alphabet"])
        state = {key: weights.get_tensor(key) for key in weights.keys()}
    schema = model.state_dict()
    require(state.keys() == schema.keys()
            and all(v.dtype == schema[k].dtype and v.shape == schema[k].shape and torch.isfinite(v).all()
                    for k, v in state.items()), "Incompatible model state")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), info


def images(batch, device):
    return torch.from_numpy(np.stack(batch)).to(device=device, dtype=torch.float32).unsqueeze(1).div_(255)


@torch.inference_mode()
def predict(model, samples, device):
    """Run the classifier and recognizer on blind line observations. No reference boxes."""
    require(not model.training, "Require evaluation mode")
    views = [v for line in samples for v in line.contexts()]
    cuts = []
    for i in range(0, len(views), 1024):
        masks, widths = zip(*views[i:i + 1024])
        logit = model.cuts(images(masks, device), torch.tensor(widths, dtype=torch.float32, device=device))
        require(torch.isfinite(logit).all().item(), "Invalid boundary output")
        cuts.extend((logit >= 0).tolist())
    cursor, boxes, crops = 0, [], []
    for sample in samples:
        stop = cursor + len(sample.gaps)
        box_list = sample.regions(cuts[cursor:stop])
        boxes.append(box_list)
        crops.extend(sample.word(b) for b in box_list)
        cursor = stop
    require(cursor == len(cuts), "Cut alignment failure")
    decoded = []
    for i in range(0, len(crops), 192):
        group, steps = zip(*crops[i:i + 192])
        logits = model.reader(images(group, device))
        decoded.extend(readings(logits, torch.tensor(steps), model.alphabet))
    require(len(decoded) == len(crops), "Missing recognition result")
    answers = iter(decoded)
    output = []
    for box_list in boxes:
        words = []
        for box in box_list:
            text, score = next(answers)
            words.append(dict(text=text, score=score, box=box))
        output.append(words)
    return output


def run(args):
    require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", args.tag)
            and 1 <= args.batch <= 128, "Bad model name or batch")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.__version__ == "2.8.0+cu128", "Use a reserved lab device")
    device = torch.device("cuda")
    torch.manual_seed(1217)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    items = manifest(args.input, args.input_sha256)
    started = datetime.now(timezone.utc).isoformat()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    model, cfg = load(args.model, args.model_sha256, device)
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - start
    # Warm the graph on an invented pattern only. Each actual input is read once.
    pattern = np.full((48, 130), 238, dtype=np.uint8)
    pattern[12:37, 10:55] = 36
    pattern[19:37, 73:118] = 32
    predict(model, [Line.observe(pattern)], device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows, timings = [], []
    for i in range(0, len(items), args.batch):
        begin = time.monotonic()
        batch = items[i:i + args.batch]
        lines = [Line.observe(load_image(args.input, item)) for item in batch]
        output = predict(model, lines, device)
        rows.extend(dict(item, words=words) for item, words in zip(batch, output, strict=True))
        torch.cuda.synchronize()
        timings.append(time.monotonic() - begin)
    path = args.out / "predictions.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True), file=stream)
    elapsed = math.fsum(timings)
    pct = lambda q: sorted(timings)[math.ceil(q * len(timings)) - 1]
    report = dict(tag=args.tag, score_kind="ctc", model_sha256=args.model_sha256,
                  input_sha256=args.input_sha256, predictions_sha256=digest(path),
                  script_sha256=digest(Path(__file__)), training_scripts=cfg["scripts"], stage=cfg["stage"],
                  batch=args.batch, n=len(items), regions=sum(len(r["words"]) for r in rows),
                  timestamp=started, torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=str(torch.cuda.get_device_properties(0).uuid), gpu_name=torch.cuda.get_device_name(),
                  load_seconds=load_seconds, batch_seconds=timings, seconds=elapsed, lines_s=len(items)/elapsed,
                  batch_p50=pct(.5), batch_p95=pct(.95),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with (args.out / "summary.json").open("x") as stream:
        print(json.dumps(report, allow_nan=False, sort_keys=True), file=stream)
    print("Validated inputs", len(items), "regions", report["regions"], "seconds", elapsed)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("tag", "model-sha256", "input-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch", type=int, default=32)
    run(parser.parse_args())
