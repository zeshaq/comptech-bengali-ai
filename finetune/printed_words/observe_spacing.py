"""Collect one arm of the printed spacing trial with the unchanged word recognizer."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from ink import digest, require
import line_context as net
import line_pipeline
from line_training_data import geometry
import read_cuts as trial
import relative_spacing
import train_context as training


ARMS = ("parent", "narrow", "relative", "local", "context")
WEIGHTS = {
    "local": ("46d6b6287ae2fbc5815c3545035a7dc0026acab4495a184c546b905221bdabc8",
              "475957a038be60762781b6103d7b355d235708297733c0e4cf0422aeaf502158"),
    "context": ("225745f6c0c4e2d527f4b0c828fffda4ce343cfd4c6e632cae1c22f31f8cddb6",
                "52ce39ea044b279b943a8b82ddd8c512585ffdbe95e8658acfceec99d51bc3ee"),
}
INPUTS = dict(dev="cb262e2b84dd14ffca3644d4f43838f2699190d5c7953029012bb8cd99971601",
              fit="4b66c568ab26a809d554ee714736d3321b33670829a2996db1d34adef5227730",
              test="3f786f87c81d539ae29a6c1b4e23a5060951d262343d95b28ea66fc8b7fe13a2")
DEVICE = "e63a04a49530fdf3c285d1d83a16455aebba9777da19fe198db9d474664ac42e"
observer = trial.observer
read = observer.read


def learned(arm, folder, base, device):
    report, weights = WEIGHTS[arm]
    recipe, summary, path = (folder / key for key in ("config.json", "training.json", "context.safetensors"))
    require(not folder.is_symlink() and all(p.is_file() and not p.is_symlink() for p in (recipe, summary, path))
            and digest(summary) == report and digest(path) == weights, "Changed learned model")
    info = json.loads(summary.read_bytes())
    config = info["config"]
    require(info["weights"] == weights and info["config_sha256"] == digest(recipe)
            and observer.encode(config) == recipe.read_bytes() and config["frozen"] == trial.fingerprint(base)
            and config["arm"] == arm and config["source"] == training.sources() and config["architecture"] == net.ARCH,
            "Changed sources or parent")
    module = net.Network(arm)
    schema = module.state_dict()
    with safe_open(path, framework="pt", device="cpu") as f:
        require(f.metadata() == dict(config=digest(recipe)) and set(f.keys()) == set(schema), "Wrong weights")
        state = {key: f.get_tensor(key) for key in schema}
    require(all(t.shape == schema[k].shape and t.dtype == schema[k].dtype and torch.isfinite(t).all()
                for k, t in state.items()), "Wrong shapes, precision or nonfinite state")
    module.load_state_dict(state, strict=True)
    require(trial.fingerprint(module) == info["final"], "Changed parameter values")
    return module.to(device).eval(), dict(report=report, weights=weights, state=info["final"])


def regroup(features, sizes, model):
    """Gather complete lines even where the image encoder split a line between two batches."""
    require(len(sizes) > 0 and all(type(n) is int and n >= 0 for n in sizes)
            and sum(sizes) == len(features) > 0, "Incomplete line features")
    device = features.device
    ends = np.cumsum(sizes)
    starts = torch.as_tensor(ends-np.asarray(sizes), device=device)
    tokens = torch.arange(max(sizes), device=device)
    valid = tokens < torch.tensor(sizes, device=device)[:, None]
    key = (starts[:, None] + tokens).masked_fill(~valid, 0)
    result = model(features[key], valid).tolist()
    return [score for n, row in zip(sizes, result, strict=True) for score in row[:n]]


def decisions(arm, model, extra, lines, device):
    views = [v for line in lines for v in line.contexts()]
    if not views:
        return []
    geometries = [v for line in lines for v in geometry(line)]
    require(len(geometries) == len(views), "Unaligned masks")
    broad, narrow, encoded = [], [], []
    for i in range(0, len(views), 1024):
        masks, widths = zip(*views[i:i+1024])
        raw = read.images(masks, device)
        if arm == "relative":
            ratios = torch.tensor(widths, dtype=torch.float32, device=device)
            broad.extend(extra(raw, ratios).tolist())
            narrow.extend(model.cuts(raw, ratios).tolist())
        else:
            require(arm in WEIGHTS, "Unknown classifier")
            meta = torch.tensor(geometries[i:i+1024], dtype=torch.float32, device=device)
            encoded.append(net.encode(model.cuts, raw, meta))
    if arm == "relative":
        return relative_spacing.route_batch(lines, broad, narrow)
    return regroup(torch.cat(encoded), [len(line.gaps) for line in lines], extra)


def read_regions(model, lines, scores, device):
    """Use the same boxes, crop preparation, order, CTC scores and 192-word chunks as read_scratch."""
    require(len(scores) == sum(len(line.gaps) for line in lines) and all(map(math.isfinite, scores)),
            "Incomplete cut evidence")
    out, crops, boxes = [], [], []
    cursor = 0
    for line in lines:
        stop = cursor + len(line.gaps)
        group = scores[cursor:stop]
        cursor = stop
        regions = line.regions([v >= 0 for v in group])
        boxes.append(regions)
        crops.extend(line.word(b) for b in regions)
        out.append(dict(gaps=[[a, b, v] for (a, b), v in zip(line.gaps, group, strict=True)],
                        extent=list(line.extent), contrast=int(line.pixels.max())-int(line.pixels.min()), words=[]))
    answers = []
    for i in range(0, len(crops), 192):
        batch, steps = zip(*crops[i:i+192])
        logits = model.reader(read.images(batch, device))
        answers.extend(read.readings(logits, torch.tensor(steps), model.alphabet))
    require(len(answers) == len(crops), "Missing recognition results")
    results = iter(answers)
    for row, regions in zip(out, boxes, strict=True):
        for box in regions:
            text, score = next(results)
            row["words"].append(dict(box=box, text=text, score=score))
    return out


def setup(args):
    require((args.arm == "parent") == (args.weights is None)
            and (args.arm in WEIGHTS) == (args.classifier is not None), "Unexpected weight paths")
    begin = argparse.Namespace(mask="robust", head="parent", model=args.model, weights=None)
    model, device, _, factory = trial.initialize(begin)
    require(sha256(str(torch.cuda.get_device_properties(0).uuid).encode()).hexdigest() == DEVICE,
            "Unexpected device")
    extra = deepcopy(model.cuts) if args.arm == "relative" else None
    proof = trial.attach(model, "parent" if args.arm == "parent" else "narrow", args.weights)
    state = None
    if args.arm in WEIGHTS:
        extra, state = learned(args.arm, args.classifier, model, device)
    arm = args.arm

    @torch.inference_mode()
    def observe(base, lines, dev):
        if arm in ("parent", "narrow"):
            return observer.observe(base, lines, dev)
        return read_regions(base, lines, decisions(arm, base, extra, lines, dev), dev)

    # Warm the selected decision rule as well as the common frozen recognizer.
    pattern = np.full((48, 130), 238, dtype=np.uint8)
    pattern[12:37, 10:55], pattern[19:37, 73:118] = 36, 32
    observe(model, [factory(pattern)], device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return model, device, factory, observe, proof, state


def run(args):
    start = datetime.now(timezone.utc).isoformat()
    require(os.getenv("HF_HUB_OFFLINE") == "1" and args.input_sha256 == INPUTS[args.split],
            "Wrong split or offline settings")
    gate = argparse.Namespace(tag=trial.adaptive.TAG, mode="mask", batch=32, model_sha256=observer.MODEL,
                              input=args.input, input_sha256=args.input_sha256, out=args.out)
    items = trial.adaptive.validate(gate)
    scripts = training.sources()
    for src in (Path(__file__), Path(relative_spacing.__file__), Path(line_pipeline.__file__)):
        require(src.resolve().parent == Path(__file__).resolve().parent and not src.is_symlink(), "Changed bundle")
        scripts[src.name] = digest(src)
    require(scripts["relative_spacing.py"] == "a5a826b13e6d462689f5dd9cc692cde1f7a4031a69eb6994965988e49f34cb8e"
            and scripts["line_pipeline.py"] == "716370e802c85120740502ab0aae4dd205a538bc0f4945ea9bf04d949f84eb69",
            "Wrong router or scheduling code")
    args.out.mkdir(mode=0o700)
    tick = time.monotonic()
    model, device, factory, observe, proof, state = setup(args)
    seconds = time.monotonic()-tick
    rows, profile = line_pipeline.collect(args.input, items, model, device, line_factory=factory, observe=observe,
                                          synchronize=torch.cuda.synchronize, mode="prefetch", batch=32)
    path = args.out / "observations.jsonl"
    predictions = observer.write_observations(path, rows)
    require(trial.fingerprint(model.reader) == trial.READER, "Changed word recognizer")
    info = dict(tag="printed-spacing-1", arm=args.arm, split=args.split, scripts=scripts,
                n=len(items), batch=32, parent=observer.MODEL, reader=trial.READER, mask="robust",
                narrow=proof, learned=state, input_sha256=args.input_sha256, timestamp=start,
                predictions_sha256=predictions, observations_sha256=digest(path), profile=profile,
                regions=sum(len(r["words"]) for r in rows), gaps=sum(len(r["gaps"]) for r in rows),
                seed=observer.SEED, cut_threshold=0, score_kind="ctc", gap_batch=1024, word_batch=192,
                gpu=str(torch.cuda.get_device_properties(0).uuid), gpu_name=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                setup_seconds=seconds, seconds=profile["seconds"], lines_s=profile["lines_s"],
                batch_p50=sorted(profile["batch_seconds"])[math.ceil(.5*len(profile["batch_seconds"]))-1],
                batch_p95=sorted(profile["batch_seconds"])[math.ceil(.95*len(profile["batch_seconds"]))-1],
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    summary = args.out/"summary.json"
    summary.write_bytes(observer.encode(info))
    print(args.split, args.arm, digest(summary))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("model", "input", "out", "weights", "classifier"):
        parser.add_argument("--" + k, type=Path, required=k in ("model", "input", "out"))
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--split", choices=INPUTS, required=True)
    parser.add_argument("--input-sha256", required=True)
    run(parser.parse_args())
