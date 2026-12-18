"""Compare isolated and line-level classifiers with a frozen narrow-space feature extractor."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from ink import digest, require
import line_context as net
import line_training_data as data
import read_cuts as trial


RECEIPT = "98de356ec342a8aef1f7c6cfbd9fd19fd205d2ad50495294a78f17b62af264d5"
SEED = 1217
BATCH, EPOCHS, LR = 256, 14, .002
ENCODE_BATCH = 1024


def sources():
    files = trial.source_files()
    for key in ("train_context", "line_context", "line_training_data", "cut_training_data"):
        path = Path(__file__).with_name(key + ".py")
        require(path.is_file() and not path.is_symlink(), "Use a single checked code directory")
        files[path.name] = digest(path)
    return files


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def frozen_views(extractor, arrays, device):
    """Encode each view separately. The dev and test images never enter this process."""
    rows = []
    masks = arrays["masks"].reshape(-1, 32, 64)
    geometry = arrays["geometry"].reshape(-1, 5)
    for a in range(0, len(masks), ENCODE_BATCH):
        view = torch.tensor(masks[a:a+ENCODE_BATCH], dtype=torch.float32, device=device)
        geom = torch.tensor(geometry[a:a+ENCODE_BATCH], dtype=torch.float32, device=device)
        rows.append(net.encode(extractor, view.unsqueeze(1).div_(255), geom))
    output = torch.cat(rows)
    require(output.shape == (len(masks), net.FEATURES) and torch.isfinite(output).all()
            and not output.requires_grad, "Malformed frozen features")
    return output


def indices(offsets, seq):
    """Index a padded line batch without ever gathering a token from the following line."""
    lines = len(offsets)-1
    lens = torch.diff(offsets)
    require(int(seq.min()) >= 0 and int(seq.max()) < 4*lines and offsets[0] == 0
            and int(lens.min()) >= 0 and int(lens[seq % lines].min()) > 0, "Invalid token order")
    token = torch.arange(int(lens.max()), device=seq.device)
    origin = offsets[seq % lines] + (seq // lines) * offsets[-1]
    key = origin[:, None] + token
    valid = token < lens[seq % lines, None]
    return key.masked_fill(~valid, 0), valid


def optimize(model, features, truth, key, valid, epochs, batch):
    """Use the same fixed permutation schedule, supervision and update count for each arm."""
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, foreach=False)
    device = features.device
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    total = math.ceil(len(key)/batch)*epochs
    warm = max(1, total//16)
    orders = hashlib.sha256()
    steps = 0
    history = []
    labels = truth[key % len(truth)].float()
    seen = int(valid.sum())
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(key), generator=generator)
        orders.update(perm.numpy().tobytes())
        epoch_loss = torch.zeros((), device=device, dtype=torch.float64)
        for ids in perm.to(device).split(batch):
            steps += 1
            frac = max(0, steps-warm) / max(1, total-warm)
            lr = LR * min(1., steps/warm) * (.05 + .95 * (1 + math.cos(math.pi * frac))/2)
            for group in opt.param_groups:
                group["lr"] = lr
            mask = valid[ids]
            x = features[key[ids]]
            opt.zero_grad(set_to_none=True)
            logits = model(x, mask)
            losses = F.binary_cross_entropy_with_logits(logits, labels[ids], reduction="none")
            loss_sum = losses.masked_fill(~mask, 0).sum()
            loss = loss_sum / mask.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True, foreach=False)
            opt.step()
            epoch_loss += loss_sum.detach().double()
        history.append(epoch_loss.item()/seen)
        require(0 < history[-1] < math.inf, "Invalid objective")
    require(steps == total, "Lost update")
    return dict(steps=steps, losses=history, order=orders.hexdigest(), tokens_per_epoch=seen,
                positives_per_epoch=int(labels.masked_fill(~valid, 0).sum().item()))


def run(args):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and
            os.environ.get("HF_HUB_OFFLINE") == "1" and not args.out.is_symlink() and not args.out.exists()
            and not any((p/".git").exists() for p in args.out.resolve().parents), "Offline private run only")
    timestamp = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    info, arrays, seq = data.load(args.data, RECEIPT)
    require(info["views_used"] == 63370 and info["max_length"] == 51 and info["tokens"] == 1072137,
            "Wrong line population")
    args.head, args.mask = "narrow", "robust"
    torch.use_deterministic_algorithms(True)
    base, device, proof, _ = trial.initialize(args)
    base.requires_grad_(False)
    before = trial.fingerprint(base)
    torch.manual_seed(SEED)
    model = net.Network(args.arm).to(device)
    initial = trial.fingerprint(model)
    config = dict(architecture=net.ARCH, arm=args.arm, source=sources(), receipt=RECEIPT,
                  parent=trial.observer.MODEL, reader=trial.READER, narrow=proof,
                  batch=BATCH, epochs=EPOCHS, seed=SEED, peak_lr=LR, encode_batch=ENCODE_BATCH,
                  trainable=sum(p.numel() for p in model.parameters()), initial=initial, frozen=before)
    args.out.mkdir(mode=0o700)
    cfg = args.out / "config.json"
    cfg.write_bytes(trial.observer.encode(config))
    torch.cuda.synchronize()
    tick = time.monotonic()
    features = frozen_views(base.cuts, arrays, device)
    key, valid = indices(torch.tensor(arrays["offsets"], device=device, dtype=torch.long),
                         torch.tensor(seq, device=device, dtype=torch.long))
    labels = torch.tensor(arrays["targets"], device=device)
    require(key.shape == valid.shape == (63370, 51) and int(valid.sum()) == info["tokens"],
            "Wrong sequence indices")
    torch.cuda.synchronize()
    encoded = time.monotonic()-tick
    evidence = dict(features=fingerprint(features), key=fingerprint(key), valid=fingerprint(valid))
    torch.cuda.synchronize()
    tick = time.monotonic()
    metrics = optimize(model, features, labels, key, valid, EPOCHS, BATCH)
    torch.cuda.synchronize()
    trained = time.monotonic()-tick
    require(trial.fingerprint(base) == before and all(p.grad is None for p in base.parameters())
            and metrics["positives_per_epoch"] == 4 * 43008 and trial.fingerprint(model) != initial,
            "Wrong supervision or changed frozen networks")
    tensors = {k: t.detach().cpu().contiguous() for k, t in model.state_dict().items()}
    require(all(torch.isfinite(t).all() for t in tensors.values()), "Nonfinite learned state")
    path = args.out/"context.safetensors"
    save_file(tensors, path, metadata=dict(config=digest(cfg)))
    report = dict(config=config, metrics=metrics, evidence=evidence, timestamp=timestamp,
                  final=trial.fingerprint(model), weights=digest(path), config_sha256=digest(cfg),
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=str(torch.cuda.get_device_properties(0).uuid),
                  gpu_name=torch.cuda.get_device_name(), strict=torch.are_deterministic_algorithms_enabled(),
                  tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  encode_seconds=encoded, training_seconds=trained, elapsed=time.monotonic()-start)
    file = args.out/"training.json"
    file.write_bytes(trial.observer.encode(report))
    print(args.arm, report["final"], digest(file), metrics["steps"], trained)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model", "weights", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=net.ARMS, required=True)
    run(parser.parse_args())
