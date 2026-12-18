"""Paired paper experiment. Use only final states, trained on anonymous BPS composites."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import save, save_file
from torch.nn import functional as F

import hand_ctc as h

N, EPOCHS, BATCH = 71936, 16, 256
STEPS = N // BATCH * EPOCHS
LR, WARM = .0015, 240
SCALES = (1., 1., 1., 1., 1., .8, .8, .6, .6, .4)


def read(root, pin, arm):
    h.check(arm in h.ARMS and not root.is_symlink(), "Unknown training arm")
    manifest = root / "hashes.json"
    h.check(h.digest(manifest) == pin, "Training manifest changed")
    spec = json.loads(manifest.read_bytes())
    files = {"plain.npy", "varied.npy", "targets.npy", "lengths.npy"}
    h.check(set(spec) == {"sha256", "version", "n"} and spec["n"] == N and
            spec["version"] == "hand-numbers-training-v1" and set(spec["sha256"]) == files
            and {p.name for p in root.iterdir()} == files | {"hashes.json"}, "Unexpected training set")

    def array(name, shape, dtype):
        p = root / (name + ".npy")
        h.check(h.digest(p) == spec["sha256"][p.name], "Changed training file")
        a = np.load(p, allow_pickle=False)
        h.check(a.dtype.str == dtype and a.flags.c_contiguous and a.shape == shape, "Changed layout")
        return a

    targets = array("targets", (N, 6), "<i4")
    lengths = array("lengths", (N,), "<i4")
    h.check((lengths >= 0).all() and (lengths <= 6).all()
            and np.bincount(lengths).tolist() == [8992]*3 + [11240]*4
            and np.array_equal(targets != 0, np.arange(6) < lengths[:, None])
            and targets.min() == 0 and targets.max() <= 10, "Invalid targets")
    images = array(arm, (N, h.HEIGHT, h.WIDTH), "|u1")
    return torch.from_numpy(images), torch.from_numpy(targets).long(), torch.from_numpy(lengths).long()


def lr(step):
    if step <= WARM:
        return LR * step / WARM
    return LR * (.05 + .95 * (1 + math.cos(math.pi * (step-WARM) / (STEPS-WARM))) / 2)


def shrink(ink, scale):
    """Same transforms for both arms. Keep aspect ratio, never cut the field."""
    theta = torch.zeros((len(ink), 2, 3), device=ink.device, dtype=torch.float)
    theta[:, 0, 0] = theta[:, 1, 1] = scale.reciprocal()
    grid = F.affine_grid(theta, ink.shape, align_corners=False)
    out = F.grid_sample(ink, grid, padding_mode="border", align_corners=False)
    return out.contiguous(memory_format=torch.channels_last)


def start(seed):
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return h.FieldModel()


def train(args):
    t0 = time.perf_counter()
    h.check(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Expected one BF16 GPU")
    meta = h.environment()
    h.check("L40S" in meta["device"] and meta["torch"] == "2.8.0+cu128", "Unexpected runtime")
    images, labels, lengths = read(args.train, args.pin, args.arm)
    model = start(args.seed)
    init = sha256(save(model.state_dict())).hexdigest()
    params = sum(p.numel() for p in model.parameters())
    model.to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    images, labels = images.cuda(), labels.cuda()
    rng = torch.Generator(device="cpu").manual_seed(args.seed + 2026)
    args.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    records = []
    plan = sha256()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stamp = datetime.now(timezone.utc).isoformat()
    begin = time.perf_counter()
    for epoch in range(EPOCHS):
        ts = time.perf_counter()
        indices = torch.randperm(N, generator=rng)
        codes = torch.randint(len(SCALES), (N,), generator=rng)
        for item in (indices, codes):
            plan.update(item.numpy().astype("<i4").tobytes())
        order = indices.cuda().view(-1, BATCH)
        scales = torch.tensor(SCALES)[codes].cuda().view(-1, BATCH)
        sizes = lengths[indices].view(-1, BATCH)
        denom = sizes.clamp_min(1).float().cuda()
        total = torch.zeros((), device="cuda")
        for b, idx in enumerate(order):
            step = epoch * (N // BATCH) + b + 1
            opt.param_groups[0]["lr"] = lr(step)
            opt.zero_grad(set_to_none=True)
            x = shrink(h.ink_tensor(images[idx]), scales[b])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = (h.losses(logits, labels[idx], sizes[b]) / denom[b]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.detach()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - ts
        mean = total.item() / len(order)
        h.check(math.isfinite(mean), "Diverged")
        row = dict(epoch=epoch+1, steps=step, loss=mean, seconds=seconds)
        print(json.dumps(row), flush=True)
        records.append(row)
    wall = time.perf_counter() - begin
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    h.check(all(torch.isfinite(v).all().item() for v in state.values()), "Invalid final tensors")
    weights = args.out / "field.safetensors"
    save_file(state, weights)
    record = dict(version=h.VERSION, env=meta, start=stamp, seed=args.seed, arm=args.arm,
                  train_pin=args.pin, training_code=h.digest(Path(__file__)), init=init,
                  params=params, plan=plan.hexdigest(), epochs=records, n=N, batch=BATCH,
                  peak_lr=LR, warmup=WARM, scales=SCALES, steps=step, weights=h.digest(weights),
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),
                  seconds=wall, fields_per_second=N*EPOCHS/wall, elapsed=time.perf_counter()-t0)
    h.write_json(args.out / "training.json", record)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--arm", choices=h.ARMS, required=True)
    p.add_argument("--seed", type=int, choices=h.SEEDS, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())
