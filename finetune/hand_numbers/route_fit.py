"""Learn only whether an isolated field contains handwritten Bengali digits."""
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
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save, save_file

import hand_ctc as h
import fit_hand as base

VERSION = "hand-number-router-v1"
POS = "dc2918f1b32d809cc57ae445823f5dd3d51626e5a6a0592d82003301d0f48a3a"
INDICES = "3e1e41c5b0096aa3fe33b07ee26e604511a2ce086ca3ecbfed4a1cecb89a9b75"
NEG = {
    "distinct": ("hand-distractors-v1", "81ea7de14c5d2039e2f4a7ef6d961ec81c3b4e34000962732a342038c8491fa0"),
    "repeat": ("hand-distractors-repeat-v1", "98a162aa34e9084087022010b9cdf793e07fc51e703f09c396a7e164ed6dd473"),
    "intruder": ("hand-distractors-intruder-v1", "1b84badb17eacbaaf9da01ce12e4c68c807010151fbbc8aad15bf3c614bfe5da"),
}
FROZEN = {"fit_hand.py": "7e2898a04284478316a39954ffc74017b90bbf5e791e5f37c7161e4ba085bcba",
          "hand_ctc.py": "8640bf343ac4c64cd21e1c2c317b03542b66bfce2a71dd5652344dd04d5b7099"}
PAIRS, BLANKS = 62944, 8992
P, B = 112, 16
BATCH, N, EPOCHS = 2*P+B, 2*PAIRS+BLANKS, 12
BATCHES, WARM, LR = PAIRS//P, 240, .0015
STEPS = EPOCHS * BATCHES


def scripts():
    paths = [Path(p) for p in (__file__, base.__file__, h.__file__)]
    pins = {path.name: h.digest(path) for path in paths}
    h.check(all(path.resolve().parent == paths[0].resolve().parent for path in paths)
            and all(pins[k] == v for k, v in FROZEN.items()), "Unexpected local imports")
    return pins


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        stages, width = [], 1
        for channels in (16, 32, 64, 96):
            stages.extend([h.layer(width, channels, stride=2), h.Residual(channels)])
            width = channels
        self.encoder = nn.Sequential(*stages)
        self.classifier = nn.Linear(width*2, 1)

    def forward(self, x):
        h.check(x.ndim == 4 and tuple(x.shape[1:]) == (1, h.HEIGHT, h.WIDTH), "Expected full-width fields")
        y = self.encoder(x)
        features = torch.cat((y.mean((2, 3)), y.amax((2, 3))), dim=1)
        return self.classifier(features).flatten().float()


def negatives(directory, arm):
    version, pin = NEG[arm]
    manifest = directory / "hashes.json"
    name = "distractors.npy"
    h.check(not directory.is_symlink() and h.digest(manifest) == pin
            and {p.name for p in directory.iterdir()} == {name, "hashes.json"}, "Changed negative set")
    spec = json.loads(manifest.read_bytes())
    h.check(spec == dict(version=version, n=PAIRS, indices=INDICES, positives=POS,
                         sha256={name: h.digest(directory / name)}), "Different negative stage")
    rows = np.load(directory / name, allow_pickle=False)
    h.check(rows.shape == (PAIRS, h.HEIGHT, h.WIDTH) and rows.dtype == np.uint8 and rows.flags.c_contiguous,
            "Changed negative pixels")
    return torch.from_numpy(rows)


def indices(lengths):
    occupied = torch.nonzero(lengths > 0).flatten()
    empty = torch.nonzero(lengths == 0).flatten()
    h.check(len(occupied) == PAIRS and len(empty) == BLANKS
            and sha256(occupied.numpy().astype("<u4").tobytes()).hexdigest() == INDICES,
            "Row pairing changed")
    return occupied, empty


def plan(rng, stream):
    pairs = torch.randperm(PAIRS, generator=rng).view(BATCHES, P)
    blanks = torch.randperm(BLANKS, generator=rng).view(BATCHES, B)
    codes = torch.randint(len(base.SCALES), (BATCHES, P+B), generator=rng)
    for item in (pairs, blanks, codes):
        stream.update(item.numpy().astype("<i4").tobytes())
    # Pixels are stored in contiguous positive, non-target and blank blocks.
    order = torch.cat((pairs, pairs+PAIRS, blanks+2*PAIRS), 1)
    scales = torch.tensor(base.SCALES)[torch.cat((codes[:, :P], codes), 1)]
    return order, scales


def lr(step):
    if step <= WARM:
        return LR*step/WARM
    return LR * (.05 + .95 * (1+math.cos(math.pi*(step-WARM)/(STEPS-WARM)))/2)


def train(args):
    start = time.perf_counter()
    h.check(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Expected one BF16 device")
    env = h.environment()
    h.check(env["device"] == "NVIDIA L40S" and env["torch"] == "2.8.0+cu128" and env["cuda"] == "12.8",
            "Unexpected lab runtime")
    pins = scripts()
    originals, _, lengths = base.read(args.train, POS, "varied")
    occupied, empty = indices(lengths)
    other = negatives(args.negatives, args.arm)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Router()
    init = sha256(save(model.state_dict())).hexdigest()
    params = sum(p.numel() for p in model.parameters())
    model.to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    source = originals.cuda()
    pixels = torch.cat((source[occupied.cuda()], other.cuda(), source[empty.cuda()]))
    del source, other, originals
    target = (torch.arange(BATCH, device="cuda") < P).float()
    rng = torch.Generator().manual_seed(args.seed + 2026)
    stream, records = sha256(), []
    args.out.mkdir(mode=0o700, exist_ok=False)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    stamp = datetime.now(timezone.utc).isoformat()
    begin = time.perf_counter()
    for epoch in range(EPOCHS):
        ts = time.perf_counter()
        permutation, scale = plan(rng, stream)
        permutation, scale = permutation.cuda(), scale.cuda()
        total = torch.zeros(4, device="cuda")
        for b in range(BATCHES):
            step = epoch * BATCHES + b + 1
            opt.param_groups[0]["lr"] = lr(step)
            opt.zero_grad(set_to_none=True)
            x = base.shrink(h.ink_tensor(pixels[permutation[b]]), scale[b])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            passed = (logits.detach() >= 0).float()
            total += torch.stack((loss.detach(), passed[:P].sum(), passed[P:2*P].sum(), passed[2*P:].sum()))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - ts
        avg, tp, false, blank = total.tolist()
        h.check(math.isfinite(avg), "Invalid training loss")
        row = dict(epoch=epoch+1, steps=step, loss=avg/BATCHES, positive_pass=int(tp),
                   negative_pass=int(false), blank_pass=int(blank), seconds=elapsed)
        records.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    wall = time.perf_counter()-begin
    state = {k: value.detach().cpu().contiguous() for k, value in model.state_dict().items()}
    h.check(all(torch.isfinite(v).all().item() for v in state.values()), "Invalid final tensors")
    weights = args.out / "router.safetensors"
    save_file(state, weights)
    result = dict(version=VERSION, arm=args.arm, seed=args.seed, env=env, start=stamp, scripts=pins,
                  positives=POS, negatives=NEG[args.arm][1], indices=INDICES, init=init, plan=stream.hexdigest(),
                  epochs=records, params=params, n=N, pairs=PAIRS, blanks=BLANKS, steps=step,
                  batch=BATCH, scales=base.SCALES, peak_lr=LR, warmup=WARM, weights=h.digest(weights),
                  peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                  seconds=wall, fields_per_second=N*EPOCHS/wall, elapsed=time.perf_counter()-start)
    h.write_json(args.out / "training.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("train", "negatives", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--arm", choices=NEG, required=True)
    cli.add_argument("--seed", type=int, choices=h.SEEDS, required=True)
    train(cli.parse_args())
