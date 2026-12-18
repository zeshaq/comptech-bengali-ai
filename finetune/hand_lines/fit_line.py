"""Matched CTC line fits on an isolated training partition only."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

from safetensors.torch import save, save_file
import torch

import line_crnn as line
import order


SEEDS = (1217, 1218, 1219)
BATCH = 64
EPOCHS = 64
RATE = .0012
PER_EPOCH = sum(math.ceil(n/BATCH) for n in line.FIT.values())
STEPS = PER_EPOCH * EPOCHS


def rate(step):
    warm = 3*PER_EPOCH
    if step <= warm:
        return RATE*step/warm
    return RATE*(.025 + .975*(1+math.cos(math.pi*(step-warm)/(STEPS-warm)))/2)


def recode(labels, sizes):
    new = torch.zeros_like(labels)
    for i, (row, n) in enumerate(zip(labels.tolist(), sizes.tolist(), strict=True)):
        ids = row[:n]
        target = order.encode(ids)
        line.check(len(target) == n and order.decode(target) == (ids, 0), "Lossy label encoding")
        new[i, :n] = torch.tensor(target)
    return new


def batches(rng, bins):
    groups = []
    for width, n in bins.items():
        perm = torch.randperm(n, generator=rng)
        chunks = torch.tensor_split(perm, math.ceil(n/BATCH))
        groups += [(width, chunk) for chunk in chunks]
    return [groups[k] for k in torch.randperm(len(groups), generator=rng).tolist()]


def plan(rng, schedule, data, device):
    """Hash CPU random draws and indices before transferring to the card."""
    result = []
    for width, idx in batches(rng, line.FIT):
        table = torch.rand((len(idx), 6), generator=rng)
        schedule.update(width.to_bytes(4, "little") + len(idx).to_bytes(4, "little"))
        schedule.update(idx.numpy().astype("<i4").tobytes())
        schedule.update(table.numpy().astype("<f4").tobytes())
        lengths = data[width][2][idx]
        result.append((width, idx.to(device), lengths, table.to(device)))
    return result


def fit(args):
    env = line.environment()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    folder = args.out
    folder.mkdir(mode=0o700, exist_ok=False)
    data = {}
    for width, (images, targets, lengths) in line.load(args.train, True).items():
        if args.arm == "reordered":
            targets = recode(targets, lengths)
        line.validate_targets(targets, lengths, width, 164)
        data[width] = images.cuda(), targets.cuda(), lengths
    torch.manual_seed(args.seed)
    rng = torch.Generator(device="cpu").manual_seed(args.seed + 4700)
    net = line.LineReader()
    init = sha256(save(net.state_dict())).hexdigest()
    net.to(device="cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=.01, fused=True)
    params = sum(p.numel() for p in net.parameters())
    trace, schedule = [], sha256()
    torch.cuda.synchronize()
    info = dict(start=datetime.now(timezone.utc).isoformat(), version=line.NAME, seed=args.seed,
                arm=args.arm, env=env, trainer=line.digest(Path(__file__)), inputs=line.TRAIN_PIN,
                peak_lr=RATE, warmup_steps=PER_EPOCH*3, batch=BATCH, params=params, init=init,
                prepared_seconds=time.perf_counter()-start, n=sum(line.FIT.values()))
    line.write(folder / "config.json", info)
    torch.cuda.reset_peak_memory_stats()
    step = 0
    begin = time.perf_counter()
    for epoch in range(1, EPOCHS+1):
        t0 = time.perf_counter()
        total = torch.zeros((), device="cuda")
        for width, idx, sizes, table in plan(rng, schedule, data, "cuda"):
            images, targets, _ = data[width]
            x = line.augment(line.transform(images[idx]), table)
            step += 1
            optimizer.param_groups[0]["lr"] = rate(step)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = net(x)
            nll = line.loss(logits, targets[idx], sizes)
            (nll * (len(idx)/BATCH)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
            total += nll.detach()*len(idx)
        torch.cuda.synchronize()
        avg = total.item()/sum(line.FIT.values())
        line.check(step == epoch*PER_EPOCH and math.isfinite(avg), "Invalid epoch")
        trace.append(dict(epoch=epoch, seconds=time.perf_counter()-t0, loss=avg, steps=step))
        print(json.dumps(trace[-1]), flush=True)
    wall = time.perf_counter()-begin
    state = {k: t.detach().contiguous().cpu() for k, t in net.state_dict().items()}
    line.check(all(torch.isfinite(t).all() for t in state.values()), "Invalid final weights")
    weights = folder / "lines.safetensors"
    save_file(state, weights)
    line.write(folder / "training.json", dict(info, epochs=trace, plan=schedule.hexdigest(),
               peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
               steps=step, seconds=wall, lines_per_second=info["n"]*EPOCHS/wall,
               weights=line.digest(weights), elapsed=time.perf_counter()-start))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--arm", choices=line.ARMS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    fit(p.parse_args())
