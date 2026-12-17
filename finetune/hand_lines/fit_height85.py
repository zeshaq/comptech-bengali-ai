"""Paired study 85 fits. Both conditions preserve the archived shape and stroke schedule."""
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

import height85 as height
import fit_variation as inherited
import line_crnn as line
import writer_variation as variation
from fit_line import BATCH, EPOCHS, RATE, SEEDS, PER_EPOCH, plan, rate


def sources():
    root = Path(__file__).resolve().parent
    pins = inherited.sources()
    line.check(pins["fit_variation.py"] == "e27379f4903f38b1e19c41a1219fd817b60175c7ce8cead4d7a21d631e1fcf87"
               and pins["writer_variation.py"] == "3bd5cd7dfac47bf6e1d2bc26345ca678de743d8a4510e252468d4e657326fcba",
               "Changed fitting code")
    for name in ("height85.py","check_height85.py","fit_height85.py"):
        pins[name] = line.digest(root/name)
    return pins


def final_norm(state, mode):
    values = state[height.GATE]
    norm = float(values.double().flatten().norm())
    line.check(mode in height.MODES and values.dtype == torch.float32 and values.shape == (8,128,1,1)
               and math.isfinite(norm) and (norm > 0) == (mode == "adaptive"), "Invalid height update")
    return norm


def fit(args):
    scripts = sources()
    env = line.environment()
    line.check(os.environ.get("HF_HUB_OFFLINE") == "1" and env["cuda"] == "12.8"
               and env["gpu"] == "b6199613-49c6-6fcb-4e28-4115d6bda130"
               and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
               and args.out.resolve() == args.out.absolute() and not os.path.lexists(args.out)
               and not any((p/".git").exists() for p in args.out.absolute().parents)
               and not args.out.resolve().is_relative_to(args.train.resolve()), "Use fresh isolated output")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    folder = args.out
    folder.mkdir(mode=0o700, exist_ok=False)
    data = {}
    for width, (images, targets, lengths) in line.load(args.train, True).items():
        line.validate_targets(targets, lengths, width, 161)
        data[width] = images.cuda(), targets.cuda(), lengths
    torch.manual_seed(args.seed)
    rng = torch.Generator(device="cpu").manual_seed(args.seed + 4700)
    second = torch.Generator(device="cpu").manual_seed(args.seed + variation.SEED_OFFSET)
    extra, dropout = sha256(), sha256()
    net = line.LineReader()
    init = sha256(save(net.state_dict())).hexdigest()
    height.attach(net,args.condition)
    net.to(device="cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=.01, fused=True)
    params = sum(p.numel() for p in net.parameters())
    trace, schedule = [], sha256()
    torch.cuda.synchronize()
    info = dict(start=datetime.now(timezone.utc).isoformat(), version=line.NAME, seed=args.seed,
                arm="logical", condition=args.condition, augmentation="both", env=env,
                scripts=scripts, inputs=line.TRAIN_PIN,
                extra_seed=args.seed + variation.SEED_OFFSET, tf32=False, dtype="bfloat16",
                peak_lr=RATE, warmup_steps=PER_EPOCH*3, batch=BATCH, params=params, init=init,
                prepared_seconds=time.perf_counter()-start, n=sum(line.FIT.values()))
    line.write(folder / "config.json", info)
    torch.cuda.reset_peak_memory_stats()
    step = 0
    begin = time.perf_counter()
    for epoch in range(1, EPOCHS+1):
        t0 = time.perf_counter()
        total = torch.zeros((), device="cuda")
        jobs = plan(rng, schedule, data, "cuda")
        extras = [variation.draws(len(idx), second, extra).cuda() for _,idx,_,_ in jobs]
        for (width, idx, sizes, table), u in zip(jobs, extras, strict=True):
            images, targets, _ = data[width]
            x = variation.augment(line.transform(images[idx]), table, u, "both")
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
        dropout.update(torch.cuda.get_rng_state().numpy().tobytes())
        avg = total.item()/sum(line.FIT.values())
        line.check(step == epoch*PER_EPOCH and math.isfinite(avg), "Invalid epoch")
        trace.append(dict(epoch=epoch, seconds=time.perf_counter()-t0, loss=avg, steps=step))
        print(json.dumps(trace[-1]), flush=True)
    wall = time.perf_counter()-begin
    state = {k: t.detach().contiguous().cpu() for k, t in net.state_dict().items()}
    line.check(all(torch.isfinite(t).all() for t in state.values()), "Invalid final weights")
    norm = final_norm(state,args.condition)
    line.check(scripts == sources(), "Changed sources during fit")
    weights = folder / "lines.safetensors"
    save_file(state, weights)
    line.write(folder / "training.json", dict(info, epochs=trace, plan=schedule.hexdigest(), gate_norm=norm,
               variations=extra.hexdigest(), device_rng=dropout.hexdigest(),
               peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
               steps=step, seconds=wall, lines_per_second=info["n"]*EPOCHS/wall,
               weights=line.digest(weights), elapsed=time.perf_counter()-start))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--condition", choices=height.MODES, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    fit(p.parse_args())
