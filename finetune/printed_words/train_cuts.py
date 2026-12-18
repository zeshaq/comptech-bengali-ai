"""Train only the cut classifier with matched additional exposure to tight or original spacing."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

import cut_training_data as data
from ink import digest, require
import read_scratch

PARENT = "ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2"
BATCH = 512
EPOCHS = 8
PEAK = .001
ARMS = ("replay", "narrow")


class _NonoverlapPool(torch.autograd.Function):
    """The fixed 2 x 4 map consists of two disjoint 2 x 2 pooling windows."""
    @staticmethod
    def forward(ctx, x):
        require(x.ndim == 4 and x.shape[-2:] == (2, 4), "Expected two disjoint square windows")
        return F.adaptive_avg_pool2d(x, (1, 2))

    @staticmethod
    def backward(ctx, gradient):
        # Every input has exactly one output parent. No scatter or atomic addition is needed.
        return gradient.repeat_interleave(2, -2).repeat_interleave(2, -1).mul(.25)


class NonoverlapPool(torch.nn.Module):
    def forward(self, x):
        return _NonoverlapPool.apply(x)


def rate(step, steps):
    warm = min(200, max(1, steps // 12))
    return PEAK * min(1., step / warm) * (.04 + .96 * .5 * (1 + math.cos(math.pi * step / steps)))


def fingerprint(model):
    """Fingerprint all reader parameters and running buffers before and after the experiment."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode() + b"\0")
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def choose(index, arm, count):
    require(arm in ARMS, "Unrecognized arm")
    return index % count if arm == "replay" else index


def train(network, inputs, arm):
    """Pair every original candidate with the same-label second view, even for unchanged masks."""
    masks, widths, y = (inputs[k] for k in ("masks", "widths", "targets"))
    n = len(y)
    masks, widths = masks.flatten(0, 1), widths.flatten(0, 1)
    require(masks.shape == (n * 2, 32, 64) and widths.shape == (n * 2,), "Invalid paired tensors")
    opt = torch.optim.AdamW(network.parameters(), lr=PEAK, foreach=False)
    steps = math.ceil(2 * n / BATCH) * EPOCHS
    step = 0
    pos = y.float().mean()
    weight = torch.sqrt((1 - pos) / pos)
    history = []
    orders = hashlib.sha256()
    torch.cuda.synchronize()
    start = time.monotonic()
    for epoch in range(EPOCHS):
        network.train()
        order = torch.randperm(2 * n, device=y.device)
        orders.update(order.cpu().numpy().tobytes())
        loss_sum = torch.zeros((), device=y.device, dtype=torch.float64)
        for idx in order.split(BATCH):
            step += 1
            for group in opt.param_groups:
                group["lr"] = rate(step, steps)
            key = choose(idx, arm, n)
            targets = y[idx % n].float()
            raw = masks[key].unsqueeze(1).float().div_(255).contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = network(raw, widths[key])
            loss = F.binary_cross_entropy_with_logits(logits.float(), targets, pos_weight=weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5., error_if_nonfinite=True, foreach=False)
            opt.step()
            loss_sum += loss.detach().double() * len(idx)
        value = loss_sum.item() / (2 * n)
        require(math.isfinite(value) and value > 0, "Invalid loss")
        history.append(value)
        print("epoch", epoch + 1, "steps", step, "mean weighted BCE", value, flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    require(step == steps, "Incomplete schedule")
    return dict(weighted_bce=history, seconds=elapsed, order_sha256=orders.hexdigest(), steps=step,
                presentations=2 * n * EPOCHS, positive_weight=weight.item())


def run(args):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == "NVIDIA L40S" and torch.__version__ == "2.8.0+cu128"
            and torch.version.cuda == "12.8", "One reserved L40S and pinned deterministic runtime required")
    require(not args.out.is_symlink() and not args.out.exists()
            and not any((p / ".git").exists() for p in args.out.resolve().parents), "Use new private storage")
    torch.manual_seed(data.SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    timestamp = datetime.now(timezone.utc).isoformat()
    arrays = data.load(args.inputs, args.receipt)
    inputs = {name: torch.from_numpy(x).to("cuda") for name, x in arrays.items()}
    model, _ = read_scratch.load(args.parent, PARENT, "cuda")
    model.reader.requires_grad_(False)
    pool = model.cuts.features[-2]
    require(isinstance(pool, torch.nn.AdaptiveAvgPool2d) and pool.output_size == (1, 2),
            "Unexpected cut architecture")
    model.cuts.features[-2] = NonoverlapPool()
    model.cuts.features.to(memory_format=torch.channels_last)
    reader = fingerprint(model.reader)
    initial = fingerprint(model.cuts)
    training = train(model.cuts, inputs, args.arm)
    require(not model.reader.training and reader == fingerprint(model.reader)
            and all(p.grad is None for p in model.reader.parameters()), "Reader changed")
    state = {name: t.detach().contiguous().cpu() for name, t in model.cuts.state_dict().items()}
    require(all(torch.isfinite(x).all() for x in state.values()) and initial != fingerprint(model.cuts),
            "Missing or invalid update")
    files = ("ink.py", "cut_training_data.py", "read_scratch.py", "scratch_net.py", "train_cuts.py")
    args.out.mkdir(mode=0o700)
    config = dict(arm=args.arm, parent=PARENT, inputs=args.receipt, seed=data.SEED, batch=BATCH,
                  epochs=EPOCHS, peak=PEAK, reader_sha256=reader, initial_cuts_sha256=initial,
                  parameters=sum(p.numel() for p in model.cuts.parameters()), timestamp=timestamp,
                  pooling_backward="disjoint-2x2",
                  scripts={n: digest(Path(__file__).with_name(n)) for n in files}, torch=torch.__version__,
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), strict=True,
                  device=str(torch.cuda.get_device_properties(0).uuid))
    with (args.out / "config.json").open("x") as f:
        print(json.dumps(config, sort_keys=True, allow_nan=False), file=f)
    path = args.out / "cuts.safetensors"
    save_file(state, path, metadata=dict(parent=PARENT, config_sha256=digest(args.out / "config.json")))
    result = dict(config, **training, cuts_sha256=digest(path), final_state_sha256=fingerprint(model.cuts),
                  elapsed=time.monotonic() - start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with (args.out / "training.json").open("x") as f:
        print(json.dumps(result, sort_keys=True, allow_nan=False), file=f)
    print("completed", args.arm, result["cuts_sha256"], training["seconds"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    run(parser.parse_args())
