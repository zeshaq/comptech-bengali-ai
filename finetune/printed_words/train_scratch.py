"""Fit only synthetic printed examples. The final epoch is fixed in advance."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from ink import digest, require
import scratch_data as data
from scratch_net import ARCH, PrintedModel, transcripts

SEED = 1217


def rates(optimizer, peak, current, total):
    fraction = current / total
    warm = min(200, max(1, total // 12))
    lr = peak * min(1., current / warm) * (.04 + .96 * .5 * (1 + math.cos(math.pi * fraction)))
    for group in optimizer.param_groups:
        group["lr"] = lr


def normalize(x):
    return x.unsqueeze(1).to(torch.float32).div_(255).contiguous(memory_format=torch.channels_last)


def augment(x, lengths):
    """Small affine and stroke perturbations. Keep step counts tied to the resized width."""
    n = x.shape[0]
    noise = torch.rand(n, 6, device=x.device) * 2 - 1
    theta = x.new_zeros(n, 2, 3)
    scale = torch.maximum(1 + noise[:, 0] * .12, lengths / 64)
    theta[:, 0, 0] = scale
    theta[:, 0, 1] = noise[:, 1] * .012
    theta[:, 0, 2] = scale - 1 + noise[:, 2] * .008
    theta[:, 1, 1] = 1 + noise[:, 3] * .05
    theta[:, 1, 2] = noise[:, 4] * .05
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    pixels = F.grid_sample(x, grid, align_corners=False)
    delta = F.max_pool2d(pixels, (3, 3), stride=1, padding=1) - pixels
    gain = noise[:, 5].view(-1, 1, 1, 1) * .20
    pixels = (pixels + gain * delta + .015 * torch.randn_like(pixels)).clamp_(0., 1.)
    return pixels.contiguous(memory_format=torch.channels_last), torch.ceil(lengths / scale).long().clamp_max_(64)


def train_cut(model, train, dev, n_epochs, batch):
    opt = torch.optim.AdamW(model.cuts.parameters(), lr=.002)
    n = len(train["cuts"])
    steps = math.ceil(n / batch)
    pos = train["labels_cut"].mean()
    weight = torch.sqrt((1 - pos) / pos)
    history = []
    for epoch in range(n_epochs):
        model.cuts.train()
        order = torch.randperm(n, device="cuda")
        for i, idx in enumerate(order.split(batch)):
            rates(opt, .002, epoch * steps + i + 1, n_epochs * steps)
            opt.zero_grad(set_to_none=True)
            x = normalize(train["cuts"][idx])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model.cuts(x, train["widths"][idx])
            loss = F.binary_cross_entropy_with_logits(logit.float(), train["labels_cut"][idx], pos_weight=weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.cuts.parameters(), 5., error_if_nonfinite=True)
            opt.step()
        model.cuts.eval()
        with torch.inference_mode():
            sizes = zip(dev["cuts"].split(batch), dev["widths"].split(batch), strict=True)
            pred = torch.cat([model.cuts(normalize(x), width) for x, width in sizes]) >= 0
            gold = dev["labels_cut"].bool()
            point = dict(epoch=epoch + 1, missed=int((gold & ~pred).sum()), extra=int((~gold & pred).sum()))
            history.append(point)
            print("boundary development", point, flush=True)
    return history


@torch.inference_mode()
def accuracy(model, dev, batch):
    model.reader.eval()
    texts = []
    for x, frames in zip(dev["word_images"].split(batch), dev["frames"].split(batch), strict=True):
        logits = model.reader(normalize(x))
        texts.extend(t for t, _ in transcripts(logits, frames, model.alphabet))
    exact = sum(a == b for a, b in zip(texts, dev["texts"], strict=True))
    return dict(exact=exact, empty=texts.count(""), n=len(texts))


def train_reader(model, train, dev, n_epochs, batch, peak):
    opt = torch.optim.AdamW(model.reader.parameters(), lr=peak, weight_decay=.015)
    n = len(train["word_images"])
    steps = math.ceil(n / batch)
    history = []
    for epoch in range(n_epochs):
        model.reader.train()
        order = torch.randperm(n, device="cuda")
        start = time.monotonic()
        total = torch.zeros((), device="cuda")
        for i, idx in enumerate(order.split(batch)):
            rates(opt, peak, epoch * steps + i + 1, steps * n_epochs)
            opt.zero_grad(set_to_none=True)
            x, frames = augment(normalize(train["word_images"][idx]), train["frames"][idx])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.reader(x)
            logp = logits.float().log_softmax(-1).transpose(0, 1).contiguous()
            loss = F.ctc_loss(logp, train["targets"][idx], frames, train["sizes"][idx],
                              reduction="mean", zero_infinity=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.reader.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(idx)
        nll = float(total / n)
        duration = time.monotonic() - start
        point = dict(epoch=epoch + 1, loss=nll, seconds=duration, words_per_second=n / duration,
                     **accuracy(model, dev, batch))
        print("recognition development", point, flush=True)
        history.append(point)
    return history


def run(args):
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.__version__ == "2.8.0+cu128", "Use one reserved lab card")
    summary, alphabet = data.summary(args.root, args.expected)
    require(1 <= args.epochs <= 60 and 1 <= args.boundary_epochs <= 32 and .0001 <= args.lr <= .01
            and args.batch in (64, 128, 192, 256, 384), "Unsupported optimizer settings")
    args.out.mkdir(mode=0o700, exist_ok=False)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    root = Path(__file__).resolve().parent
    scripts = {name: digest(root / name) for name in ("ink.py", "scratch_data.py", "scratch_net.py",
                                                      "train_scratch.py")}
    stamp = datetime.now(timezone.utc).isoformat()
    config = dict(architecture=ARCH, seed=SEED, batch=args.batch, epochs=args.epochs, peak_lr=args.lr,
                  boundary_epochs=args.boundary_epochs, stage=args.expected, scripts=scripts,
                  timestamp=stamp, gpu=str(torch.cuda.get_device_properties(0).uuid), torch=torch.__version__,
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), alphabet=alphabet,
                  attention="none", source="invented printed words and lines only")
    model = PrintedModel(alphabet).to("cuda")
    model.cuts.features.to(memory_format=torch.channels_last)
    model.reader.stem.to(memory_format=torch.channels_last)
    train, dev, stats = data.load(args.root, summary, alphabet, "cuda")
    if args.extension:
        import supplement
        require(args.expected == data.FULL and (args.epochs, args.boundary_epochs, args.batch, args.lr)
                == (20, 6, 192, .0015), "Use matched full schedules for printed supplements")
        scripts["supplement.py"] = digest(root / "supplement.py")
        config["extension"] = supplement.extend(train, dev, alphabet, args.extension, args.added)
    elif args.added:
        raise ValueError("Supplement supplied without a training mode")
    config.update(training_parameters=sum(p.numel() for p in model.parameters()), data=stats,
                  staging_seconds=time.monotonic() - start)
    with (args.out / "config.json").open("x") as stream:
        print(json.dumps(config, allow_nan=False), file=stream)
    print("staged", stats, flush=True)
    start_fit = time.monotonic()
    history_cut = train_cut(model, train, dev, args.boundary_epochs, 512)
    history_rec = train_reader(model, train, dev, args.epochs, args.batch, args.lr)
    fit_seconds = time.monotonic() - start_fit
    path = args.out / "printed.safetensors"
    state = {name: v.detach().contiguous().cpu() for name, v in model.state_dict().items()}
    require(all(torch.isfinite(v).all() for v in state.values()), "Invalid final state")
    save_file(state, path, metadata=dict(architecture=ARCH, alphabet=alphabet, training=args.expected,
                                         config_sha256=digest(args.out / "config.json")))
    report = dict(config, boundaries=history_cut, recognition=history_rec, model_sha256=digest(path),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, fit_seconds=fit_seconds,
                  total_seconds=time.monotonic() - start)
    with (args.out / "training.json").open("x") as stream:
        print(json.dumps(report, allow_nan=False, indent=2), file=stream)
    print("final", history_rec[-1]["exact"], report["model_sha256"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--boundary-epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--extension", choices=("replay", "syllables"))
    parser.add_argument("--added", nargs=2, metavar=("DIRECTORY", "SHA256"))
    run(parser.parse_args())
