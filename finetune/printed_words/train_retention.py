"""Paired reweighting and parent frame distillation on the locked mixed-script training panel."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

import train_numerals as base
from train_scratch import accuracy, augment, normalize, rates
from ink import require, digest


PANEL = "6de39accd247cf8a333708e9326ad5e4f81421ca4a31258e94a574725c49bafa"
ARMS = {"control": (1, 0.), "latin": (4, 0.), "preserve": (1, .2), "both": (4, .2)}
TEMPERATURE = 2.


def weights(targets, alphabet, block, multiplier):
    """The first two blocks are old nonnumeric words. The final block is mixed-script practice."""
    require(targets.shape[0] == 3 * block and targets.min() >= 0 and targets.max() <= len(alphabet),
            "Unexpected retention panel")
    flags = lambda rule: torch.tensor([False]+[rule(c) for c in alphabet], device=targets.device)
    latin = flags(lambda c: c.isascii() and c.isalpha())[targets].any(1)
    numeric = flags(str.isdecimal)[targets].any(1)
    require(not numeric[:2*block].any() and numeric[2*block:].all() and latin[:block].any(),
            "Unexpected lexical and numeric blocks")
    lexical = latin & (torch.arange(len(targets), device=targets.device) < block)
    result = torch.where(lexical, float(multiplier), 1.)
    return result/result.mean(), ~numeric, int(lexical.sum())


def divergence(student, teacher, lengths, preserve):
    """Forward KL. Include every active frame, including predicted blanks. Exclude numeric crops."""
    require(student.shape == teacher.shape and student.ndim == 3 and not teacher.requires_grad,
            "Expected detached parent logits with the same shape")
    valid = torch.arange(student.shape[1], device=student.device) < lengths[:, None]
    t = TEMPERATURE
    distribution = F.log_softmax(teacher.float()/t, -1)
    logits = F.log_softmax(student.float()/t, -1)
    penalty = F.kl_div(logits, distribution, log_target=True, reduction="none").sum(-1)
    return t*t*((penalty*valid).sum(-1)/lengths * preserve).mean()


def train(model, train_data, dev, arm, teacher):
    n = len(train_data["word_images"])
    batch, epochs = base.BATCH, base.EPOCHS
    steps = n//batch
    require(n % batch == 0 and steps == 384, "Changed schedule")
    mult, coef = ARMS[arm]
    weight, protected, n_latin = weights(train_data["targets"], model.alphabet, base.panels.COUNT, mult)
    opt = torch.optim.AdamW(model.reader.parameters(), lr=base.LR, weight_decay=.015)
    require((teacher is None) == (not coef), "Unexpected parent mode")
    order_digest, random_digest, history = sha256(), sha256(), []
    for epoch in range(epochs):
        model.reader.train()
        order = torch.randperm(n, device="cuda")
        order_digest.update(order.cpu().numpy().astype("<i4").tobytes())
        random_digest.update(bytes(torch.cuda.get_rng_state().tolist()))
        start = time.monotonic()
        total = torch.zeros((3,), device="cuda")
        for i, idx in enumerate(order.split(batch)):
            rates(opt, base.LR, epoch * steps + i + 1, steps * epochs)
            opt.zero_grad(set_to_none=True)
            x, frames = augment(normalize(train_data["word_images"][idx]), train_data["frames"][idx])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model.reader(x)
                if coef:
                    with torch.no_grad():
                        reference = teacher(x)
            logp = logits.float().log_softmax(-1).transpose(0, 1).contiguous()
            sizes = train_data["sizes"][idx]
            values = F.ctc_loss(logp, train_data["targets"][idx], frames, sizes,
                                reduction="none", zero_infinity=False)
            per_example = values / sizes
            ctc = (per_example*weight[idx]).mean() if mult != 1 else per_example.mean()
            kl = divergence(logits, reference, frames, protected[idx]) if coef else ctc.new_zeros(())
            objective = ctc + coef*kl if coef else ctc
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.reader.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += torch.stack((objective.detach(), per_example.detach().mean(), kl.detach()))*len(idx)
        random_digest.update(bytes(torch.cuda.get_rng_state().tolist()))
        loss, nll, penalty = (total/n).tolist()
        elapsed = time.monotonic()-start
        point = dict(epoch=epoch+1, loss=loss, unweighted_ctc=nll, kl=penalty,
                     seconds=elapsed, words_per_second=n/elapsed, **accuracy(model, dev, batch))
        history.append(point)
        print("epoch", epoch+1, "unweighted CTC", nll, "seconds", elapsed, flush=True)
    return dict(recognition=history, latin_count=n_latin, protected_count=int(protected.sum()),
                order_sha256=order_digest.hexdigest(), rng_sha256=random_digest.hexdigest())


def run(args):
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.__version__ == "2.8.0+cu128", "Use one reviewed L40S")
    start = time.monotonic()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    model, parent = base.read_scratch.load(args.parent, base.PARENT, "cuda")
    model.cuts.eval().requires_grad_(False)
    frozen = base.fingerprint(model.cuts)
    model.reader.stem.to(memory_format=torch.channels_last)
    data, dev, recipe = base.load(args.panel, PANEL, "mixed", model.alphabet, "cuda")
    require(parent["stage"] == recipe["parent_data"] and parent["extension"]["stage"] == recipe["syllables"]
            and all(parent["scripts"][k] == recipe["scripts"][k] for k in parent["scripts"]),
            "Parent or rehearsal changed")
    initial = base.fingerprint(model.reader)
    multiplier, coef = ARMS[args.arm]
    teacher = deepcopy(model.reader).eval().requires_grad_(False) if coef else None
    torch.cuda.synchronize()
    count = len(data["frames"])
    scripts = dict(recipe["scripts"], **{"train_retention.py": digest(Path(__file__))})
    cfg = dict(architecture=base.ARCH, parent=base.PARENT, panel=PANEL, arm=args.arm, alphabet=model.alphabet,
               seed=args.seed, batch=base.BATCH, epochs=base.EPOCHS, boundary_epochs=0, frozen_cuts=frozen,
               stage=recipe["stage"], scripts=scripts, peak_lr=base.LR, rows=count,
               steps=count//base.BATCH*base.EPOCHS, gpu=str(torch.cuda.get_device_properties(0).uuid),
               torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               timestamp=datetime.now(timezone.utc).isoformat(), staging_seconds=time.monotonic()-start,
               initial=initial, latin_multiplier=multiplier, coefficient=coef, temperature=TEMPERATURE)
    args.out.mkdir(mode=0o700, exist_ok=False)
    config_path = args.out / "config.json"
    base.save_json(config_path, cfg)
    begin = time.monotonic()
    details = train(model, data, dev, args.arm, teacher)
    torch.cuda.synchronize()
    duration = time.monotonic()-begin
    require(base.fingerprint(model.cuts) == frozen and all(math.isfinite(r["loss"]) for r in details["recognition"])
            and (not coef or base.fingerprint(teacher) == initial), "A frozen parameter changed or training failed")
    state = {k: value.detach().contiguous().cpu() for k, value in model.state_dict().items()}
    require(all(torch.isfinite(x).all() for x in state.values()), "Invalid final state")
    path = args.out / "printed.safetensors"
    save_file(state, path, metadata=dict(architecture=base.ARCH, alphabet=model.alphabet,
                                         training=recipe["stage"], config_sha256=digest(config_path)))
    result = dict(cfg, **details, boundaries=[], model_sha256=digest(path),
                  reader_sha256=base.fingerprint(model.reader), fit_seconds=duration,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, total_seconds=time.monotonic()-start)
    base.save_json(args.out / "training.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    for arg in ("parent", "panel", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, choices=base.SEEDS)
    p.add_argument("--arm", required=True, choices=ARMS)
    run(p.parse_args())
