"""Train one frozen-replay spacing arm. Supply the pinned study 59 Varied training.json.

Use a fresh process and output for each of varied, relative, focus and both.
All four consume exactly the Varied arrays. No development inputs are needed.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

import spacing78 as net
import train_spacing59 as old
from train_spacing59 import digest, require, train, trial


BASE_SCRIPT = "8c5de30387fba90b87f38def3a4628a78fa551ee111f5daf0255edf2bd478010"
PREVIOUS = "e1b1d50bb696d54a353a6dc8154857d333ca4cd2230a5010a3216f5d90662c9a"
RECEIPT = "53db9eedde7f15dda80f001409724c1f9cd221fad751e4dd6de8bff24ccdceb2"
GPU = "e63a04a49530fdf3c285d1d83a16455aebba9777da19fe198db9d474664ac42e"
RELATIVE_INITIAL = "2df696b68c4b106d9ce9633aa9c8cb182a080031d0867bcf2571ca825dae1b80"
encode = trial.observer.encode


def receipt(config, weights):
    names = ("training.json", "config.json", "context.safetensors")
    body = "".join(f"{pin}  {name}\n" for pin, name in zip((PREVIOUS, config, weights), names, strict=True))
    return sha256(body.encode("ascii")).hexdigest()


def previous(path):
    """Bind the historical host hashes without loading a previous context model."""
    require(path.is_file() and not path.is_symlink(), "Missing historical training report")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == PREVIOUS, "Wrong Varied training report")
    doc = json.loads(raw)
    require(encode(doc) == raw and sha256(encode(doc["config"])).hexdigest() == doc["config_sha256"]
            and receipt(doc["config_sha256"], doc["weights"]) == RECEIPT, "Changed Varied receipt")
    return doc


def original_config(narrow, frozen):
    """Reconstruct the complete old recipe from the current code and frozen input fingerprints."""
    here = Path(__file__).resolve().parent
    paths = (Path(m.__file__) for m in (net, old, old.prior, train, trial, net.base))
    require(net.base is old.net and all(not p.is_symlink() and p.resolve().parent == here for p in paths)
            and digest(Path(old.__file__)) == BASE_SCRIPT, "Changed inherited sources")
    return dict(architecture=old.net.ARCH, arm="varied", script=BASE_SCRIPT, source=train.sources(),
                history=digest(Path(old.prior.__file__)), ordinary=old.ORDINARY, receipt=train.RECEIPT,
                supplement=old.SUPPLEMENT, parent=trial.observer.MODEL, reader=trial.READER, narrow=narrow,
                frozen=frozen, batch=train.BATCH, epochs=train.EPOCHS, seed=train.SEED, peak_lr=train.LR,
                encode_batch=train.ENCODE_BATCH, trainable=157249, initial=old.INITIAL)


def config_for(model, original):
    """The zero branch has no effect on any old key or initial logit."""
    arm = model.arm
    initial = trial.fingerprint(model)
    count = sum(p.numel() for p in model.parameters())
    relative = arm in net.RELATIVE
    require(arm in net.ARMS and count == 157249 + 512*relative
            and initial == (RELATIVE_INITIAL if relative else old.INITIAL), "Wrong head or initialization")
    return dict(original, arm=arm, relative=relative, focus=arm in net.FOCUS,
                architecture=net.ARCH if relative else old.net.ARCH, trainable=count, initial=initial,
                base_initial=old.INITIAL, base_script=BASE_SCRIPT, previous=PREVIOUS,
                script=digest(Path(__file__)), extension=digest(Path(net.__file__)))


@torch.no_grad()
def initial_probe(model):
    """Exercise padding, edges and ties without another exposure to any training presentation."""
    device = model.stem.weight.device
    lengths = torch.tensor([0, 1, 2, 3, 7, 16, 33, 51])
    valid = torch.arange(51) < lengths[:, None]
    i = torch.arange(len(lengths)*51*134).reshape(len(lengths), 51, 134)
    x = ((i % 53).float()-26)/32
    x[..., 129:132] = ((i[..., 129:132] % 5).float()+1)/8
    x[~valid] = x[0, 0].clone()
    x, valid = x.to(device), valid.to(device)
    ref = old.net.Network.forward(model, x, valid)
    out = model(x, valid)
    result = train.fingerprint(out)
    require(torch.isfinite(out).all() and result == train.fingerprint(ref), "Initial logit bytes changed")
    return result


def optimize(model, features, truth, key, valid, epochs, batch):
    """Reuse the original BCE path. Only the focus arms need a new loss in the same schedule."""
    if model.arm not in net.FOCUS:
        metrics = train.optimize(model, features, truth, key, valid, epochs, batch)
        return metrics, metrics["losses"]
    opt = torch.optim.AdamW(model.parameters(), lr=train.LR, weight_decay=.01, foreach=False)
    generator = torch.Generator(device="cpu").manual_seed(train.SEED)
    total = math.ceil(len(key)/batch)*epochs
    warm = max(1, total//16)
    orders = sha256()
    steps = 0
    history, bce = [], []
    labels = truth[key % len(truth)].float()
    seen = int(valid.sum())
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(key), generator=generator)
        orders.update(perm.numpy().tobytes())
        epoch_loss = torch.zeros((), device=features.device, dtype=torch.float64)
        epoch_bce = torch.zeros_like(epoch_loss)
        for ids in perm.to(features.device).split(batch):
            steps += 1
            frac = max(0, steps-warm) / max(1, total-warm)
            lr = train.LR * min(1., steps/warm) * (.05 + .95 * (1 + math.cos(math.pi * frac))/2)
            for group in opt.param_groups:
                group["lr"] = lr
            mask = valid[ids]
            x = features[key[ids]]
            opt.zero_grad(set_to_none=True)
            logits = model(x, mask)
            losses = F.binary_cross_entropy_with_logits(logits, labels[ids], reduction="none")
            loss_sum = net.focus_loss(losses, mask)
            loss = loss_sum / mask.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True, foreach=False)
            opt.step()
            epoch_loss += loss_sum.detach().double()
            epoch_bce += losses.detach().masked_fill(~mask, 0).sum().double()
        history.append(epoch_loss.item()/seen)
        bce.append(epoch_bce.item()/seen)
        require(0 < history[-1] < math.inf and 0 < bce[-1] < math.inf, "Invalid objective")
    require(steps == total, "Lost update")
    metrics = dict(steps=steps, losses=history, order=orders.hexdigest(), tokens_per_epoch=seen,
                   positives_per_epoch=int(labels.masked_fill(~valid, 0).sum().item()))
    return metrics, bce


def check_fit(anchor, arm, metrics, final):
    prior = anchor["metrics"]
    require(arm in net.ARMS and metrics["steps"] == 4144 and metrics["tokens_per_epoch"] == 1319625
            and metrics["positives_per_epoch"] == 206336 and len(metrics["losses"]) == 14
            and all(type(v) is float and 0 < v < math.inf for v in metrics["losses"])
            and encode(dict(metrics, losses=prior["losses"])) == encode(prior),
            "Unexpected order, exposure or schedule")
    if arm == "varied":
        require(encode(metrics) == encode(prior) and final == anchor["final"],
                "Varied must reproduce every epoch loss and final tensor fingerprint")


def environment(anchor):
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    env = dict(gpu=gpu, gpu_name=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
               strict=torch.are_deterministic_algorithms_enabled(), tf32=torch.backends.cuda.matmul.allow_tf32,
               cudnn_tf32=torch.backends.cudnn.allow_tf32)
    require(sha256(gpu.encode()).hexdigest() == GPU and env["strict"] and not env["tf32"]
            and env["cudnn_tf32"] and not torch.backends.cudnn.benchmark
            and encode(env) == encode({k:anchor[k] for k in env}), "Wrong training runtime")
    return env


def run(args):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and os.environ.get("HF_HUB_OFFLINE") == "1"
            and not args.out.is_symlink() and not args.out.exists()
            and not any((p/".git").exists() for p in args.out.resolve().parents), "Fresh private offline run required")
    start = time.monotonic()
    stamp = datetime.now(timezone.utc).isoformat()
    anchor = previous(args.previous)
    info, arrays, seq = train.data.load(args.data, train.RECEIPT)
    extra = old.prior.supplement(args.extra)
    ordinary = old.inputs(args.ordinary)
    require(info["views_used"] == 63370 and info["tokens"] == 1072137, "Wrong replay")
    args.head, args.mask = "narrow", "robust"
    torch.use_deterministic_algorithms(True)
    base, device, narrow, _ = trial.initialize(args)
    base.requires_grad_(False)
    frozen = trial.fingerprint(base)
    original = original_config(narrow, frozen)
    require(encode(original) == encode(anchor["config"]), "Wrong original model, inputs or code")
    env = environment(anchor)
    torch.manual_seed(train.SEED)
    model = net.Network(args.arm).to(device)
    config = config_for(model, original)
    initial_logits = initial_probe(model)
    torch.cuda.synchronize()
    tick = time.monotonic()
    features, labels, key, valid, evidence = old.prepare(base.cuts, arrays, seq, extra, ordinary, device, "varied")
    torch.cuda.synchronize()
    encoded = time.monotonic()-tick
    require(encode(evidence) == encode(anchor["evidence"]), "Changed Varied features, keys, flags or padding")
    tick = time.monotonic()
    metrics, bce = optimize(model, features, labels, key, valid, train.EPOCHS, train.BATCH)
    torch.cuda.synchronize()
    trained = time.monotonic()-tick
    final = trial.fingerprint(model)
    check_fit(anchor, args.arm, metrics, final)
    require(final != config["initial"] and trial.fingerprint(base) == frozen
            and all(p.grad is None for p in base.parameters()) and env == environment(anchor)
            and original_config(narrow, frozen) == original and digest(Path(__file__)) == config["script"]
            and digest(Path(net.__file__)) == config["extension"], "Changed source, precision or frozen state")
    tensors = {k:t.detach().cpu().contiguous() for k,t in model.state_dict().items()}
    require(all(torch.isfinite(t).all() for t in tensors.values()) and
            (not config["relative"] or tensors["relative.weight"].count_nonzero().item() > 0), "Invalid learned state")
    args.out.mkdir(mode=0o700)
    cfg = args.out/"config.json"
    cfg.write_bytes(encode(config))
    path = args.out/"context.safetensors"
    save_file(tensors, path, metadata=dict(config=digest(cfg)))
    report = dict(config=config, metrics=metrics, bce_losses=bce, evidence=evidence, initial_logits=initial_logits,
                  timestamp=stamp, final=final, weights=digest(path), config_sha256=digest(cfg), **env,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  encode_seconds=encoded, training_seconds=trained, elapsed=time.monotonic()-start)
    file = args.out/"training.json"
    file.write_bytes(encode(report))
    print(args.arm, final, digest(file), metrics["steps"], trained)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model", "weights", "data", "extra", "ordinary", "previous", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--arm", choices=net.ARMS, required=True)
    run(cli.parse_args())
