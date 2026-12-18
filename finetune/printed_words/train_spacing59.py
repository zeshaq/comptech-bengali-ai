"""Fit matched fixed-compact and varied-spacing heads with identical code and ordinary targets."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch

import train_tracking as prior
from train_tracking import train, trial, net, digest, require, INITIAL, SUPPLEMENT

ORDINARY = "4f62c8415eb69be8d072eb36e420642abca29b22dd91392a5b82a7446de29456"
EXPANDED = {
    "replay":prior.REPLAY, "supplement":"dde71fd795e390c6ab89d0ff2250b3415cb68688b24ae88f280466bd4a91953a",
    "index":"23973ddda5f02d12473e6d460b3807868a0cf24e9c48b42a352afac3e0fb0876",
    "labels":"2d7376f340430f0ddfd62f6eaa66945f9523dce0a64c2109200da3902a4fd6c0",
    "valid":"9283f3c957fb8f2e0bb4bad9ee87ab93766f6972cd4c94a24226559b83260731",
}
ARMS = ("control", "varied")
N = 73340
SHAPES = dict(masks=("uint8",(N,32,64)), geometry=("float32",(N,5)),
              targets=("uint8",(N,)), offsets=("int32",(4097,)))


def inputs(path):
    meta = path/"hashes.json"
    require(not path.is_symlink() and not meta.is_symlink() and digest(meta) == ORDINARY, "Wrong ordinary inputs")
    cfg = json.loads(meta.read_bytes())
    require(cfg["split"] == "train" and cfg["groups"] == 1024 and cfg["lines"] == 4096
            and cfg["gaps"] == N and cfg["positives"] == 11776 and cfg["longest"] == 51
            and cfg["control"] == [0]*4 and cfg["varied"] == list(range(4))
            and {p.name for p in path.iterdir()} == {"hashes.json", *cfg["arrays"]}, "Unexpected input set")
    parts = {}
    for key,(kind,shape) in SHAPES.items():
        p = path/(key+".npy")
        require(not p.is_symlink() and p.is_file() and digest(p) == cfg["arrays"][p.name], "Wrong input bytes")
        a = np.load(p, mmap_mode="r", allow_pickle=False)
        require(a.shape == shape and a.dtype == kind and a.flags.c_contiguous, "Wrong array layout")
        parts[key] = a
    lengths = np.diff(parts["offsets"])
    require(lengths.min() == 2 and lengths.max() == 51 and np.isfinite(parts["geometry"]).all()
            and parts["targets"].sum() == 11776 and parts["targets"].max() == 1, "Wrong spacing labels")
    return parts


def indices(offsets, target, width, arm):
    """The control uses exactly the first row in each four-view block for all four slots."""
    require(arm in ARMS and offsets.ndim == target.ndim == 1 and (len(offsets)-1)%4 == 0
            and len(offsets) > 1 and offsets[0] == 0 and offsets[-1] == len(target), "Wrong arm or order")
    sizes = torch.diff(offsets)
    require(sizes.min() > 0 and sizes.max() <= width
            and (sizes.reshape(-1,4) == sizes[::4,None]).all(), "Unequal candidate counts")
    step = torch.arange(width,device=offsets.device)
    live = step < sizes[:,None]
    starts = offsets[:-1]
    varied = (starts[:,None]+step).masked_fill(~live,0)
    control = (starts[::4,None].repeat_interleave(4,dim=0)+step).masked_fill(~live,0)
    require(torch.equal(target[varied],target[control]), "Different cut locations")
    return (control if arm == "control" else varied), live


def prepare(extractor, replay, seq, extra, ordinary, device, arm):
    features, targets, keys, valid, old = prior.prepare(extractor,replay,seq,extra,device,"expanded")
    require(old == EXPANDED and len(features) == len(targets), "Changed archive or code supplement")
    added = train.frozen_views(extractor,ordinary,device)
    labels = torch.tensor(ordinary["targets"],device=device)
    offsets = torch.tensor(ordinary["offsets"],device=device,dtype=torch.long)
    index, mask = indices(offsets,labels,keys.shape[1],arm)
    require(len(labels) == len(added), "Extra features and gaps differ")
    key = torch.cat((keys, (index+len(features)).masked_fill(~mask,0)))
    valid = torch.cat((valid,mask))
    truth = torch.cat((targets,labels))
    supervision = truth[key].masked_fill(~valid,0)
    require(key.shape == valid.shape == (75658,51) and valid.sum() == 1319625
            and supervision.sum() == 206336 and not key[~valid].any(), "Unexpected presentations")
    receipts = dict(prior=old, ordinary=train.fingerprint(added), index=train.fingerprint(key),
                    valid=train.fingerprint(valid), labels=train.fingerprint(supervision))
    return torch.cat((features,added)), truth, key, valid, receipts


def run(args):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and os.environ.get("HF_HUB_OFFLINE") == "1"
            and not args.out.is_symlink() and not args.out.exists()
            and not any((p/".git").exists() for p in args.out.resolve().parents), "Fresh private offline run required")
    start = time.monotonic()
    stamp = datetime.now(timezone.utc).isoformat()
    info, arrays, seq = train.data.load(args.data, train.RECEIPT)
    extra = prior.supplement(args.extra)
    more = inputs(args.ordinary)
    recipe = digest(Path(prior.__file__))
    require(recipe == "d8c5379fe997f898eea10372f74b6cf78fe427672d7376ef762304ed9ce9c397",
            "Changed Expanded code")
    require(info["views_used"] == 63370 and info["tokens"] == 1072137, "Wrong replay")
    args.head, args.mask = "narrow", "robust"
    torch.use_deterministic_algorithms(True)
    base, device, narrow, _ = trial.initialize(args)
    base.requires_grad_(False)
    before = trial.fingerprint(base)
    torch.manual_seed(train.SEED)
    model = net.Network("context").to(device)
    initial = trial.fingerprint(model)
    count = sum(p.numel() for p in model.parameters())
    require(initial == INITIAL and count == 157249, "Unexpected initialization or architecture")
    config = dict(architecture=net.ARCH, arm=args.arm, script=digest(Path(__file__)), source=train.sources(),
                  history=recipe, ordinary=ORDINARY, receipt=train.RECEIPT, supplement=SUPPLEMENT, parent=trial.observer.MODEL, reader=trial.READER,
                  narrow=narrow, frozen=before, batch=train.BATCH, epochs=train.EPOCHS, seed=train.SEED,
                  peak_lr=train.LR, encode_batch=train.ENCODE_BATCH, trainable=count, initial=initial)
    args.out.mkdir(mode=0o700)
    cfg = args.out/"config.json"
    cfg.write_bytes(trial.observer.encode(config))
    torch.cuda.synchronize()
    tick = time.monotonic()
    features, labels, key, valid, evidence = prepare(base.cuts, arrays, seq, extra, more, device, args.arm)
    torch.cuda.synchronize()
    encoded = time.monotonic()-tick
    tick = time.monotonic()
    metrics = train.optimize(model, features, labels, key, valid, train.EPOCHS, train.BATCH)
    torch.cuda.synchronize()
    trained = time.monotonic()-tick
    final = trial.fingerprint(model)
    require(trial.fingerprint(base) == before and all(p.grad is None for p in base.parameters())
            and metrics["positives_per_epoch"] == 206336 and metrics["steps"] == 4144
            and metrics["tokens_per_epoch"] == 1319625 and final != initial,
            "Changed supervision, schedule or frozen networks")
    tensors = {k: t.detach().cpu().contiguous() for k, t in model.state_dict().items()}
    require(all(torch.isfinite(t).all() for t in tensors.values()), "Nonfinite learned state")
    path = args.out/"context.safetensors"
    save_file(tensors, path, metadata=dict(config=digest(cfg)))
    report = dict(config=config, metrics=metrics, evidence=evidence, timestamp=stamp,
                  final=final, weights=digest(path), config_sha256=digest(cfg),
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=str(torch.cuda.get_device_properties(0).uuid),
                  gpu_name=torch.cuda.get_device_name(), strict=torch.are_deterministic_algorithms_enabled(),
                  tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  encode_seconds=encoded, training_seconds=trained, elapsed=time.monotonic()-start)
    file = args.out/"training.json"
    file.write_bytes(trial.observer.encode(report))
    print(args.arm, final, digest(file), metrics["steps"], trained)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model", "weights", "data", "extra", "ordinary", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--arm", choices=ARMS, required=True)
    run(cli.parse_args())
