"""Fit paired context heads with a narrow, frozen encoder and identical sequence schedules."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch

from ink import digest, require
import train_context as train
from train_context import trial, net

SUPPLEMENT = "5002dcd29cb1df1532eb8512b36ea588ba680068f9df0cd00269bdd429631cf4"
REPLAY = dict(features="f577daddb38f5322f75968c960c6624152e8a8dcde2dedbbc105d591fc399b71",
              key="79feb2f9a3765a3a349de97dd231e9f00b2190319ce393fb23b8ce234143acf7",
              valid="d62c4a2f42888d9f8093a4087e3730ef28a949d059b9f9bf52fc0225be8ad303")
INITIAL = "b080c65a1d0e8d4317e6eb3f25f131cc3fda3effc3f8f960f071a0e50d9675cc"
ARMS = ("compact", "expanded")
N = 174148
SHAPES = dict(masks=("uint8", (N, 32, 64)), geometry=("float32", (N, 5)),
              targets=("uint8", (N,)), offsets=("int32", (8193,)))


def supplement(path):
    meta = path/"hashes.json"
    require(not path.is_symlink() and not meta.is_symlink() and digest(meta) == SUPPLEMENT, "Changed supplement")
    info = json.loads(meta.read_bytes())
    require(info["gaps"] == N and info["positives"] == 22528 and info["longest"] == 34
            and {p.name for p in path.iterdir()} == {"hashes.json", *info["arrays"]}, "Supply only train arrays")
    data = {}
    for key, (kind, shape) in SHAPES.items():
        p = path/(key+".npy")
        require(not p.is_symlink() and train.data.previous.file_sha(p) == info["arrays"][p.name], "Changed array")
        data[key] = np.load(p, mmap_mode="r", allow_pickle=False)
        require(data[key].shape == shape and data[key].dtype == kind and data[key].flags.c_contiguous,
                "Wrong array schema")
    offsets, labels = data["offsets"], data["targets"]
    lengths = np.diff(offsets)
    require(offsets[0] == 0 and offsets[-1] == N and lengths.min() > 0 and lengths.max() == 34
            and labels.max() == 1 and labels.sum() == info["positives"]
            and np.isfinite(data["geometry"]).all(), "Changed gap population")
    return data


def new_indices(offsets, truth, width, arm):
    """All four presentations use exactly the same number of candidates within a source."""
    require(arm in ARMS and (len(offsets)-1) % 4 == 0 and offsets[0] == 0 and offsets[-1] == len(truth),
            "Invalid four-view line data")
    lengths = torch.diff(offsets)
    require(0 < int(lengths.min()) and int(lengths.max()) <= width
            and torch.all(lengths.reshape(-1, 4) == lengths[::4, None]), "Unequal candidate counts")
    seq = torch.arange(len(lengths), device=offsets.device)
    base = seq//4*4 + seq % 2
    token = torch.arange(width, device=seq.device)
    valid = token < lengths[:, None]
    direct = (offsets[seq, None]+token).masked_fill(~valid, 0)
    compact = (offsets[base, None]+token).masked_fill(~valid, 0)
    labels = truth[direct].masked_fill(~valid, 0)
    require(torch.equal(truth[direct], truth[compact]), "Different training labels")
    pair, one = labels[1::2].long(), labels[0::2].long()
    require((pair >= one).all() and ((pair-one).sum(1) == 1).all(), "Expected one additional cut per pair")
    return (compact if arm == "compact" else direct), valid


def prepare(extractor, replay, seq, extra, device, arm):
    """Historical inputs, four encoded views and labels retain their original order."""
    frozen = train.frozen_views(extractor, replay, device)
    as_ids = lambda v: torch.tensor(v, device=device, dtype=torch.long)
    key, valid = train.indices(as_ids(replay["offsets"]), as_ids(seq))
    evidence = dict(features=train.fingerprint(frozen), key=train.fingerprint(key), valid=train.fingerprint(valid))
    require(key.shape == valid.shape == (63370, 51) and evidence == REPLAY, "Changed replay")
    labels = torch.tensor(replay["targets"], device=device).repeat(4)
    require(len(labels) == len(frozen), "Replay views and labels do not correspond")
    features = train.frozen_views(extractor, extra, device)
    truth = torch.tensor(extra["targets"], device=device)
    extra_key, extra_valid = new_indices(as_ids(extra["offsets"]), truth, key.shape[1], arm)
    keys = torch.cat((key, (extra_key + len(frozen)).masked_fill(~extra_valid, 0)))
    valid = torch.cat((valid, extra_valid))
    labels = torch.cat((labels, truth))
    require(keys.shape == valid.shape == (71562, 51) and int(valid.sum()) == 1072137+N
            and int(labels[keys].masked_fill(~valid, 0).sum()) == 4*43008+22528, "Unexpected presentation count")
    evidence = dict(replay=evidence, supplement=train.fingerprint(features), index=train.fingerprint(keys),
                    valid=train.fingerprint(valid), labels=train.fingerprint(labels[keys].masked_fill(~valid, 0)))
    return torch.cat((frozen, features)), labels, keys, valid, evidence


def run(args):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and os.environ.get("HF_HUB_OFFLINE") == "1"
            and not args.out.is_symlink() and not args.out.exists()
            and not any((p/".git").exists() for p in args.out.resolve().parents), "Fresh private offline run required")
    start = time.monotonic()
    stamp = datetime.now(timezone.utc).isoformat()
    info, arrays, seq = train.data.load(args.data, train.RECEIPT)
    extra = supplement(args.extra)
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
                  receipt=train.RECEIPT, supplement=SUPPLEMENT, parent=trial.observer.MODEL, reader=trial.READER,
                  narrow=narrow, frozen=before, batch=train.BATCH, epochs=train.EPOCHS, seed=train.SEED,
                  peak_lr=train.LR, encode_batch=train.ENCODE_BATCH, trainable=count, initial=initial)
    args.out.mkdir(mode=0o700)
    cfg = args.out/"config.json"
    cfg.write_bytes(trial.observer.encode(config))
    torch.cuda.synchronize()
    tick = time.monotonic()
    features, labels, key, valid, evidence = prepare(base.cuts, arrays, seq, extra, device, args.arm)
    torch.cuda.synchronize()
    encoded = time.monotonic()-tick
    tick = time.monotonic()
    metrics = train.optimize(model, features, labels, key, valid, train.EPOCHS, train.BATCH)
    torch.cuda.synchronize()
    trained = time.monotonic()-tick
    final = trial.fingerprint(model)
    require(trial.fingerprint(base) == before and all(p.grad is None for p in base.parameters())
            and metrics["positives_per_epoch"] == 194560 and metrics["steps"] == 3920 and final != initial,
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
    for name in ("model", "weights", "data", "extra", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--arm", choices=ARMS, required=True)
    run(cli.parse_args())
