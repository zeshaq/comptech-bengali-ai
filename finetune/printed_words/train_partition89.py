"""Fit a single matched boundary model on the authenticated study 59 training arrays."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import time

from safetensors.torch import save_file
import torch

import partition89 as net
import train_spacing78 as replay
from train_spacing78 import old, train, trial, digest, require, encode


TRAINER = "9c740bc354263f37c793f2a2a7f31f82f2ce6e0d7c13362a5532e3b86ad04e2d"
INITIAL = "b7e585b08d1b1f235ec51a73a846e795f7639fe16a9dc5d39dc0d61f8930d1c4"
LOGITS = "d91fc5c5c9795d4f081813886f63483469b77944189aadd80800abc92b644189"
PROTOCOL = "661a7100898720f621b59a7b12262682802777467d5a287b6470acb0eea6da5b"


def sources():
    require(net.base is old.net and digest(Path(replay.__file__)) == TRAINER
            and digest(Path(__file__).with_name("PARTITION89.md")) == PROTOCOL, "Changed replay or design")
    return dict(script=digest(Path(__file__)),extension=digest(Path(net.__file__)),
                replay=TRAINER,protocol=PROTOCOL)


def config_for(model, original):
    initial = trial.fingerprint(model)
    count = sum(p.numel() for p in model.parameters())
    require(initial == INITIAL and count == 159335 and model.arm in net.ARMS
            and original["initial"] == old.INITIAL and original["script"] == replay.BASE_SCRIPT,
            "Wrong starting point")
    return dict(original, arm=model.arm, architecture=net.ARCH, rank=net.RANK, trainable=count,
                initial=initial, base_initial=old.INITIAL, base_script=replay.BASE_SCRIPT,
                previous=replay.PREVIOUS, reduction="float64", **sources())


@torch.no_grad()
def initial_probe(model):
    """Replay study 78's input generator, requiring identity before fitting either branch."""
    device = model.stem.weight.device
    lengths = torch.tensor([0,1,2,3,7,16,33,51])
    valid = torch.arange(51) < lengths[:,None]
    i = torch.arange(len(lengths)*51*134).reshape(len(lengths),51,134)
    x = ((i % 53).float()-26)/32
    x[...,129:132] = ((i[...,129:132] % 5).float()+1)/8
    x[~valid] = x[0,0].clone()
    x, valid = x.to(device), valid.to(device)
    reference = old.net.Network.forward(model,x,valid)
    logits, spans = model(x,valid)
    result = train.fingerprint(logits)
    require(torch.isfinite(logits).all() and result == train.fingerprint(reference) and not spans.any()
            and torch.equal(net.local(logits,spans,valid),reference), "Changed starting scores")
    flags = (i[...,0].to(device)%3 == 1) & valid
    a,b = (net.objective(arm,logits,spans,flags,valid) for arm in net.ARMS)
    require(torch.isclose(a,b,rtol=1e-12,atol=1e-12), "Initial objectives do not agree")
    return result


def optimize(model, features, truth, key, valid, epochs, batch):
    """Same order, warmup, decay and clipping as the Varied replay for either loss."""
    net.checked_mask(valid)
    require(not features.requires_grad and key.shape == valid.shape and len(features) == len(truth)
            and valid.any(1).all() and not key[~valid].any()
            and (key >= 0).all() and (key < len(truth)).all() and ((truth == 0)|(truth == 1)).all(),
            "Unaligned supervision")
    opt = torch.optim.AdamW(model.parameters(),lr=train.LR,weight_decay=.01,foreach=False)
    generator = torch.Generator(device="cpu").manual_seed(train.SEED)
    total = math.ceil(len(key)/batch)*epochs
    warm = max(1,total//16)
    orders, steps = sha256(), 0
    history = []
    labels = truth[key].bool().masked_fill(~valid,False)
    seen = int(valid.sum())
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(key),generator=generator)
        orders.update(perm.numpy().tobytes())
        running = torch.zeros((),dtype=torch.float64,device=features.device)
        for ids in perm.to(features.device).split(batch):
            steps += 1
            frac = max(0,steps-warm)/max(1,total-warm)
            lr = train.LR*min(1.,steps/warm)*(.05+.95*(1+math.cos(math.pi*frac))/2)
            for group in opt.param_groups:
                group["lr"] = lr
            mask = valid[ids]
            opt.zero_grad(set_to_none=True)
            logits, spans = model(features[key[ids]],mask)
            value = net.objective(model.arm,logits,spans,labels[ids],mask)
            (value/mask.sum()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True,foreach=False)
            opt.step()
            running += value.detach()
        history.append(running.item()/seen)
        require(0 < history[-1] < math.inf, "Invalid training objective")
    require(steps == total, "Lost update")
    return dict(steps=steps,losses=history,order=orders.hexdigest(),tokens_per_epoch=seen,
                positives_per_epoch=int(labels.sum()))


def check_fit(anchor, metrics):
    prior = anchor["metrics"]
    require(metrics["steps"] == 4144 and metrics["tokens_per_epoch"] == 1319625
            and metrics["positives_per_epoch"] == 206336 and len(metrics["losses"]) == 14
            and all(type(v) is float and 0 < v < math.inf for v in metrics["losses"])
            and encode(dict(metrics,losses=prior["losses"])) == encode(prior), "Changed training schedule")


def run(args):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and os.environ.get("HF_HUB_OFFLINE") == "1"
            and not os.path.lexists(args.out) and args.out.resolve() == args.out.absolute()
            and not any((p/".git").exists() for p in args.out.resolve().parents),
            "Fresh private offline run required")
    start, stamp = time.monotonic(), datetime.now(timezone.utc).isoformat()
    archive = replay.previous(args.previous)
    info, arrays, seq = train.data.load(args.data,train.RECEIPT)
    extra = old.prior.supplement(args.extra)
    ordinary = old.inputs(args.ordinary)
    require(info["views_used"] == 63370 and info["tokens"] == 1072137, "Unexpected training views")
    args.head, args.mask = "narrow","robust"
    torch.use_deterministic_algorithms(True)
    base, device, narrow, _ = trial.initialize(args)
    base.requires_grad_(False)
    frozen = trial.fingerprint(base)
    original = replay.original_config(narrow,frozen)
    require(encode(original) == encode(archive["config"]), "Wrong original model, inputs or code")
    env = replay.environment(archive)
    torch.manual_seed(train.SEED)
    model = net.Network(args.arm).to(device)
    config = config_for(model,original)
    probe = initial_probe(model)
    require(probe == LOGITS, "Changed Varied initial logits")
    torch.cuda.synchronize()
    tick = time.monotonic()
    features, truth, key, valid, evidence = old.prepare(base.cuts,arrays,seq,extra,ordinary,device,"varied")
    torch.cuda.synchronize()
    encoded = time.monotonic()-tick
    require(encode(evidence) == encode(archive["evidence"]), "Changed training features, key or labels")
    tick = time.monotonic()
    metrics = optimize(model,features,truth,key,valid,train.EPOCHS,train.BATCH)
    torch.cuda.synchronize()
    trained = time.monotonic()-tick
    check_fit(archive,metrics)
    final = trial.fingerprint(model)
    require(final != INITIAL and trial.fingerprint(base) == frozen and all(p.grad is None for p in base.parameters())
            and env == replay.environment(archive) and replay.original_config(narrow,frozen) == original
            and all(config[k] == v for k,v in sources().items()), "Source, environment or state drift")
    tensors = {k:p.detach().cpu().contiguous() for k,p in model.state_dict().items()}
    require(all(torch.isfinite(t).all() for t in tensors.values())
            and all(tensors[k].count_nonzero() for k in ("width.weight","query.weight","key.weight")),
            "Nonfinite or unused residual")
    args.out.mkdir(mode=0o700)
    cfg, weights = args.out/"config.json", args.out/"context.safetensors"
    cfg.write_bytes(encode(config))
    save_file(tensors,weights,metadata=dict(config=digest(cfg)))
    report = dict(config=config,metrics=metrics,evidence=evidence,initial_logits=probe,timestamp=stamp,
                  final=final,weights=digest(weights),config_sha256=digest(cfg),**env,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  encode_seconds=encoded,training_seconds=trained,elapsed=time.monotonic()-start)
    target = args.out/"training.json"
    target.write_bytes(encode(report))
    print(args.arm,final,digest(target),metrics["steps"],trained)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("model","weights","data","extra","ordinary","previous","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--arm",choices=net.ARMS,required=True)
    run(cli.parse_args())
