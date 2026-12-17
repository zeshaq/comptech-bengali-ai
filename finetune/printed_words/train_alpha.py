"""Fixed six-epoch paired training for single-letter transfer on synthetic printed words."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from ink import require, digest
from train_scratch import augment, normalize, rates
import train_retention as previous
from train_retention import base

ARMS = ("number", "alpha")
SUMMARY = "1ca8a2d148e6b075f78ac46c8a69a5dd18b9c89cdcfcc6d0ed1bbb74413e82ce"
ORDER = "8f26ae81f7b03f9c47e803213bfcbabe39a6c69212fb3dfcbe42ea9745757785"
PANEL = previous.PANEL
COUNT = 12288
ROWS = 86016
GPU = "480c1357-07d4-73b0-fb63-e9b6b214bea3"
SCHEMA = {"word_images": ("uint8", (32, 256)), "targets": ("int32", (24,)),
          "frames": ("int64", ()), "sizes": ("int64", ())}


def validate(a, alphabet, edited):
    y, n, steps = a["targets"], a["sizes"], a["frames"]
    require(y.min() >= 0 and y.max() <= len(alphabet) and n.min() >= 7 and n.max() <= 11
            and steps.min() > 0 and steps.max() <= 64, "Bad counts or label range")
    require(np.array_equal(y > 0, np.arange(24) < n[:, None]), "Wrong padding")
    numeric = np.array([False]+[c.isdecimal() for c in alphabet])[y]
    latin = np.array([False]+[c.isascii() and c.isalpha() for c in alphabet])[y]
    require((latin.sum(1) == int(edited)).all() and (numeric.sum(1)+int(edited) == n).all(),
            "Unexpected letter count")
    repeats = ((y[:, 1:] > 0) & (y[:, :-1] == y[:, 1:])).sum(1)
    # Worst shrink with scale <= 1.12, including adjacent equal labels.
    require((np.ceil(steps/1.12) >= n + repeats).all(), "Insufficient CTC frames")


def supplement(path, arm, alphabet, device):
    receipt = path/"summary.json"
    require(arm in ARMS and not path.is_symlink() and not receipt.is_symlink() and digest(receipt) == SUMMARY,
            "Use only the sealed replacement training data")
    meta = json.loads(receipt.read_bytes())
    names = {f"{a}.{k}.npy" for a in ARMS for k in SCHEMA}
    require(meta["count"] == COUNT and meta["alphabet"] == alphabet and meta["version"] == "printed-alpha-2"
            and meta["order_sha256"] == ORDER and meta["alias_limit"] == 24
            and {p.name for p in path.iterdir()} == {"summary.json", *names}, "Unexpected supplement")
    options = {}
    for choice in ARMS:
        options[choice] = {}
        for key,(kind,shape) in SCHEMA.items():
            p = path/f"{choice}.{key}.npy"
            require(not p.is_symlink() and base.file_hash(p) == meta["files"][p.name], "Changed training array")
            data = np.load(p,allow_pickle=False,mmap_mode="r")
            require(data.shape == (COUNT,*shape) and data.dtype == kind and data.flags.c_contiguous, "Wrong schema")
            options[choice][key] = data
        validate(options[choice], alphabet, choice == "alpha")
    a,b = (options[k] for k in ARMS)
    require(np.array_equal(a["sizes"],b["sizes"]) and ((a["targets"] != b["targets"]).sum(1) == 1).all()
            and (a["frames"] != b["frames"]).sum() == 7319, "Mismatched pair inventory")
    return {k:torch.tensor(arr,device=device) for k,arr in options[arm].items()}


def weights(labels, alphabet, block):
    """Give the original Latin-bearing lexical rows four votes and every other row one."""
    require(len(labels) > block > 0 and labels.min() >= 0 and labels.max() <= len(alphabet),
            "Invalid weighting panel")
    latin = torch.tensor([False]+[c.isascii() and c.isalpha() for c in alphabet],device=labels.device)
    active = latin[labels[:block].long()].any(1)
    result = torch.ones(len(labels),device=labels.device)
    result[:block] += 3*active.float()
    return result / result.mean(), int(active.sum())


def fit(model, data):
    n, batch, epochs = len(data["frames"]), base.BATCH, base.EPOCHS
    require(n == ROWS and n % batch == 0 and n//batch == 448 and epochs == 6, "Unexpected schedule")
    w, count = weights(data["targets"], model.alphabet, base.panels.COUNT)
    require(count == 9177 and torch.all(w[base.panels.COUNT:] == w[-1]), "Mismatch in lexical replay")
    opt = torch.optim.AdamW(model.reader.parameters(),lr=base.LR,weight_decay=.015)
    rng, shuffles = sha256(), sha256()
    history, step = [], 0
    for epoch in range(epochs):
        model.reader.train()
        order = torch.randperm(n,device="cuda")
        shuffles.update(order.cpu().numpy().astype("<i4").tobytes())
        rng.update(bytes(torch.cuda.get_rng_state().tolist()))
        tick = time.monotonic()
        sums = torch.zeros(2,device="cuda")
        for ids in order.split(batch):
            step += 1
            rates(opt, base.LR, step, epochs*(n//batch))
            opt.zero_grad(set_to_none=True)
            pixels, frames = augment(normalize(data["word_images"][ids]),data["frames"][ids])
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                logits = model.reader(pixels)
            logp = logits.float().log_softmax(-1).transpose(0,1).contiguous()
            sizes = data["sizes"][ids]
            losses = F.ctc_loss(logp,data["targets"][ids],frames,sizes,reduction="none",
                                zero_infinity=False)/sizes
            loss = (losses*w[ids]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.reader.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            sums += torch.stack((loss.detach(),losses.detach().mean()))*len(ids)
        rng.update(bytes(torch.cuda.get_rng_state().tolist()))
        weighted, raw = (sums/n).tolist()
        seconds = time.monotonic()-tick
        require(all(0 < v < math.inf for v in (weighted,raw,seconds)), "Bad epoch")
        history.append(dict(epoch=epoch+1,steps=step,loss=weighted,unweighted_ctc=raw,seconds=seconds,
                            words_per_second=n/seconds))
        print(epoch+1, step, raw, seconds,flush=True)
    return dict(recognition=history, order_sha256=shuffles.hexdigest(), rng_sha256=rng.hexdigest(),
                latin_count=count, weight_sha256=sha256(w.cpu().numpy().tobytes()).hexdigest())


def run(args):
    require(not args.out.is_symlink() and not args.out.exists() and os.getenv("HF_HUB_OFFLINE") == "1"
            and not any((d/".git").exists() for d in args.out.resolve().parents), "Private offline output required")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.__version__ == "2.8.0+cu128" and str(torch.cuda.get_device_properties(0).uuid) == GPU,
            "Use one reserved L40S")
    start = time.monotonic()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    model, parent = base.read_scratch.load(args.parent,base.PARENT,"cuda")
    frozen = base.fingerprint(model.cuts)
    model.cuts.eval().requires_grad_(False)
    model.reader.stem.to(memory_format=torch.channels_last)
    initial = base.fingerprint(model.reader)
    replay, dev, recipe = base.load(args.panel,PANEL,"mixed",model.alphabet,"cuda")
    del dev
    require(parent["stage"] == recipe["parent_data"] and parent["extension"]["stage"] == recipe["syllables"]
            and all(parent["scripts"][k] == recipe["scripts"][k] for k in parent["scripts"]), "Changed parent")
    extra = supplement(args.extra,args.arm,model.alphabet,"cuda")
    data = {k:torch.cat((replay[k], extra[k])) for k in base.COLUMNS}
    del replay,extra
    scripts = dict(recipe["scripts"])
    for module in (Path(previous.__file__),Path(__file__)):
        scripts[module.name] = digest(module)
    stage = sha256((recipe["stage"]+"/"+SUMMARY+"/"+args.arm).encode()).hexdigest()
    torch.cuda.synchronize()
    cfg = dict(architecture=base.ARCH, parent=base.PARENT, panel=PANEL, arm=args.arm, alphabet=model.alphabet,
               seed=args.seed, batch=base.BATCH, epochs=base.EPOCHS, boundary_epochs=0, frozen_cuts=frozen,
               stage=stage, replay=recipe["stage"], scripts=scripts, peak_lr=base.LR, rows=ROWS,
               steps=ROWS//base.BATCH*base.EPOCHS, gpu=GPU, torch=str(torch.__version__), cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), timestamp=datetime.now(timezone.utc).isoformat(),
               staging_seconds=time.monotonic()-start, initial=initial, latin_multiplier=4, coefficient=0,
               supplement=SUMMARY, pair_order=ORDER, weight_sum=113547, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
               conv_tf32=torch.backends.cudnn.allow_tf32)
    args.out.mkdir(mode=0o700)
    config = args.out/"config.json"
    base.save_json(config,cfg)
    tick = time.monotonic()
    details = fit(model,data)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-tick
    final = base.fingerprint(model.reader)
    require(base.fingerprint(model.cuts) == frozen and initial != final and details["recognition"][-1]["steps"] == 2688,
            "Changed boundary or schedule")
    state = {k:v.detach().contiguous().cpu() for k,v in model.state_dict().items()}
    require(all(torch.isfinite(v).all() for v in state.values()), "Invalid state")
    path = args.out/"printed.safetensors"
    save_file(state,path,metadata=dict(architecture=base.ARCH,alphabet=model.alphabet,
                                       training=stage,config_sha256=digest(config)))
    base.save_json(args.out/"training.json",dict(cfg,**details,boundaries=[],model_sha256=digest(path),
                   reader_sha256=final,fit_seconds=elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,total_seconds=time.monotonic()-start))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("parent","panel","extra","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",choices=base.SEEDS,type=int,required=True)
    run(p.parse_args())
