"""Matched six-epoch fits on clean digit and amount words and their JPEG training variants."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from safetensors.torch import save_file
import torch

from ink import require, digest
import train_alpha as paired
from train_alpha import GPU, ROWS, PANEL, SCHEMA, COUNT, previous, base

ARMS = ("digits","marks","jpeg","joint")
GUARD = "4830d327fc5b2d4209ab1719ec3df2ec96e2015d44e65540521f7c6479dbc147"


def spelling(digits,grouped):
    """Keep the literal script and zero prefix when inserting amount marks."""
    integral,fractional = digits[:-2],digits[-2:]
    if grouped:
        parts = [integral[-3:]]
        left = integral[:-3]
        while left:
            parts.append(left[-2:])
            left = left[:-2]
        integral = "৳"+",".join(parts[::-1])
    return integral+"."+fractional


def text_rows(dataset,alphabet):
    y,n,steps = (dataset[k] for k in ("targets","sizes","frames"))
    require(y.min() >= 0 and y.max() <= len(alphabet) and n.min() >= 7 and n.max() <= 24
            and steps.min() > 0 and steps.max() <= 64, "Invalid labels or frame counts")
    require(np.array_equal(y > 0,np.arange(24) < n[:,None]),"Wrong target padding")
    repeats = ((y[:,1:] > 0) & (y[:,:-1] == y[:,1:])).sum(1)
    require((np.ceil(steps/1.12) >= n + repeats).all(),"Insufficient frames for the longest alignment")
    return ["".join(alphabet[j-1] for j in row[:k]) for row,k in zip(y,n,strict=True)]


def compare(options,alphabet):
    a,b,c,d = (options[k] for k in ARMS)
    texts = {k:text_rows(v,alphabet) for k,v in options.items()}
    require(texts["digits"] == texts["jpeg"] and texts["marks"] == texts["joint"],"JPEG changed targets")
    groups = leading = 0
    lengths = dict.fromkeys(range(7,11),0)
    for digits,word in zip(texts["digits"],texts["marks"],strict=True):
        grouped = word.startswith("৳")
        require(len(digits) in lengths and set(digits) <= set("0123456789০১২৩৪৫৬৭৮৯")
                and (int(digits[0]) or int(digits[1])) and word == spelling(digits,grouped),
                "Changed amount or digit sequence")
        lengths[len(digits)] += 1
        groups += int(grouped)
        leading += int(not int(digits[0]))
    require(list(lengths.values()) == [COUNT//4]*4 and leading == groups == COUNT//2,"Wrong balance")

    def changes(left,right):
        delta = np.any(left["word_images"] != right["word_images"],axis=(1,2))
        require(len(delta) == COUNT and delta.sum() == COUNT//2
                and not ((left["frames"] != right["frames"]) & ~delta).any(), "Changed JPEG assignment")
        return delta
    require(np.array_equal(changes(a,c),changes(b,d)),"Different treatment assignment")
    for x,y in ((a,b),(c,d)):
        require(np.all(np.any(x["word_images"] != y["word_images"],axis=(1,2))),"Missing amount change")


def supplement(path,arm,alphabet,device,pin,order):
    meta_path = path/"summary.json"
    require(arm in ARMS and not path.is_symlink() and not meta_path.is_symlink()
            and re.fullmatch("[a-f0-9]{64}",pin) and digest(meta_path) == pin
            and re.fullmatch("[a-f0-9]{64}",order),"Use frozen training inputs")
    meta = json.loads(meta_path.read_bytes())
    names = {f"{a}.{k}.npy" for a in ARMS for k in SCHEMA}
    require(meta["count"] == COUNT and meta["alphabet"] == alphabet and meta["version"] == "amount86-train-2"
            and meta["order_sha256"] == order and meta["alias_limit"] == 24 and meta["guard"] == GUARD
            and {p.name for p in path.iterdir()} == {"summary.json",*names},"Unexpected supplement")
    options = {}
    for choice in ARMS:
        options[choice] = {}
        for key,(kind,shape) in SCHEMA.items():
            p = path/f"{choice}.{key}.npy"
            require(not p.is_symlink() and base.file_hash(p) == meta["files"][p.name],"Changed array")
            data = np.load(p,allow_pickle=False,mmap_mode="r")
            require(data.shape == (COUNT,*shape) and data.dtype == kind and data.flags.c_contiguous,"Wrong schema")
            options[choice][key] = data
    compare(options,alphabet)
    return {k:torch.tensor(arr,device=device) for k,arr in options[arm].items()}


def run(args):
    require(args.out.resolve() == args.out.absolute() and not os.path.lexists(args.out) and os.getenv("HF_HUB_OFFLINE") == "1"
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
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
    extra = supplement(args.extra,args.arm,model.alphabet,"cuda",args.supplement,args.order)
    data = {k:torch.cat((replay[k], extra[k])) for k in base.COLUMNS}
    del replay,extra
    scripts = dict(recipe["scripts"])
    for module in (Path(previous.__file__),Path(paired.__file__),Path(__file__)):
        scripts[module.name] = digest(module)
    stage = sha256((recipe["stage"]+"/"+args.supplement+"/"+args.arm).encode()).hexdigest()
    torch.cuda.synchronize()
    cfg = dict(architecture=base.ARCH, parent=base.PARENT, panel=PANEL, arm=args.arm, alphabet=model.alphabet,
               seed=args.seed, batch=base.BATCH, epochs=base.EPOCHS, boundary_epochs=0, frozen_cuts=frozen,
               stage=stage, replay=recipe["stage"], scripts=scripts, peak_lr=base.LR, rows=ROWS,
               steps=ROWS//base.BATCH*base.EPOCHS, gpu=GPU, torch=str(torch.__version__), cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), timestamp=datetime.now(timezone.utc).isoformat(),
               staging_seconds=time.monotonic()-start, initial=initial, latin_multiplier=4, coefficient=0,
               supplement=args.supplement, pair_order=args.order, weight_sum=113547, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
               conv_tf32=torch.backends.cudnn.allow_tf32)
    args.out.mkdir(mode=0o700)
    config = args.out/"config.json"
    base.save_json(config,cfg)
    tick = time.monotonic()
    details = paired.fit(model,data)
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
    p.add_argument("--supplement",required=True)
    p.add_argument("--order",required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",choices=base.SEEDS,type=int,required=True)
    run(p.parse_args())
