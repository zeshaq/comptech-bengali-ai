"""Fine-tune one typography arm from the same frozen printed reader as study 54."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch

from ink import require, digest
import train_alpha as paired
from train_alpha import GPU, ROWS, PANEL, SCHEMA, COUNT, previous, base

ARMS = ("noto", "diverse")
SUMMARY = "9be9fb5727995d5c09389270f9a79a7480b3c00fbfed067227feed6b21d314f0"
ORDER = "f9e3d7cd0bd3265047bba16e807309a4320b3e47a3889431bed62515f84ed8b2"
DIFFERENT_FRAMES = 4616


def compare(a, b, alphabet, changed, frames):
    for panel in (a, b):
        paired.validate(panel, alphabet, True)
    require(all(np.array_equal(a[k], b[k]) for k in ("targets", "sizes")), "Mismatched label")
    different = np.any(a["word_images"] != b["word_images"], axis=(1, 2))
    shift = a["frames"] != b["frames"]
    require(int(different.sum()) == changed and not (shift & ~different).any()
            and int(shift.sum()) == frames, "Changed typography assignment")


def supplement(path, arm, alphabet, device):
    receipt = path/"summary.json"
    require(arm in ARMS and not path.is_symlink() and not receipt.is_symlink() and digest(receipt) == SUMMARY,
            "Use only the frozen typography supplement")
    meta = json.loads(receipt.read_bytes())
    names = {f"{a}.{k}.npy" for a in ARMS for k in SCHEMA}
    require(meta["count"] == COUNT and meta["alphabet"] == alphabet and meta["version"] == "type63-train-2"
            and meta["order_sha256"] == ORDER and meta["alias_limit"] == 24
            and meta["counts"]["changed"] == COUNT//2 and meta["counts"]["different_frames"] == DIFFERENT_FRAMES
            and {p.name for p in path.iterdir()} == {"summary.json", *names}, "Unexpected supplement")
    options = {}
    for choice in ARMS:
        options[choice] = {}
        for key, (kind, shape) in SCHEMA.items():
            p = path/f"{choice}.{key}.npy"
            require(not p.is_symlink() and base.file_hash(p) == meta["files"][p.name], "Changed training array")
            data = np.load(p, allow_pickle=False, mmap_mode="r")
            require(data.shape == (COUNT, *shape) and data.dtype == kind and data.flags.c_contiguous, "Wrong schema")
            options[choice][key] = data
    compare(options["noto"], options["diverse"], alphabet, COUNT//2, DIFFERENT_FRAMES)
    return {k: torch.tensor(arr, device=device) for k, arr in options[arm].items()}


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
    for module in (Path(previous.__file__),Path(paired.__file__),Path(__file__)):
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
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",choices=base.SEEDS,type=int,required=True)
    run(p.parse_args())
