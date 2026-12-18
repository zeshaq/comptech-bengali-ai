"""Observe four frozen spacing heads on anonymous single bands in the original tracking pipeline."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import time

import torch

import read_tracking as prior
from read_tracking import trial, ink, fields, obs, digest, require
from safetensors import safe_open
import spacing78 as network
import spacing78_lock as lock


def load(folder, arm, state, device):
    head = network.Network(arm)
    schema = head.state_dict()
    with safe_open(folder/"context.safetensors", framework="pt", device="cpu") as f:
        require(f.metadata() == dict(config=digest(folder/"config.json"))
                and set(f.keys()) == set(schema), "Different metadata or layer names")
        tensors = {k:f.get_tensor(k) for k in schema}
    require(all(t.shape == schema[k].shape and t.dtype == schema[k].dtype and torch.isfinite(t).all()
                for k,t in tensors.items()), "Invalid tensor")
    head.load_state_dict(tensors, strict=True)
    require(trial.fingerprint(head) == state and
            (arm not in network.RELATIVE or head.relative.weight.count_nonzero()), "Unexpected head state")
    return head.to(device).eval()


def setup(args, seal):
    require(network.ARMS == lock.METHODS, "Changed head list")
    # Keep the exact mixed reader and narrow loader. The legacy context
    # loader would incorrectly assume that no relative branch was present.
    model, narrow, _, robust, device = prior.setup(args, dict(seal, heads={}))
    heads = {k:load(getattr(args,k), k, seal["heads"][k]["state"], device) for k in lock.METHODS}
    return model, narrow, heads, robust, device


@torch.inference_mode()
def process(folder, items, output, runtime):
    model, narrow, heads, robust, device = runtime
    rows = {m:[] for m in lock.METHODS}
    signatures = {m:sha256() for m in rows}
    gap_count, times = 0, []
    for i in range(0,len(items),32):
        begin = time.monotonic()
        part = items[i:i+32]
        images = [ink.load_image(folder,k) for k in part]
        lines = [robust(x) for x in images]
        gap_count += sum(len(line.gaps) for line in lines)
        for method in rows:
            scores = obs.decisions("context", narrow, heads[method], lines, device)
            trail = obs.read_regions(model, lines, scores, device)
            for key,line,result in zip(part,lines,trail,strict=True):
                geom = dict(id=key["id"], **prior.project(line,result))
                signatures[method].update(lock.dump(geom))
                rows[method].append(dict(key,words=result["words"]))
        torch.cuda.synchronize()
        times.append(time.monotonic()-begin)
    require(gap_count == lock.GAPS and len(times) == lock.COUNT//32, "Different foreground or observation order")
    output.mkdir(mode=0o700)
    results = {}
    for m,data in rows.items():
        path = output/(m+".jsonl")
        fields.write(path,data)
        results[m] = dict(sha256=digest(path),geometry=signatures[m].hexdigest(),
                          regions=sum(len(x["words"]) for x in data), n=len(data))
    return dict(receipts=results, batch_seconds=times, gaps=gap_count)


def run(args):
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and not args.out.exists() and not args.out.is_symlink()
            and not any((p/".git").exists() for p in args.out.resolve().parents), "Fresh offline output only")
    folders = {k:getattr(args,k) for k in lock.METHODS}
    seal = lock.seal(folders, args.history, args.previous)
    require(not args.lock.is_symlink() and digest(args.lock) == args.pin and args.lock.read_bytes() == lock.dump(seal),
            "Different model lock")
    start = datetime.now(timezone.utc).isoformat()
    runtime = setup(args,seal)
    items = ink.manifest(args.data,lock.INPUT)
    require(len(items) == lock.COUNT, "Incomplete panel")
    info = process(args.data,items,args.out,runtime)
    model, narrow, heads, _, _ = runtime
    require(trial.fingerprint(model.reader) == seal["models"][str(args.seed)]["reader"]
            and trial.fingerprint(model.cuts) == seal["cuts"] and trial.fingerprint(narrow) == seal["frozen"]
            and all(trial.fingerprint(h) == seal["heads"][k]["state"] for k,h in heads.items()), "Changed state")
    require(lock.seal(folders, args.history, args.previous) == seal and digest(args.lock) == args.pin,
            "Changed sources, states or lock during observation")
    result = dict(seed=args.seed, lock=args.pin, timestamp=start, scripts=seal["sources"], gpu=seal["gpu"],
                  torch=torch.__version__, cuda=torch.version.cuda, benchmark=torch.backends.cudnn.benchmark,
                  tf32=torch.backends.cuda.matmul.allow_tf32, conv_tf32=torch.backends.cudnn.allow_tf32,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, **info)
    (args.out/"summary.json").write_bytes(lock.dump(result))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("parent","model","weights","data","lock","history","previous","out",*lock.METHODS):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--seed",type=int,choices=lock.SEEDS,required=True)
    p.add_argument("--pin",required=True)
    run(p.parse_args())
