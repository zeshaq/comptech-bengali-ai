"""Observe the frozen spacing heads on anonymous single bands in the original tracking pipeline."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import time

import torch

import read_tracking as prior
from read_tracking import trial, ink, fields, obs, digest, require
import spacing59_lock as lock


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
    seal = lock.seal(folders, args.history)
    require(not args.lock.is_symlink() and digest(args.lock) == args.pin and args.lock.read_bytes() == lock.dump(seal),
            "Different model lock")
    start = datetime.now(timezone.utc).isoformat()
    runtime = prior.setup(args,seal)
    items = ink.manifest(args.data,lock.INPUT)
    require(len(items) == lock.COUNT, "Incomplete panel")
    info = process(args.data,items,args.out,runtime)
    model, narrow, heads, _, _ = runtime
    require(trial.fingerprint(model.reader) == seal["models"][str(args.seed)]["reader"]
            and trial.fingerprint(model.cuts) == seal["cuts"] and trial.fingerprint(narrow) == seal["frozen"]
            and all(trial.fingerprint(h) == seal["heads"][k]["state"] for k,h in heads.items()), "Changed state")
    result = dict(seed=args.seed, lock=args.pin, timestamp=start, scripts=seal["sources"], gpu=seal["gpu"],
                  torch=torch.__version__, cuda=torch.version.cuda, benchmark=torch.backends.cudnn.benchmark,
                  tf32=torch.backends.cuda.matmul.allow_tf32, conv_tf32=torch.backends.cudnn.allow_tf32,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, **info)
    (args.out/"summary.json").write_bytes(lock.dump(result))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("parent","model","weights","data","lock","history","out",*lock.METHODS):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--seed",type=int,choices=lock.SEEDS,required=True)
    p.add_argument("--pin",required=True)
    run(p.parse_args())
