"""One sealed printed reader over every blind study 86 rectangle. No corrections or thresholding."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

import numpy as np

import ink
import robust_ink
import read_retention as old
from read_retention import observer, GPU, FILES
from ink import digest, require

FITS = ("digits-1217","marks-1217","joint-1217","jpeg-1217",
        "marks-1218","jpeg-1218","digits-1218","joint-1218",
        "jpeg-1219","joint-1219","marks-1219","digits-1219")
TRAIN = "ef42d228686ebfdf11cdd9aeddeb5f51617546ed328cdb3b6f98a7b11e95f7af"
COUNT, BATCH = 8064, 32


def sources():
    files = dict(observer.PINS, **{"read_fields.py":old.OBSERVER,
                "read_retention.py":"d339c86bec4ef34dec82d17dfff88c5de2c80b5588a3cee0f289a2c0631a87db",
                "robust_ink.py":"ed06e637b7c98d6bbf55ecf4dea2fc2633446ecf54bf2e34d346f8fe7d85f43b",
                "read_amounts86.py":digest(Path(__file__))})
    root = Path(__file__).resolve().parent
    require(all((root/k).is_file() and not (root/k).is_symlink() and digest(root/k) == v for k,v in files.items())
            and all(Path(m.__file__).resolve().parent == root for m in (ink,robust_ink,old,observer)),
            "Wrong observer sources")
    return files


def encoded(x):
    return (json.dumps(x,allow_nan=False,sort_keys=True)+"\n").encode()


def verify(path,pin,tag,model):
    require(path.is_file() and not path.is_symlink() and digest(path) == pin, "Wrong state lock")
    raw = path.read_bytes()
    doc = json.loads(raw,object_pairs_hook=observer.unique)
    states = doc["states"]
    valid = lambda h: type(h) is str and re.fullmatch("[0-9a-f]{64}",h)
    require(encoded(doc) == raw and doc.keys() == {"schedule","states","inputs","sources","trainer",
            "supplement","order","seal","panel"} and tag in FITS and doc["schedule"] == list(FITS)
            and set(states) == set(FITS) and all(set(s) == set(FILES) and all(map(valid,s.values()))
            for s in states.values()) and all(valid(doc[k]) for k in ("supplement","order","inputs","seal","panel"))
            and len({s[FILES[0]] for s in states.values()}) == len(FITS)
            and doc["sources"] == sources() and doc["trainer"] == TRAIN, "Wrong state roster")
    require(old.bundle(model) == states[tag], "Changed model")
    cfg,report = (json.loads((model/k).read_bytes(),object_pairs_hook=observer.unique)
                  for k in ("config.json","training.json"))
    arm,s = tag.split("-")
    require(report["arm"] == arm and report["seed"] == int(s) and report["gpu"] == GPU
            and report["model_sha256"] == states[tag][FILES[0]] and report["scripts"]["train_amounts86.py"] == TRAIN
            and report["supplement"] == doc["supplement"] and report["pair_order"] == doc["order"]
            and report["steps"] == 2688 and report["frozen_cuts"] == cfg["frozen_cuts"]
            and all(encoded(report[k]) == encoded(v) for k,v in cfg.items()), "Incompatible model")
    return states[tag][FILES[0]],doc["inputs"]


def field(pixels):
    return replace(robust_ink.RobustLine.observe(pixels),gaps=[])


def collect(folder,items,predict,sync):
    require(len(items) == COUNT and [k["id"] for k in items] == sorted({k["id"] for k in items})
            and all((k["width"],k["height"]) == (512,80) for k in items), "Incorrect input list")
    rows,times,geometry = [],[],sha256()
    for j in range(0,COUNT,BATCH):
        tick = time.monotonic()
        group = items[j:j+BATCH]
        lines = [field(ink.load_image(folder,item)) for item in group]
        results = predict(lines)
        for item,line,words in zip(group,lines,results,strict=True):
            boxes = [w["box"] for w in words]
            require(boxes == line.regions([]),"Reading changed the field geometry")
            geometry.update(encoded(dict(id=item["id"],extent=list(line.extent),boxes=boxes)))
            rows.append(dict(item,words=words))
        sync()
        times.append(time.monotonic()-tick)
    return rows,times,geometry.hexdigest()


def run(args):
    old.fresh(args.out)
    require(args.out.resolve() == args.out.absolute() and all(
            not args.out.resolve().is_relative_to(p.resolve()) for p in (args.model,args.data,args.lock.parent)),
            "Output overlaps input")
    weights,inputs = verify(args.lock,args.pin,args.tag,args.model)
    items = ink.manifest(args.data,inputs)
    import read_scratch as read
    import scratch_net
    import torch
    require(observer.sources(read,scratch_net)["read_fields.py"] == old.OBSERVER and
            os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and str(torch.cuda.get_device_properties(0).uuid) == GPU and torch.__version__ == "2.8.0+cu128"
            and torch.version.cuda == "12.8" and torch.backends.cudnn.allow_tf32, "Use offline matched runtime")
    torch.manual_seed(observer.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    stamp = datetime.now(timezone.utc).isoformat()
    model,_ = read.load(args.model,weights,"cuda")

    def predict(lines):
        return read.predict(model,lines,"cuda")

    sample = np.full((80,512),242,dtype=np.uint8)
    sample[19:53,112:178],sample[22:53,208:390] = 31,35
    with torch.inference_mode():
        predict([field(sample)])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        rows,times,geometry = collect(args.data,items,predict,torch.cuda.synchronize)
    require(verify(args.lock,args.pin,args.tag,args.model) == (weights,inputs)
            and ink.manifest(args.data,inputs) == items, "Input or model drift")
    args.out.mkdir(mode=0o700)
    path = args.out/"predictions.jsonl"
    observer.write(path,rows)
    report = dict(tag=args.tag,lock=args.pin,model=weights,scripts=sources(),inputs=inputs,
                  batch=BATCH,timestamp=stamp,gpu=GPU,torch=torch.__version__,cuda=torch.version.cuda,
                  tf32=False,conv_tf32=True,benchmark=False,n=len(rows),predictions=digest(path),geometry=geometry,
                  batch_seconds=times,regions=sum(len(r["words"]) for r in rows),**observer.widths(rows),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    with (args.out/"summary.json").open("xb") as f:
        f.write(encoded(report))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("data","out","model","lock"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--pin",required=True)
    cli.add_argument("--tag",choices=FITS,required=True)
    run(cli.parse_args())
