"""Blind printed line comparison. Preserve all path inputs and actual cut decisions."""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time

import torch
from safetensors import safe_open

import partition89 as net
import partition89_decode as exact
import partition89_lock as lock
import read_spacing78 as archived
import read_tracking as prior
from read_tracking import trial, ink, fields, obs, digest, require


def load(folder, arm, state, device):
    if arm == "varied":
        return archived.load(folder,arm,state,device)
    head = net.Network(arm)
    schema = head.state_dict()
    with safe_open(folder/"context.safetensors",framework="pt",device="cpu") as f:
        require(f.metadata() == dict(config=digest(folder/"config.json"))
                and set(f.keys()) == set(schema), "Different metadata or layer names")
        tensors = {k:f.get_tensor(k) for k in schema}
    require(all(t.shape == schema[k].shape and t.dtype == schema[k].dtype and torch.isfinite(t).all()
                for k,t in tensors.items()), "Invalid tensor")
    head.load_state_dict(tensors,strict=True)
    require(trial.fingerprint(head) == state and all(tensors[k].count_nonzero()
            for k in ("query.weight","key.weight","width.weight")), "Unexpected head state")
    return head.to(device).eval()


def setup(args, seal):
    require(net.ARMS == lock.METHODS[1:], "Changed head list")
    model,narrow,_,robust,device = prior.setup(args,dict(seal,heads={}))
    heads = {k:load(getattr(args,k),k,seal["heads"][k]["state"],device) for k in lock.METHODS}
    return model,narrow,heads,robust,device


def encode(lines, narrow, device):
    """The same 1,024-view chunks, left-aligned padding and key zero as observe_spacing."""
    sizes = [len(line.gaps) for line in lines]
    views = [pair for line in lines for pair in line.contexts()]
    meta = [v for line in lines for v in obs.geometry(line)]
    require(sizes and len(views) == len(meta) == sum(sizes), "Unaligned views")
    lengths = torch.tensor(sizes,device=device)
    cols = torch.arange(max(sizes),device=device)
    valid = cols < lengths[:,None]
    if not views:
        return torch.empty((len(lines),0,134),device=device),valid
    chunks = []
    for i in range(0,len(views),1024):
        pixels = obs.read.images([p for p,_ in views[i:i+1024]],device)
        geometry = torch.tensor(meta[i:i+1024],device=device,dtype=torch.float32)
        chunks.append(net.base.encode(narrow.cuts,pixels,geometry))
    start = lengths.cumsum(0)-lengths
    ids = (start[:,None]+cols).masked_fill(~valid,0)
    return torch.cat(chunks)[ids],valid


def classify(heads, features, valid):
    """Decode one complete partition per line. Keep the margins separate from the cuts."""
    net.checked_mask(valid)
    sizes = valid.sum(1).tolist()
    result = [{} for _ in sizes]
    varied = heads["varied"](features,valid)
    unary, local = heads["unary"](features,valid)
    joint, spans = heads["joint"](features,valid)
    residual = local.diagonal(offset=1,dim1=1,dim2=2)
    added = net.local(unary,local,valid)
    data = torch.stack((varied,unary,residual,added,joint),dim=1).tolist()
    for row,n,values,table in zip(result,sizes,data,spans.tolist(),strict=True):
        a,b,c,d,e = (v[:n] for v in values)
        require(all(map(math.isfinite,a+b+c+d)), "Invalid unary scores")
        row["varied"] = dict(logits=a, cuts=[v >= 0 for v in a], margins=a, tied=0. in a)
        row["unary"] = dict(logits=b,residual=c,cuts=[v >= 0 for v in d],margins=d,tied=0. in d)
        arcs = [t[i:n+1] for i,t in enumerate(table[:n+1])]
        row["joint"] = dict(logits=e,spans=arcs,**exact.decode(e,arcs))
    return result


def recognize(model, lines, decisions, device):
    """Keep the study 78 word ordering, 192-word chunks, masks, lengths and raw CTC scores."""
    boxes, crops, answers = [], [], []
    for line,row in zip(lines,decisions,strict=True):
        require(all(type(c) is bool for c in row["cuts"]), "Expected an explicit path")
        regions = line.regions(row["cuts"])
        boxes.append(regions)
        crops.extend(line.word(box) for box in regions)
    for i in range(0,len(crops),192):
        batch,steps = zip(*crops[i:i+192])
        logits = model.reader(obs.read.images(batch,device))
        answers.extend(obs.read.readings(logits,torch.tensor(steps),model.alphabet))
    require(len(answers) == len(crops), "Missing recognition results")
    results = iter(answers)
    words = []
    for group in boxes:
        row = []
        for b in group:
            text,score = next(results)
            row.append(dict(box=b,text=text,score=score))
        words.append(row)
    return words


@torch.inference_mode()
def process(folder, items, output, runtime):
    model,narrow,heads,robust,device = runtime
    rows = {k:[] for k in lock.METHODS}
    gap_count,times = 0,[]
    output.mkdir(mode=0o700)
    evidence = output/"positions.jsonl"
    with evidence.open("xb") as stream:
        for i in range(0,len(items),32):
            begin = time.monotonic()
            part = items[i:i+32]
            lines = [robust(ink.load_image(folder,k)) for k in part]
            gap_count += sum(len(line.gaps) for line in lines)
            decisions = classify(heads,*encode(lines,narrow,device))
            for key,line,methods in zip(part,lines,decisions,strict=True):
                stream.write(lock.dump(dict(id=key["id"],extent=line.extent,gaps=line.gaps,methods=methods)))
            for method in rows:
                groups = recognize(model,lines,[r[method] for r in decisions],device)
                for key,words in zip(part,groups,strict=True):
                    rows[method].append(dict(key,words=words))
            torch.cuda.synchronize()
            times.append(time.monotonic()-begin)
    require(gap_count == lock.GAPS and len(times) == lock.COUNT//32, "Changed foreground or order")
    results = {}
    for m,data in rows.items():
        path = output/(m+".jsonl")
        fields.write(path,data)
        results[m] = dict(sha256=digest(path),regions=sum(len(x["words"]) for x in data),n=len(data))
    return dict(receipts=results,batch_seconds=times,gaps=gap_count,positions=digest(evidence))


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
