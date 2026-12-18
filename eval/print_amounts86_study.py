"""Verify the 12 blind field runs, reproject original ink on CPU and score every capture."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

if __package__:
    from . import print_amounts86_seal as seal, print_amounts86_metrics as metrics
else:
    import print_amounts86_seal as seal
    import print_amounts86_metrics as metrics
import print_tracking_metrics as tracking

panel,runs,check,dump = seal.panel,seal.runs,seal.check,seal.dump
private,digest = seal.private,seal.digest
FILES = ("summary.json","predictions.jsonl")


def sources():
    here = Path(__file__).resolve().parent
    names = ("print_amounts86_study","print_amounts86_seal","type63_seal","print_amounts86_metrics",
             "print_captures83_metrics","printed_evidence","print_tracking_metrics","print_tracking_geometry")
    check(all(Path(sys.modules[name].__file__).resolve() == here/(n+".py")
              for n in names for name in (n,"eval."+n) if name in sys.modules), "Different scoring module")
    paths = [*(here/(k+".py") for k in names),seal.SRC/"AMOUNTS86.md",*seal.PROTOCOL]
    return {**panel.scripts(),**runs.sources(),**{p.name:digest(p) for p in paths}}


def source_pin():
    return sha256(dump(sources())).hexdigest()


def projection(folder,items):
    """Compute the complete extent before examining any predictions. No hints from the references."""
    boxes,h = [],sha256()
    for item in items:
        line = panel.ink.Line.observe(panel.ink.load_image(folder,item))
        loc = line.regions([False]*len(line.gaps))
        check(loc == ([list(line.extent)] if line.extent else []),"Inconsistent occupied region")
        h.update(dump(dict(id=item["id"],extent=list(line.extent),boxes=loc)))
        boxes.append(loc)
    sizes = runs.observer.widths([dict(words=[dict(box=b) for b in group]) for group in boxes])
    return boxes,dict(geometry=h.hexdigest(),regions=sum(map(len,boxes)),**sizes)


def runtime(info,required,after):
    cost = {"timestamp","peak_allocated_mib","peak_reserved_mib","batch_seconds"}
    check(type(info) is dict and info.keys() == required.keys() | cost
          and all(dump(info[k]) == dump(v) for k,v in required.items()), "Incorrect observation")
    stamp = datetime.fromisoformat(info["timestamp"])
    times = info["batch_seconds"]
    memory = [info[k] for k in ("peak_allocated_mib","peak_reserved_mib")]
    check(stamp.tzinfo == timezone.utc and stamp.timestamp() > after and type(times) is list
          and len(times) == runs.COUNT//runs.BATCH and all(map(seal.positive,[*times,*memory]))
          and memory[0] <= memory[1],"Invalid runtime or observation order")
    return stamp.timestamp()+math.fsum(times)


def stream(path,items,positions,pin):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == pin and data.endswith(b"\n"),"Changed prediction file")
    out = []
    for line,item,boxes in zip(data.splitlines(),items,positions,strict=True):
        words = tracking.decode(line,item)
        check([w["box"] for w in words] == boxes,"Missing or changed region")
        out.append(words)
    return out


def observe(lab,state,pin,after,host):
    root = lab/"amount86"
    private(root/"models.lock")
    check(digest(root/"models.lock") == pin and (root/"models.lock").read_bytes() == dump(state)
          and len(set(host)) == len(host) == len(runs.FITS) and all(map(seal.valid,host)),
          "Incomplete model or observation roster")
    folder = lab/"amount86-dev/inputs"
    items = panel.ink.manifest(folder,state["inputs"])
    check(len(items) == runs.COUNT and [v["id"] for v in items] == sorted({v["id"] for v in items}),
          "Unexpected input order")
    boxes,proof = projection(folder,items)
    runtime_records,readings = {},{a:{} for a in metrics.ARMS}
    private(root/"reads",True)
    for tag,h in zip(runs.FITS,host,strict=True):
        arm,seed = tag.split("-")
        hashes = seal.receipt(root/"reads",tag,FILES,h)
        loc = root/"reads"/tag
        info = seal.history.raw(loc/FILES[0])
        required = dict(tag=tag,lock=pin,model=state["states"][tag][runs.FILES[0]],scripts=runs.sources(),
                        inputs=state["inputs"],batch=runs.BATCH,gpu=runs.GPU,torch="2.8.0+cu128",cuda="12.8",
                        tf32=False,conv_tf32=True,benchmark=False,n=len(items),predictions=hashes[FILES[1]],**proof)
        after = runtime(info,required,after)
        readings[arm][int(seed)] = stream(loc/FILES[1],items,boxes,info["predictions"])
        runtime_records[tag] = {k:v for k,v in info.items() if k not in ("gpu","scripts","tag")}
    return items,proof,readings,runtime_records


def score(lab,supplement,pack,lock,host,source):
    check(source_pin() == source and metrics.ARMS == seal.ARMS and metrics.SEEDS == tracking.SEEDS
          and panel.CAPTURES == metrics.CAPTURES and {f"{a}-{s}" for a in metrics.ARMS for s in metrics.SEEDS}
          == set(runs.FITS), "Changed sources or factors")
    state,fits,end = seal.pack_models(lab,supplement,pack)
    items,proof,readings,records = observe(lab,state,lock,end,host)
    groups = panel.load(lab/"amount86-dev",pack)
    rows = sorted((r for g in groups.values() for r in g),key=lambda r:r[0])
    check([(i,item) for i,_,item in rows] == list(enumerate(items)),"Misaligned labels")
    measured = metrics.score([r for _,r,_ in rows],readings)
    check(source == source_pin() and digest(lab/"amount86-dev/summary.json") == pack
          and digest(lab/"amount86-train/summary.json") == supplement and digest(lab/"amount86/models.lock") == lock,
          "Changed study materials")
    return dict(measured,inputs=state["inputs"],pack=pack,supplement=supplement,model_lock=lock,
                host=dict(zip(runs.FITS,host,strict=True)),runtime=records,position=proof,
                fit={tag:{k:r[k] for k in seal.history.DETAILS} for tag,r in fits.items()},
                sources_sha256=sources(),source_pin=source)


if __name__ == "__main__":
    os.umask(0o077)
    cli = seal.parser()
    cli.description = __doc__
    cli.add_argument("--host",nargs=len(runs.FITS),required=True)
    cli.add_argument("--source",required=True)
    cli.add_argument("--lock",required=True)
    print(json.dumps(score(**vars(cli.parse_args())),allow_nan=False,sort_keys=True))
