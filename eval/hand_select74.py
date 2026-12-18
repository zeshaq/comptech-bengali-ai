"""Select the development voting rule, seal it, then measure one comparison on untouched folders."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from . import hand_train74 as train
from finetune.hand_lines import peaks74 as alt

base, row, geometry = train.data.base, train.row74, train.geom
check, digest, read, packed = train.check, train.digest, train.read, train.packed
SEEDS = (1217,1218,1219)
TRIALS = tuple(f"{kind}-{seed}" for kind in ("fixed","warp") for seed in SEEDS)
POOLS = dict(fixed=TRIALS[:3], warp=TRIALS[3:], combined=TRIALS)
DECODERS = ("vote","peaks")
CUTS = tuple(i*6/100 for i in range(1,12))
TR = "26aec103b5e35c6af1bb9ca3b2619fd9c9d81d351ef71c94a78bf3d183da1764"
NET = "7f600e3da5bf2adc68e2b116ce13bc408c253e1d3d3eedcb07b23db1ef9ff43f"


def intended():
    recipe = train.recipe()
    check(recipe["sources"]["hand_train74.py"] == TR and recipe["sources"]["row74.py"] == NET,
          "Different fit")
    paths = [Path(__file__),Path(alt.__file__),Path(alt.__file__).with_name("DETECTOR74-CHOICE.md")]
    return dict(recipe=recipe, versions={p.name:digest(read(p)) for p in paths}, cuts=CUTS, pools=POOLS,
                decoders=DECODERS, rng=7401, draws=5000)


def document(path,pin):
    raw = read(path,pin,restricted=True)
    doc = json.loads(raw)
    check(packed(doc)+b"\n" == raw,"Unexpected encoding")
    return doc


def restore(root,tag,pin):
    check(tag in TRIALS,"Unknown fit")
    directory = root/("rows74-"+tag)
    base.private(directory)
    fit = document(directory/"fit.json",pin)
    expected = {"fit.json","config.json"}
    config = document(directory/"config.json",fit["config"])
    kind,seed = tag.split("-")
    check(packed(config) == packed(dict(train.recipe(),seed=int(seed),warp=kind=="warp",epochs=60))
          and len(fit["history"]) == 60 and fit["parameters"] == 552540, "Different model or training split")
    rng = np.random.default_rng(74000+int(seed))
    for i,record in enumerate(fit["history"],1):
        name = f"epoch-{i}.json"
        expected.add(name)
        saved = document(directory/name,record["receipt"])
        check(record == dict(saved,receipt=record["receipt"]) and record["epoch"] == i
              and record["order"] == digest(rng.permutation(414).tobytes())
              and record["steps"] == 35 and 0 < record["train_seconds"] < float("inf")
              and 0 <= record["loss"] < float("inf"), "Different order, loss or epoch")
        if i == 1 or i%5 == 0:
            name = f"epoch-{i}.safetensors"
            expected.add(name)
            read(directory/name,record["weights"],restricted=True)
    check({p.name for p in directory.iterdir()} == expected, "Incomplete trial or unexpected file")
    final = fit["history"][-1]
    path = directory/"epoch-60.safetensors"
    net = row.Lines()
    state = load_file(path,device="cpu")
    check(all(torch.isfinite(v).all().item() for v in state.values()),"Invalid model state")
    net.load_state_dict(state,strict=True)
    read(path,final["weights"],restricted=True)
    return net.eval(), final


def combine(maps, tags):
    check(len(tags) == len(set(tags)) > 0 and set(tags) <= set(maps),"Bad pool")
    a = np.stack([maps[t] for t in tags])
    check(a.ndim == 4 and a.shape[2:] == (768,5) and a.dtype == np.float32 and np.isfinite(a).all(),
          "Unexpected detector map")
    return a.mean(axis=0,dtype=np.float64).astype(np.float32)


def predict(maps, dims, decoder):
    check(decoder in DECODERS and len(maps) == len(dims), "Invalid decoder or shape")
    if decoder == "peaks":
        plans = [alt.candidates(a,w,h) for a,(w,h) in zip(maps,dims,strict=True)]
        return lambda cut: [alt.boxes(p,cut) for p in plans]
    plans = [row.proposals(a) for a in maps]
    return lambda cut: [row.boxes(p,w,h,cut) for p,(w,h) in zip(plans,dims,strict=True)]


def dimensions(refs):
    return [(r["width"],r["height"]) for r in refs]


def evaluate(maps, refs, decoder, cuts=CUTS):
    call = predict(maps, dimensions(refs),decoder)
    table = []
    for cut in cuts:
        boxes = call(cut)
        result = geometry.measure(refs,boxes)
        a,b = result["iou50"], result["iou75"]
        table.append(dict(threshold=cut,ordered=a["ordered_pages"], complete=a["complete_pages"],
                          f50=a["f1"], f75=b["f1"], tp=a["tp"], fp=a["fp"], fn=a["fn"],
                          iou=a["mean_iou"], ordered75=b["ordered_pages"]))
    return table


def ranking(choice):
    r = choice["best"]
    return (r["ordered"],r["f50"],r["f75"], -len(POOLS[choice["pool"]]), -r["threshold"])


def oracle(refs):
    maps = []
    for ref in refs:
        a = row.targets(row.project(ref))
        p = np.clip(a[:,0],.0001,.9999)
        a[:,0] = np.log(p/(1-p))
        maps.append(a)
    return {name:evaluate(maps,refs,name,(.12,))[0] for name in DECODERS}


def selection(root,pins):
    base.private(root)
    method = intended()
    cues, records = train.data.verify(root/"hand-fit74",train.STAGE)
    dev, refs = train.subset(cues,records,"dev")
    fitrefs = [r for r in records if r["folder_group"] >= 41]
    del cues,records
    x = row.inputs(dev)
    maps, individual = {},{}
    check(set(pins) == set(TRIALS) and len(set(pins.values())) == len(TRIALS), "Incomplete fits")
    for tag in TRIALS:
        net,final = restore(root,tag,pins[tag])
        arr = maps[tag] = row.predict(net,x)
        check(digest(arr.tobytes()) == final["maps"] and
              evaluate(arr,refs,"vote",train.CUTS) == final["scores"], "Dev replay mismatch")
        individual[tag] = dict(weights=final["weights"], maps=final["maps"],
            best={d:max(evaluate(arr,refs,d),key=train.quality) for d in DECODERS})
    trials = []
    for pool,tags in POOLS.items():
        avg = combine(maps,tags)
        for name in DECODERS:
            measured = evaluate(avg,refs,name)
            best = max(measured,key=train.quality)
            trials.append(dict(pool=pool, decoder=name, best=best, maps=digest(avg.tobytes()),grid=measured))
    chosen = max(trials,key=ranking)
    projection = geometry.measure(refs,[train.baseline.detect(a,w,h) for a,(w,h) in
                                        zip(dev,dimensions(refs),strict=True)])
    return dict(method=method, pins=pins, individual=individual, trials=trials, selected=chosen,
                projection=projection, oracle=dict(fit=oracle(fitrefs), dev=oracle(refs)))


def choose(root,out,pins):
    base.private(out.parent)
    base.local(out)
    check(root == out.parent and out.name == "detector74" and not out.exists(), "Use a new direct lab sibling")
    result = selection(root,dict(zip(TRIALS,pins,strict=True)))
    out.mkdir(mode=0o700)
    return train.dump(out/"selection.lock",dict(result,created=train.stamp()))


def verified(root,pin):
    base.private(root/"detector74")
    proof = document(root/"detector74/selection.lock",pin)
    check(packed(proof) == packed(dict(selection(root,proof["pins"]),created=proof["created"])),
          "Changed selection")
    return proof


def infer(root,proof,cues,dims):
    plan = proof["selected"]
    wanted = POOLS[plan["pool"]]
    nets = {t:restore(root,t,proof["pins"][t])[0] for t in wanted}
    tick = perf_counter()
    x = row.inputs(cues)
    avg = combine({t:row.predict(net,x) for t,net in nets.items()},wanted)
    timing = dict(inference=perf_counter()-tick)
    tick = perf_counter()
    boxes = predict(avg,dims,plan["decoder"])(plan["best"]["threshold"])
    timing["decode"] = perf_counter()-tick
    return boxes, digest(avg.tobytes()),timing


def group_counts(refs, boxes):
    """Store each whole folder once, as pages, ordered pages, true positives at both cuts, n+m."""
    records = []
    for k in sorted({r["folder_group"] for r in refs}):
        which = [i for i,r in enumerate(refs) if r["folder_group"] == k]
        result = geometry.measure([refs[i] for i in which],[boxes[i] for i in which])
        a,b = result["iou50"],result["iou75"]
        records.append((a["pages"],a["ordered_pages"],a["tp"],b["tp"],a["references"]+a["predictions"]))
    return np.array(records,dtype=np.int64)


def compare(a,b):
    check(a.shape == b.shape == (25,5) and np.array_equal(a[:,0],b[:,0]) and
          np.all(a[:,0]>0) and np.all(a[:,-1]>0) and np.all(b[:,-1]>0),"Expected 25 paired groups")
    rng = Random(7401)
    indices = np.array([[rng.randrange(len(a)) for _ in range(25)] for _ in range(5000)])
    def rates(counts):
        n,good,x,y,d = counts.T
        return np.stack([good/n,2*x/d,2*y/d],axis=1)
    def draw(counts):
        return rates(counts[indices].sum(axis=1))
    effect = 100*(rates(b.sum(0,keepdims=True))-rates(a.sum(0,keepdims=True)))[0]
    boots = np.sort(100*(draw(b)-draw(a)),axis=0)
    names = ("ordered","f50","f75")
    stats = {k:dict(delta_pp=float(effect[j]),lower_pp=float(boots[124,j]),upper_pp=float(boots[4874,j]))
             for j,k in enumerate(names)}
    stats["advance"] = bool(boots[124,0] > 0 and min(effect[1:]) >= 0)
    return stats


def score(root,pin):
    folder = root/"detector74"
    check({p.name for p in folder.iterdir()} == {"selection.lock"},"Expected a locked selection only")
    proof = verified(root,pin)
    created = datetime.fromisoformat(proof["created"])
    tick = datetime.now(timezone.utc)
    check(created < tick, "Selection clock error")
    cues,refs = train.subset(*train.data.verify(root/"hand-fit74",train.STAGE),"compare")
    dims = dimensions(refs)
    start = perf_counter()
    control = [train.baseline.detect(x,w,h) for x,(w,h) in zip(cues,dims,strict=True)]
    duration = perf_counter()-start
    boxes, maps, elapsed = infer(root,proof,cues,dims)
    raw = dict(projection=control,learnt=boxes)
    report = {k:geometry.measure(refs,x) for k,x in raw.items()}
    changes = compare(group_counts(refs,control),group_counts(refs,boxes))
    evidence = train.dump(folder/"boxes.json",raw)
    return train.dump(folder/"comparison.json",dict(selected=pin, boxes=evidence,maps=maps,
                      start=tick.isoformat(),end=train.stamp(),projection_seconds=duration,
                      detector_seconds=elapsed,report=report,changes=changes))


def verify(root,pin):
    folder = root/"detector74"
    base.private(folder)
    report = document(folder/"comparison.json",pin)
    proof = verified(root,report["selected"])
    raw = document(folder/"boxes.json",report["boxes"])
    cues,refs = train.subset(*train.data.verify(root/"hand-fit74",train.STAGE),"compare")
    dims = dimensions(refs)
    boxes, maps, _ = infer(root,proof,cues,dims)
    old = [train.baseline.detect(x,w,h) for x,(w,h) in zip(cues,dims,strict=True)]
    check(maps == report["maps"] and raw == dict(projection=old,learnt=boxes)
          and report["report"] == {k:geometry.measure(refs,x) for k,x in raw.items()}
          and report["changes"] == compare(group_counts(refs,old),group_counts(refs,boxes)),
          "Different comparison")
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("task",choices=("select","score","verify"))
    cli.add_argument("root",type=Path)
    cli.add_argument("pins",nargs="+")
    args = cli.parse_args()
    if args.task == "select":
        print(choose(args.root,args.root/"detector74",args.pins))
    else:
        pin, = args.pins
        print((score if args.task=="score" else verify)(args.root,pin))
