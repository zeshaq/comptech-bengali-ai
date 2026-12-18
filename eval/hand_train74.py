"""Private CPU-only development fits and fit-versus-development geometry on the 74 split."""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from finetune.hand_lines import row74
from . import hand_measure74 as geom, hand_projection74 as baseline

if "BENCH74" in os.environ:
    sys.path.append(os.environ["BENCH74"])
from . import hand_fit74 as data

check, digest, read, packed = data.check, data.digest, data.read, data.packed
STAGE = "e43ee98c1f09b8e190f5a718b08563cccc72ed8e90dd047532b536860a7e6c73"
SPLITS = {"fit": (41,127,414,7456), "dev": (25,41,76,1383), "compare": (0,25,129,2444)}
CUTS = (.12,.18,.24,.30,.36,.42,.48,.54,.60)
N = 12
FIXED = {"hand_fit74.py":"b6ae8be2b6754666f5d24ae0112b8f843962069871c09616d643cced92b1cf9a",
         "hand_measure74.py":"e9283b61814c60470a8745671f182b8ec83a6b59d937f14d10dfad5dd549f094",
         "pilot_geometry.py":"2f530b22612e14827e2dcf9435b94c6de451188d42c1677ed01ea37a90a47de5",
         "hand_projection74.py":"4e1a2b6a4f0b83a78e79149befbe13b2d1c5200d16e78759d8619b00cc741379"}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj):
    raw = packed(obj)+b"\n"
    with path.open("xb") as stream:
        stream.write(raw)
    check(read(path,restricted=True) == raw, "Different receipt after writing")
    return digest(raw)


def recipe():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
          [os.environ.get(k+"_NUM_THREADS") for k in ("OMP","MKL","OPENBLAS")] == ["4","4","1"],
          "Expected four CPU threads and no GPUs")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    paths = [Path(__file__),Path(row74.__file__),Path(row74.__file__).with_name("DETECTOR74.md")]
    scripts = {p.name:digest(read(p)) for p in paths}
    for name,pin in FIXED.items():
        read(Path(__file__).with_name(name),pin)
    return dict(stage=STAGE, sources={**FIXED,**scripts}, python=sys.version.split()[0], torch=torch.__version__,
                numpy=np.__version__, threads=torch.get_num_threads(), splits=SPLITS, cuts=CUTS, batch=N)


def subset(cues, records, part):
    low, high, n, expected = SPLITS[part]
    take = [i for i,r in enumerate(records) if low <= r["folder_group"] < high]
    refs = [records[i] for i in take]
    check(len(refs) == n and sum(len(r["boxes"]) for r in refs) == expected
          and {r["folder_group"] for r in refs} == set(range(low,high)), "Different split")
    return cues[take], refs


def measure(rows, refs, cuts=CUTS):
    props = [row74.proposals(s) for s in rows]
    output = []
    for cut in cuts:
        boxes = [row74.boxes(c, r["width"],r["height"],cut) for c,r in zip(props,refs,strict=True)]
        scores = geom.measure(refs, boxes)
        a,b = scores["iou50"],scores["iou75"]
        output.append(dict(threshold=cut, ordered=a["ordered_pages"], complete=a["complete_pages"],
                           f50=a["f1"], f75=b["f1"], tp=a["tp"], fp=a["fp"], fn=a["fn"],
                           iou=a["mean_iou"], ordered75=b["ordered_pages"]))
    return output


def quality(item):
    """Dev comparison per epoch. Prefer complete ordered pages, F1, then the lower threshold."""
    return item["ordered"], item["f50"], item["f75"], -item["threshold"]


def fit(stage, out, seed, warp, epochs):
    config = dict(recipe(), seed=seed, warp=warp, epochs=epochs)
    check(type(seed) is int and seed in (1217,1218,1219) and type(warp) is bool and
          type(epochs) is int and epochs >= 10 and epochs % 5 == 0, "Unsupported plan")
    data.base.private(out.parent)
    data.base.local(out)
    check(not out.is_relative_to(stage) and not out.exists(), "Need a new private folder")
    cues, records = data.verify(stage,STAGE)
    x, fit_refs = subset(cues, records, "fit")
    dev, refs = subset(cues, records, "dev")
    del cues,records
    train,validation = row74.inputs(x),row74.inputs(dev)
    targets = list(map(row74.project,fit_refs))
    torch.manual_seed(seed)
    order = np.random.default_rng(74000+seed)
    rng = np.random.default_rng(75000+seed)
    net = row74.Lines()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0014, weight_decay=.008)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0014,
                   steps_per_epoch=math.ceil(len(train)/N),epochs=epochs,pct_start=.1,div_factor=5,
                   final_div_factor=10,cycle_momentum=False)
    out.mkdir(mode=0o700)
    anchor = dump(out/"config.json",config)
    started = stamp()
    tic = perf_counter()
    projection = geom.measure(refs, [baseline.detect(im, r["width"], r["height"])
                                     for im,r in zip(dev,refs,strict=True)])
    print("projection",projection["iou50"]["ordered_pages"],projection["iou50"]["f1"],
          projection["iou75"]["f1"], flush=True)
    history = []
    for epoch in range(1,epochs+1):
        perm = order.permutation(len(train))
        tick = perf_counter()
        net.train()
        trainloss = []
        for start in range(0,len(perm),N):
            idx = perm[start:start+N]
            images, gold = row74.training_batch(train,targets,idx,rng,warp)
            optimizer.zero_grad(set_to_none=True)
            value = row74.loss(net(images),gold)
            check(torch.isfinite(value).item(),"Nonfinite loss")
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            trainloss.append(len(idx)*value.item())
        row = dict(epoch=epoch,loss=math.fsum(trainloss)/len(train),order=digest(perm.tobytes()),
                   steps=len(trainloss),train_seconds=perf_counter()-tick)
        if epoch % 5 == 0 or epoch == 1:
            tick = perf_counter()
            arr = row74.predict(net,validation)
            elapsed = perf_counter()-tick
            check(np.isfinite(arr).all() and all(torch.isfinite(v).all().item() for v in net.state_dict().values()),
                  "Nonfinite validation")
            path = out/f"epoch-{epoch}.safetensors"
            save_file(net.state_dict(), path)
            weights = digest(read(path,restricted=True))
            probe = row74.Lines()
            probe.load_state_dict(load_file(path),strict=True)
            check(np.array_equal(arr,row74.predict(probe,validation)), "State did not reproduce line maps")
            scores = measure(arr,refs)
            selected = max(scores,key=quality)
            row.update(scores=scores, selected=selected, weights=weights, maps=digest(arr.tobytes()),
                       dev_seconds=elapsed, validation_seconds=perf_counter()-tick)
            print(epoch,round(row["loss"],5),*[round(selected[k],5) for k in
                  ("threshold","ordered","f50","f75","tp","fp","fn")],round(perf_counter()-tic,2),flush=True)
        row["receipt"] = dump(out/f"epoch-{epoch}.json",row)
        history.append(row)
    check(recipe() == {k:config[k] for k in recipe()} and digest(read(out/"config.json")) == anchor, "Drift")
    best = max((r for r in history if "scores" in r), key=lambda r:quality(r["selected"]))
    return dump(out/"fit.json",dict(config=anchor,started=started,ended=stamp(),projection=projection,
                parameters=sum(t.numel() for t in net.parameters()), seconds=perf_counter()-tic,
                best=best["epoch"],cut=best["selected"]["threshold"], history=history))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("stage",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--seed",type=int,required=True)
    cli.add_argument("--warp",action="store_true")
    cli.add_argument("--epochs",type=int,default=60)
    args = cli.parse_args()
    print(fit(args.stage,args.out,args.seed,args.warp,args.epochs))
