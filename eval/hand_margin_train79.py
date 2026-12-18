"""Fit the fixed margin head on a sealed pair of numeric arrays. Workstation CPU only."""
import argparse
from datetime import datetime, timezone
from io import BytesIO
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from finetune.hand_lines import edge79 as head
from . import hand_margin_inputs79 as export

check,base,read,digest,packed = export.check,export.base,export.read,export.digest,export.packed
document,dump = export.detector.document,export.detector.train.dump
PINS = {**export.PINS,"hand_margin_inputs79.py":"e470a8aac2d9191bf94cf1b06b407c5c188092093fb991abf48736a5b41e016d",
        "edge79.py":"0faca735af9efcf4f7e43089e554232d0ab674837ebd4e62ba67e46a3c2d7111"}
COUNT = 22625


def recipe():
    export.stack()
    for path in (Path(export.__file__),Path(head.__file__)):
        read(path,PINS[path.name])
    check(torch.__version__ == "2.6.0+cu124" and torch.get_num_threads() == 4
          and torch.are_deterministic_algorithms_enabled() and not torch.cuda.is_initialized(),
          "Use frozen CPU Torch stack")
    return dict(pins=PINS,plan=export.PLAN,program=digest(read(Path(__file__))),seeds=list(head.SEEDS),
                batch=head.BATCH,epochs=head.EPOCHS,torch=torch.__version__,numpy=np.__version__,
                parameters=COUNT,threads=4,beta=.05,weight_decay=.01,clip=5.)


def data(folder,pin):
    base.private(folder)
    info = document(folder/"summary.json",pin)
    n = info["matched"]
    check({p.name for p in folder.iterdir()} == {*export.FILES,"summary.json"} and
          info["part"]=="fit" and info["n"]==334 and 0 < n <= 6046 and n <= info["proposals"]
          and info["selection"]==export.SELECTION and info["plan"]==export.PLAN
          and info["exporter"]==PINS["hand_margin_inputs79.py"] and info["detector"]==export.PINS
          and info["files"].keys()==set(export.FILES),"Unexpected training receipt")
    arrays = []
    for k,kind,shape in zip(export.FILES,("uint8","float64"),((n,4,48,128),(n,4)),strict=True):
        raw = read(folder/k,info["files"][k],restricted=True)
        arr = np.load(BytesIO(raw),allow_pickle=False)
        check(arr.shape==shape and arr.dtype==kind and arr.flags.c_contiguous and np.isfinite(arr).all()
              and export.npy(arr)==raw,"Different shape, encoding or values")
        arrays.append(arr)
    images,delta = arrays
    check(info["median"]==np.median(delta,axis=0).tolist(),"Changed training median")
    features = torch.cat([head.summarize(x) for x in torch.from_numpy(images).split(64)])
    return info,features,torch.from_numpy(delta).float()


def state(model):
    names = {k:digest(v.detach().contiguous().numpy().tobytes()) for k,v in model.state_dict().items()}
    return digest(packed(names))


def optimize(model,x,y,seed,epochs):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(),lr=head.rate(1),weight_decay=.01,foreach=False)
    results = []
    model.train()
    for epoch in range(1,epochs+1):
        ids = rng.permutation(len(x))
        rate = head.rate(epoch)
        for group in opt.param_groups:
            group["lr"] = rate
        total,steps = 0.,0
        for batch in torch.from_numpy(ids).split(head.BATCH):
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(x[batch]),y[batch],beta=.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True,foreach=False)
            opt.step()
            total += float(loss.detach())*len(batch)
            steps += 1
        check(0 <= total < float("inf") and steps == (len(x)+head.BATCH-1)//head.BATCH,"Training failure")
        results.append(dict(epoch=epoch,rate=rate,loss=total/len(x),steps=steps,order=digest(ids.tobytes())))
    return results


def fresh(seed):
    check(seed in head.SEEDS,"Unplanned training seed")
    torch.manual_seed(seed)
    model = head.Regressor()
    check(sum(p.numel() for p in model.parameters())==COUNT,"Unexpected parameter count")
    return model


def clock():
    return datetime.now(timezone.utc).isoformat()


def fit(root,pin,seed):
    base.private(root)
    out = root/str(seed)
    check(not os.path.lexists(out),"Use fresh directory")
    config = recipe()
    started = clock()
    info,x,y = data(root/"train",pin)
    model = fresh(seed)
    initial = state(model)
    tick = perf_counter()
    history = optimize(model,x,y,seed,head.EPOCHS)
    elapsed = perf_counter()-tick
    check(all(torch.isfinite(v).all() for v in model.state_dict().values()) and state(model)!=initial
          and config==recipe() and document(root/"train/summary.json",pin)==info,"Changed recipe or model")
    out.mkdir(mode=0o700)
    file = out/"head.safetensors"
    save_file(model.state_dict(),file,metadata={"input":pin,"seed":str(seed)})
    weights = digest(read(file,restricted=True))
    trial = fresh(seed)
    trial.load_state_dict(load_file(file),strict=True)
    check(state(trial)==state(model),"State serialization failure")
    return dump(out/"fit.json",dict(config=config,seed=seed,train=pin,examples=len(x),history=history,
                started=started,ended=clock(),seconds=elapsed,initial=initial,final=state(model),weights=weights))


def restore(root,pin,seed,receipt):
    base.private(root)
    folder = root/str(seed)
    base.private(folder)
    check({p.name for p in folder.iterdir()}=={"fit.json","head.safetensors"},"Unexpected fit files")
    config = recipe()
    info = document(root/"train/summary.json",pin)
    doc = document(folder/"fit.json",receipt)
    model = fresh(seed)
    check(packed(config)==packed(doc["config"]) and doc["train"]==pin and doc["seed"]==seed and
          doc["initial"]==state(model) and doc["final"]!=doc["initial"] and doc["examples"]==info["matched"]
          and len(doc["history"])==head.EPOCHS,"Unexpected recipe or seed")
    dt = [datetime.fromisoformat(doc[k]) for k in ("started","ended")]
    check(all(d.tzinfo==timezone.utc for d in dt) and 0<doc["seconds"]<=(dt[1]-dt[0]).total_seconds(),
          "Wrong training chronology")
    rng = np.random.default_rng(seed)
    for i,row in enumerate(doc["history"],1):
        check(row["epoch"]==i and row["rate"]==head.rate(i) and row["order"]==
              digest(rng.permutation(info["matched"]).tobytes()) and 0<=row["loss"]<float("inf")
              and row["steps"]==(info["matched"]+head.BATCH-1)//head.BATCH,"Lost epoch or changed order")
    file = folder/"head.safetensors"
    read(file,doc["weights"],restricted=True)
    model.load_state_dict(load_file(file),strict=True)
    check(state(model)==doc["final"] and all(torch.isfinite(v).all() for v in model.state_dict().values()),
          "Invalid head weights")
    return model.eval(),doc


def seal(root,pin,receipts):
    info,_,_ = data(root/"train",pin)
    fits = {str(k):restore(root,pin,k,v)[1] for k,v in zip(head.SEEDS,receipts,strict=True)}
    check(len({doc["final"] for doc in fits.values()})==len(head.SEEDS),"Duplicate heads")
    return dict(train=pin,input=info,receipts=dict(zip(map(str,head.SEEDS),receipts,strict=True)),fits=fits)


if __name__=="__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--train",required=True)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed",type=int,choices=head.SEEDS)
    group.add_argument("--seal",nargs=3)
    args=cli.parse_args()
    if args.seed:
        print(fit(args.folder,args.train,args.seed))
    else:
        result = seal(args.folder,args.train,args.seal)
        print(dump(args.folder/"models.lock",result))
