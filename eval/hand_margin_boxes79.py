"""Apply the three fitted edge models to ordered proposals after the model seal. No words."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import hand_margin_train79 as training, hand_fit79 as stage

src,head = training.export, training.head
base,check,digest,read,packed = src.base,src.check,src.digest,src.read,src.packed
STAGE = "8a0c19a7127e310f587ec285f6039f4c07fe6e88616066ab62a00415a72b7e02"
TRAIN = "bbcd435997b6e71dca0f7e7eade01128b5a035eb139ac4cbbe35bd506336b414"
LOCK = "d03217b3d525a43e01a4ce28ab8ac0cfd42042fa19d3818e7a002df0bacde754"
BUILDER = "02abc1339ba172cbf09ae62b9a31800919dcb663d66ba91e975adc16b2002092"
STAGE_CODE = "c3001f54981b67906a855cb5249c278c3760bc9fed3a1b2ac3449c6b8a9f1557"
METHODS = ("base","median","learned","direct")


def frozen(root):
    read(Path(training.__file__),BUILDER)
    read(Path(stage.__file__),STAGE_CODE)
    config = training.recipe()
    seal = training.document(root/"models.lock",LOCK)
    check(seal["train"]==TRAIN and seal["input"]["source"]==STAGE and
          seal["input"]["stage_sha256"]==STAGE_CODE and config["program"]==BUILDER,
          "Different training inputs or program")
    pins = [seal["receipts"][str(seed)] for seed in head.SEEDS]
    check(packed(training.seal(root,TRAIN,pins))==packed(seal),"State lock mismatch")
    models = [training.restore(root,TRAIN,seed,pin)[0] for seed,pin in zip(head.SEEDS,pins,strict=True)]
    return models,seal["input"]["median"]


def adjust(boxes,shifts,width,height):
    check(len(boxes)==len(shifts),"Missing edge correction")
    rows,failed = [],0
    for box,d in zip(boxes,shifts,strict=True):
        moved,fallback = src.margins.correct(box,d,width,height)
        rows.append(moved)
        failed += int(fallback)
    return rows,failed


@torch.inference_mode()
def predict(models,images):
    check(len(models)==3 and all(not m.training for m in models),"Need three frozen heads")
    x = head.summarize(torch.from_numpy(np.stack(images)))
    shifts = torch.stack([m(x) for m in models])
    check(shifts.shape==(3,len(images),4) and torch.isfinite(shifts).all() and
          (shifts.abs() <= torch.tensor(src.margins.CAP)).all(),"Shift out of bounds")
    return shifts.double().mean(0).numpy()


def build(lab):
    root=lab/"margin79"
    models,bias=frozen(root)
    proof,records,proposal = src.detect(lab,STAGE,"comparison")
    keys = [r["image_sha256"] for r in records]
    routes = {m:[] for m in METHODS}
    fallbacks = dict.fromkeys(("median","learned"),0)
    blocks=[]
    for r,boxes in zip(records,proposal,strict=True):
        page=stage.gray(lab/"fit79",r)
        w,h=r["width"],r["height"]
        cues=[src.margins.edges(page,b) for b in boxes]
        offsets=predict(models,cues) if boxes else np.empty((0,4),dtype=np.float64)
        blocks.append(digest(offsets.tobytes()))
        for m,delta in (("median",[bias]*len(boxes)),("learned",offsets)):
            moved,n=adjust(boxes,delta,w,h)
            routes[m].append(moved)
            fallbacks[m]+=n
        identity,failed=adjust(boxes,[[0.]*4]*len(boxes),w,h)
        check(identity==boxes and failed==0,"Zero residual changed an input")
        routes["base"].append(identity)
        routes["direct"].append(r["boxes"])
    check(read(root/"models.lock",LOCK,restricted=True) and digest(packed(routes["base"]))==proof["boxes"],
          "Changed lock or baseline")
    return dict(models=LOCK,stage=proof,program=digest(read(Path(__file__))),order=digest(packed(keys)),
                residuals=digest(packed(blocks)),fallbacks=fallbacks,routes=routes)


def expose(lab,pin):
    path=lab/"margin79/proposals.json"
    if pin is None:
        check(not os.path.lexists(path),"Expected fresh output")
    doc=build(lab)
    if pin is None:
        return training.dump(path,doc)
    check(read(path,pin,restricted=True)==packed(doc)+b"\n","Non-reproducible predictions")
    return pin


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("lab",type=Path)
    parser.add_argument("--replay")
    args=parser.parse_args()
    print(expose(args.lab,args.replay))
