"""Seal all matched letter fits before observing fields, ordinary lines or diagnostic probes."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

import numpy as np

import ink
import read_retention as old
from ink import require, digest
from read_retention import observer, SEEDS, FILES, GPU

HISTORY = "93b559f7ff25801687b21533761f3b875ed646ff9575c14d9141f74864a07731"
TRAIN = "46281b7f3d1b83ef65048db073a0eb59e6558448100cd32043245fa6726f872e"
EXTRA = "1ca8a2d148e6b075f78ac46c8a69a5dd18b9c89cdcfcc6d0ed1bbb74413e82ce"
REPLAY = "f9c0b4196be0586c834fb901df287904c783d2523c64ab33b17c751092574cc0"
ARMS = ("number","alpha")
FITS = ("number-1217","alpha-1217","alpha-1218","number-1218","number-1219","alpha-1219")
CONTROLS = ("parent", *(f"latin-{s}" for s in SEEDS))
TAGS = (*FITS,*CONTROLS)
SPLITS = dict(fields=("field",5616,"74c9123a12bdfc5861d49a3433d6b7e6e2bed2e931dacddf2f22d71ef481c0e6"),
              **old.SPLITS)
EXPECTED = dict(architecture="printed-words-crnn-1",parent=old.PARENT,gpu=GPU,
                batch=192,epochs=6,steps=2688,rows=86016,boundary_epochs=0,boundaries=[],
                matmul_tf32=True,conv_tf32=True,peak_lr=.00015,torch="2.8.0+cu128",cuda="12.8",
                supplement=EXTRA, replay=REPLAY, latin_count=9177, weight_sum=113547,latin_multiplier=4,
                pair_order="8f26ae81f7b03f9c47e803213bfcbabe39a6c69212fb3dfcbe42ea9745757785",
                panel="6de39accd247cf8a333708e9326ad5e4f81421ca4a31258e94a574725c49bafa",
                initial="0d82cd008c23f7f1b89fa72ef5fb5df00ac5c79caf9831a4b50fd1ad80f55dc0",
                coefficient=0,frozen_cuts="3c279d26e6dcd80bfcb5c1819f88500fc31b8ed9146a996bc407c4d9d963edb7")


def validate(rows):
    require(set(rows) == set(FITS), "Missing matched state")
    end = 0
    for name in FITS:
        r = rows[name]
        arm, seed = name.split("-")
        stage = sha256((REPLAY+"/"+EXTRA+"/"+arm).encode()).hexdigest()
        expected = dict(EXPECTED,seed=int(seed),arm=arm,stage=stage)
        require(all(r[k] == v for k,v in expected.items()) and r["scripts"]["train_alpha.py"] == TRAIN
                and r["scripts"]["train_retention.py"] == old.TRAIN
                and r["reader_sha256"] != r["initial"], "Training recipe changed")
        start = datetime.fromisoformat(r["timestamp"]).timestamp()
        require(start > end and 0 < r["fit_seconds"] < r["total_seconds"]
                and 0 < r["peak_allocated_mib"] <= r["peak_reserved_mib"]
                and len(r["recognition"]) == 6 and all(
                    ep["epoch"] == i and ep["steps"] == i*448 and 0 < ep["loss"] < math.inf
                    and 0 < ep["unweighted_ctc"] < math.inf and ep["seconds"] > 0
                    and math.isclose(ep["words_per_second"]*ep["seconds"],86016)
                    for i,ep in enumerate(r["recognition"],1)), "Incomplete run or wrong order")
        end = start+r["fit_seconds"]
    require(len({r["reader_sha256"] for r in rows.values()}) == 6
            and len({r["weight_sha256"] for r in rows.values()}) == 1, "Repeated model or unequal weighting")
    for key in ("order_sha256","rng_sha256"):
        require(len({r[key] for r in rows.values()}) == 3 and all(
            rows[f"number-{s}"][key] == rows[f"alpha-{s}"][key] for s in SEEDS), "Unpaired training streams")


def sources():
    files = {**observer.PINS,"read_fields.py":old.OBSERVER,
             "read_retention.py":"d339c86bec4ef34dec82d17dfff88c5de2c80b5588a3cee0f289a2c0631a87db",
             "read_alpha.py":digest(Path(__file__))}
    require(all(not Path(__file__).with_name(k).is_symlink() and digest(Path(__file__).with_name(k)) == pin
                for k,pin in files.items()), "Changed observation code")
    return files


def pack(lab):
    folder = lab/"alpha54"
    rows, states = {}, {}
    for tag in FITS:
        p = folder/tag
        hashes = old.bundle(p)
        require((folder/(tag+".hashes")).read_text() == "".join(f"{hashes[k]}  {k}\n" for k in FILES),
                "Transfer mismatch")
        cfg, report = (json.loads((p/k).read_bytes(),object_pairs_hook=observer.unique)
                       for k in ("config.json","training.json"))
        require(all(report[k] == v for k,v in cfg.items()) and report["model_sha256"] == hashes[FILES[0]]
                and all(Path(k).name == k and digest(Path(__file__).with_name(k)) == pin
                        for k,pin in report["scripts"].items()), "Config, model or training source mismatch")
        rows[tag], states[tag] = report, hashes
    validate(rows)
    for tag in CONTROLS:
        p = lab/("printed-scratch01/syllable-27" if tag == "parent" else "keep48/"+tag)
        old.verify(lab/"keep48/models.lock",HISTORY,tag,p)
        states[tag] = old.bundle(p)
    return dict(states=states, history=HISTORY, sources=sources(), trainer=TRAIN, inputs=SPLITS),rows


def encoded(x):
    return (json.dumps(x,allow_nan=False,sort_keys=True)+"\n").encode()


def seal(lab):
    out = lab/"alpha54/models.lock"
    old.fresh(out)
    manifest,_ = pack(lab)
    with out.open("xb") as f:
        f.write(encoded(manifest))
    print(digest(out))


def verify(path,pin,tag,model):
    require(not path.is_symlink() and digest(path) == pin, "Wrong state list")
    doc = json.loads(path.read_bytes(),object_pairs_hook=observer.unique)
    require(set(doc["states"]) == set(TAGS) and tag in TAGS and doc["states"][tag] == old.bundle(model)
            and doc["trainer"] == TRAIN and doc["history"] == HISTORY and doc["sources"] == sources()
            and encoded(doc["inputs"]) == encoded(SPLITS), "Wrong model, observer or inputs")
    return doc["states"][tag][FILES[0]]


def evaluate(root,out,split,predict,sync,torch):
    mode,n,pin = SPLITS[split]
    items = ink.manifest(root,pin)
    require(len(items) == n, "Wrong field count")
    image = np.full((48,130),238,dtype=np.uint8)
    image[12:37,10:55],image[19:37,73:118] = 36,32
    predict([observer.observe(image,mode)])
    sync()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    rows,times,rgb = observer.collect(root,items,mode,predict,sync)
    elapsed = time.monotonic()-start
    require(len(rows) == n and not rgb and len(times) == math.ceil(n/observer.BATCH), "Changed batch plan")
    path = out/(split+".jsonl")
    observer.write(path,rows)
    return dict(mode=mode,n=n,input_sha256=pin,predictions_sha256=digest(path),batch_seconds=times,
                seconds=elapsed,regions=sum(len(r["words"]) for r in rows),**observer.widths(rows),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def run(args):
    import read_scratch as read
    import torch
    old.fresh(args.out)
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == "NVIDIA L40S" and str(torch.cuda.get_device_properties(0).uuid) == GPU
            and torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8"
            and torch.backends.cudnn.allow_tf32, "Use offline matched GPU")
    pin = verify(args.lock,args.pin,args.tag,args.model)
    torch.manual_seed(observer.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    stamp = datetime.now(timezone.utc).isoformat()
    model,_ = read.load(args.model,pin,"cuda")
    args.out.mkdir(mode=0o700)
    def predict(lines):
        return read.predict(model,lines,"cuda")
    results = {k:evaluate(getattr(args,k),args.out,k,predict,torch.cuda.synchronize,torch)
               for k in (SPLITS if args.tag in FITS else ("fields",))}
    info = dict(tag=args.tag,lock_sha256=args.pin,model_sha256=pin,scripts=sources(),score_kind="ctc",
                batch=observer.BATCH,timestamp=stamp,gpu=GPU,torch=torch.__version__,cuda=torch.version.cuda,
                tf32=torch.backends.cuda.matmul.allow_tf32,conv_tf32=torch.backends.cudnn.allow_tf32,results=results)
    observer.write(args.out/"summary.json",[info])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("seal").add_argument("lab",type=Path)
    read = sub.add_parser("read")
    for k in ("model","lock","out",*SPLITS):
        read.add_argument("--"+k,type=Path,required=k not in old.SPLITS)
    read.add_argument("--pin",required=True)
    read.add_argument("--tag",choices=TAGS,required=True)
    args = cli.parse_args()
    if args.action == "seal":
        seal(args.lab)
    else:
        run(args)
