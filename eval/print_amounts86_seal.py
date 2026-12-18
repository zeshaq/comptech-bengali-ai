"""Check both inventories and all twelve amount fits before running any reader on development."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

if __package__:
    from . import print_amounts86 as panel, type63_seal as history
else:
    import print_amounts86 as panel
    import type63_seal as history
import read_amounts86 as runs

SRC, old = history.SRC, history.previous
check, digest, dump = panel.check, panel.ink.digest, runs.encoded
private = panel.panel.private
PROTOCOL = {
    Path(history.__file__): "febe9d5a082a832ee3d1a29da8671bc823d0914dcdc32caa63566ea0219a6f1e",
    SRC/"read_alpha.py": "492d2e6e815aaa6515421af63a3a920391b64d13c371971263a0c1cd8d7b2625",
    SRC/"amount86_train.py": "32dee05a6edf478389c380a9632618d9817b03d8b6686c08f613dc318047ba3a",
    SRC/"read_amounts86.py": "54fb8c45074242be6d31bc82b0ee94f46ee1cda9c0d108b89a045476c815c055",
}
ARMS = ("digits","marks","jpeg","joint")
ARRAYS = {f"{a}.{k}.npy" for a in ARMS for k in ("word_images","targets","frames","sizes")}
DESIGN = "0b784be808d57ff8b7d73f10738197718729d012fdd4c927850b5f784f854610"


def valid(pin):
    return type(pin) is str and bool(re.fullmatch("[a-f0-9]{64}",pin))


def scripts(lab):
    """Reuse the verified rehearsal sources without shipping old trainers or tests unnecessarily."""
    for path,pin in PROTOCOL.items():
        history.pinned(path,pin)
    archived = lab/"type63b/type63b-fit-src/hashes"
    roster = history.pinned(archived,history.SOURCE).decode("ascii").splitlines()
    names = {x[66:]:x[:64] for x in roster if not x[66:].startswith("test_")}
    check(names.pop("train_type63.py") == history.TRAIN and names["train_alpha.py"] == old.TRAIN
          and names["train_retention.py"] == old.old.TRAIN, "Changed rehearsal trainer")
    names["train_amounts86.py"] = runs.TRAIN
    for k,v in names.items():
        history.pinned(SRC/k,v)
    return names


def inventory(root,pin,train):
    private(root,True)
    private(root/"summary.json")
    info = json.loads(history.pinned(root/"summary.json",pin),object_pairs_hook=runs.observer.unique)
    names = {*panel.INVENTORY}
    if train:
        names.add("crops")
    check(info["guard"] == panel.GUARD and info["keys"].keys() == names, "Incomplete inventory")
    keys = {}
    for k in names:
        path = root/(k+".sha256")
        private(path)
        values = history.pinned(path,info["files"][path.name]).decode("ascii").splitlines()
        keys[k] = set(values)
        check(len(values) == info["keys"][k] and values == sorted(keys[k]) and all(map(valid,values)),
              "Invalid exclusion list")
    return info,keys


def separate(train,dev,prior):
    """Cross-check complete inventories, including normalized aliases against bare literals."""
    for source in (train,dev):
        check(all(not (v & prior[k]) for k,v in source.items()), "Historical overlap")
        for a,b in (("labels","words"),("values","aliases")):
            check(not ((source[a] | source[b]) & (prior[a] | prior[b])), "Historical alias overlap")
    check(all(not (train[k] & v) for k,v in dev.items()), "Partition overlap")
    for a,b in (("labels","words"),("values","aliases")):
        check(not ((train[a] | train[b]) & (dev[a] | dev[b])), "Cross-partition alias overlap")


def inputs(lab,supplement,pack):
    private(lab,True)
    check(lab.resolve() == lab.absolute() and not any((p/".git").exists() for p in (lab,*lab.parents)),
          "Private lab only")
    root = lab/"amount86-train"
    meta,train = inventory(root,supplement,True)
    test,dev = inventory(lab/"amount86-dev",pack,False)
    pool,pins = panel.history(lab)
    separate(train,dev,pool)
    check(len(pins) == 116 and pins == test["exclusions"] and test["scripts"] == panel.scripts()
          and test["version"] == panel.VERSION and test["plan"] == panel.PLAN
          and test["counts"]["captures"] == runs.COUNT == 8064, "Changed development data")
    check(meta["version"] == "amount86-train-2" and meta["design_sha256"] == DESIGN
          and meta["scripts"] == {**panel.prior.scripts(),"amount86_train.py":digest(SRC/"amount86_train.py")}
          and meta["count"] == 12288 and meta["alias_limit"] == 24 and valid(meta["order_sha256"])
          and meta["alphabet"] == panel.t.vocab.ALPHABET.replace(" ","")
          and meta["estimator"] == "ink.Line.observe" and meta["cuts"] is False and meta["min_iou"] == .5,
          "Different training protocol")
    names = {*ARRAYS,"pairs.jsonl",*(k+".sha256" for k in train)}
    check(meta["files"].keys() == names and {p.name for p in root.iterdir()} == {*names,"summary.json"},
          "Unexpected supplement files")
    for k in (*ARRAYS,"pairs.jsonl"):
        private(root/k)
        check(digest(root/k) == meta["files"][k],"Changed training input")
    inputs = test["inputs_sha256"]
    check(inputs == test["files"]["inputs/manifest.jsonl"] and inputs == digest(lab/"amount86-dev/inputs/manifest.jsonl"),
          "Different anonymous panel")
    return dict(supplement=supplement,order=meta["order_sha256"],panel=pack,inputs=inputs,
                trainer=runs.TRAIN,sources=runs.sources(),seal=digest(Path(__file__))),scripts(lab)


def expected(tag,base,code,model):
    check(tag in runs.FITS and valid(model),"Unknown training request")
    arm,number = tag.split("-")
    seed = int(number)
    rng,order = history.STREAMS[seed]
    stage = sha256((old.REPLAY+"/"+base["supplement"]+"/"+arm).encode()).hexdigest()
    return dict(old.EXPECTED,arm=arm,seed=seed,stage=stage,supplement=base["supplement"],
                pair_order=base["order"],alphabet=panel.t.vocab.ALPHABET.replace(" ",""),scripts=code,
                cudnn=91002,weight_sha256=history.WEIGHTS,rng_sha256=rng,order_sha256=order,model_sha256=model)


def positive(x):
    return type(x) is float and 0 < x < math.inf


def verify(want,config,fit,after):
    """The UTC stamp is taken after loading. The step counter is cumulative."""
    check(fit.keys() == {*want,*history.DETAILS,"timestamp","staging_seconds"}
          and config.keys() == fit.keys()-history.DETAILS and valid(fit["reader_sha256"])
          and fit["reader_sha256"] != fit["initial"]
          and all(dump(fit[k]) == dump(v) for d in (want,config) for k,v in d.items()),
          "Changed recipe or random streams")
    epochs = fit["recognition"]
    check(type(epochs) is list and len(epochs) == 6 and all(
        e.keys() == {"epoch","steps","loss","unweighted_ctc","seconds","words_per_second"}
        and type(e["epoch"]) is type(e["steps"]) is int and e["epoch"] == j and e["steps"] == j*448
        and all(positive(e[k]) for k in ("loss","unweighted_ctc","seconds","words_per_second"))
        and math.isclose(e["seconds"]*e["words_per_second"],86016)
        for j,e in enumerate(epochs,1)), "Lost training exposure")
    check(all(positive(fit[k]) for k in ("fit_seconds","total_seconds","staging_seconds",
          "peak_allocated_mib","peak_reserved_mib"))
          and fit["peak_allocated_mib"] <= fit["peak_reserved_mib"]
          and math.fsum(e["seconds"] for e in epochs) <= fit["fit_seconds"]
          and fit["total_seconds"] >= fit["staging_seconds"]+fit["fit_seconds"], "Invalid training cost")
    stamp = datetime.fromisoformat(fit["timestamp"])
    check(stamp.tzinfo == timezone.utc and stamp.timestamp()-fit["staging_seconds"] > after,
          "Overlapping or reversed fits")
    return stamp.timestamp()-fit["staging_seconds"]+fit["total_seconds"]


def receipt(root,tag,files,pin=None):
    """Each independent host record contains hashes in a fixed order."""
    loc,record = root/tag,root/(tag+".hashes")
    private(loc,True)
    private(record)
    check({p.name for p in loc.iterdir()} == set(files) and (pin is None or digest(record) == pin),
          "Unexpected file set or transfer receipt")
    for name in files:
        private(loc/name)
    hashes = {k:digest(loc/k) for k in files}
    check(record.read_bytes() == "".join(f"{v}  {k}\n" for k,v in hashes.items()).encode(),
          "Changed host artifact or order")
    return hashes


def pack_models(lab,supplement,pack):
    base,code = inputs(lab,supplement,pack)
    root = lab/"amount86"
    private(root,True)
    states,info,end = {},{},0
    for tag in runs.FITS:
        states[tag] = receipt(root,tag,runs.FILES)
        config,fit = (history.raw(root/tag/k) for k in ("config.json","training.json"))
        want = expected(tag,base,code,states[tag][runs.FILES[0]])
        end = verify(want,config,fit,end)
        info[tag] = fit
    check(len({v[runs.FILES[0]] for v in states.values()}) == 12
          and len({v["reader_sha256"] for v in info.values()}) == 12, "Repeated recognizer")
    return dict(base,states=states,schedule=list(runs.FITS)),info,end


def seal(lab,supplement,pack):
    path = lab/"amount86/models.lock"
    runs.old.fresh(path)
    models,_,_ = pack_models(lab,supplement,pack)
    with path.open("xb") as f:
        f.write(dump(models))
    pin = digest(path)
    for tag in runs.FITS:
        runs.verify(path,pin,tag,path.parent/tag)
    return pin


def parser():
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("--pack",required=True)
    cli.add_argument("--supplement",required=True)
    return cli


if __name__ == "__main__":
    os.umask(0o077)
    cli = parser()
    cli.add_argument("--preflight",action="store_true")
    args = cli.parse_args()
    if args.preflight:
        values,code = inputs(args.lab,args.supplement,args.pack)
        print(sha256(dump([values,code])).hexdigest())
    else:
        print(seal(args.lab,args.supplement,args.pack))
