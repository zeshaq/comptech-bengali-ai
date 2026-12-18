"""Decide whether each printed band needs review before looking up any study 78 labels.

The only image-side data read here are the anonymous input inventory and manifest.
All evidence remains private. No prediction or field is rewritten.
"""
import argparse
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
from unicodedata import normalize

if __package__:
    from . import print_spacing78_study as study
else:
    import print_spacing78_study as study

lock,metrics = study.lock,study.measures
check,digest,dump = lock.require,lock.digest,lock.dump
PROGRAM = "c3c5d55ed12596cc111ce1411c1ce6f918252265ed4f9e876c724f10099b8ad3"
PLAN = "d764c79e8c6591cbdfd7eef1a530299ec7d24b76018cf4ced942362a67126603"
ARM,SEED = "varied",1217
LIMIT = Decimal("0.99")
KEYS = tuple((a,s) for a in lock.METHODS for s in lock.SEEDS)
POLICIES = {
    "all":(),
    "single":((ARM,SEED),),
    "readers":tuple(k for k in KEYS if k[0]==ARM),
    "boundaries":tuple(k for k in KEYS if k[1]==SEED),
    "joint":KEYS,
}


def snapshot(words):
    """Only validated word lists enter. A high-scoring empty token fails. An empty list says blank."""
    signature = tuple((tuple(w["box"]),normalize("NFC",w["text"])) for w in words)
    check(all(type(w["score"]) in (Decimal,int) and metrics.m.ev.probability(w["score"]) for w in words),
          "Use validated decimal scores")
    high = all(text and w["score"] >= LIMIT for (_,text),w in zip(signature,words,strict=True))
    return signature,high


def decide(readings):
    check(set(readings)==set(KEYS),"Every head and reader is required")
    summary={k:snapshot(data) for k,data in readings.items()}
    original=summary[ARM,SEED][0]
    flags={k:all(summary[t][1] and summary[t][0]==original for t in members)
           for k,members in POLICIES.items()}
    check(flags["all"] and (not flags["joint"] or flags["readers"] and flags["boundaries"]) and
          (not (flags["readers"] or flags["boundaries"]) or flags["single"]),"Inconsistent pass sets")
    return flags


def compute(lab,models,host):
    check(study.source_pin()==PROGRAM and digest(Path(lock.__file__).with_name("REVIEW81.md"))==PLAN,
          "Changed scoring program or study plan")
    metrics.panel.private(lab/"spacing78",True)
    paths,pins,_,_ = study.verify(lab,models,host)
    folder=lab/"panel78-dev/inputs"
    items=metrics.ink.manifest(folder,lock.INPUT)
    check(len(items)==lock.COUNT,"Incomplete anonymous manifest")
    streams=metrics.files(paths,pins)
    decisions=[]
    for j,item in enumerate(items):
        readings={k:metrics.m.decode(streams[k[0]][k[1]][j],item) for k in KEYS}
        decisions.append(decide(readings))
    check(len(decisions)==lock.COUNT and study.source_pin()==PROGRAM,"Decision count or code drift")
    proof=dict(models=models,hosts=host,inputs=lock.INPUT,program=PROGRAM,plan=PLAN,
               source=digest(Path(__file__)),n=len(decisions),decisions=sha256(dump(decisions)).hexdigest())
    return proof,decisions,paths,pins


def seal(lab,models,host):
    target=lab/"spacing78/review81.lock"
    check(not os.path.lexists(target),"Use a fresh decision lock")
    proof,_,_,_=compute(lab,models,host)
    with target.open("xb") as f:
        f.write(dump(proof))
    return digest(target)


def verified(lab,pin):
    target=lab/"spacing78/review81.lock"
    check(not target.is_symlink() and digest(target)==pin,"Different decision lock")
    proof=json.loads(target.read_bytes())
    current,decisions,paths,pins=compute(lab,proof["models"],proof["hosts"])
    check(sha256(dump(current)).hexdigest()==pin,"Decision replay mismatch")
    return decisions,paths,pins


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("lab",type=Path)
    p.add_argument("--models",required=True)
    p.add_argument("--host",nargs=3,required=True)
    args=p.parse_args()
    print(seal(args.lab,args.models,args.host))
