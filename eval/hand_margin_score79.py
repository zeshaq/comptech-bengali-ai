"""Authenticate the margin run, bind all crop uses and score only the 1,405 linked training rows.

The plan and frozen model states precede all observations. Never access
training references until the entire observation and decode have been sealed.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from . import hand_margin_crops79 as crops, hand_margin_metrics79 as metrics
from . import hand_margin_observe79 as observe

check,read,packed,digest = crops.check,crops.read,crops.packed,crops.digest
CROPS = "bb6fde90a7b4fba441e3dafc006328d743af2b05e523352273da63bc49d028da"
BUNDLE = "70d21fce793282228c6b737cb89e701f60286ae6f0fe510fd5b0a5b3351eb4ce"
PINS = {
    "hand_margin_observe79.py":"820dc576e8d633e904c60ab909a20fffc1d02cbad241813ad8fd14a6bc59b563",
    "hand_margin_crops79.py":"cfc99cd59bc9c072582dc02aed96afe2ef1b5940339e90f748440739e484cabd",
    "hand_margin_metrics79.py":"803c4d65ee06396887fdf8a11968a5caf091e81055776f7ef5013fde47320007",
    "hand_metrics67.py":"8a14c4f1fc2c7767551e5c1e709f645debe8909addfcfd8bf662d4a8df9ce183",
    "hand_measure74.py":"e9283b61814c60470a8745671f182b8ec83a6b59d937f14d10dfad5dd549f094",
    "pilot_geometry.py":"2f530b22612e14827e2dcf9435b94c6de451188d42c1677ed01ea37a90a47de5",
    "line_pilot.py":"4edc96064b3868eda54b65cc5d14189bc49671412ea2b24a6eef39a64863b27a",
    "hw_score.py":"680e8644d76fbe2d647a87d3a7fd211c2234304bd9833950351bc1f6372cb506",
    "gcer.py":"f66f744e2987b738f0628bdec4e56ad9d571787872e162253626c025e039933e",
}


def vocabulary(lab):
    root=lab/"lines47"
    summary=json.loads(read(root/"summary.json",crops.base.SUMMARY47,restricted=True))
    vocab=json.loads(read(root/"vocabulary.json",summary["vocabulary_sha256"],restricted=True))
    chars=vocab["characters"]
    check(len(chars)==len(set(chars))==161 and all(len(c)==1 for c in chars),"Bad alphabet")
    return chars,summary


def references(lab,records):
    """Only selected fit slots unlock parsing a label. No lookup by text or recognized output."""
    want={tuple(link) for r in records for link in r["links"] if link is not None}
    check(len(records)==80 and {r["folder_group"] for r in records}==set(range(41,61)) and
          len(want)==sum(x is not None for r in records for x in r["links"])==1405,
          "Unexpected reference selection")
    chars,summary=vocabulary(lab)
    index=read(lab/"lines47/index.jsonl",summary["index_sha256"],restricted=True)
    source=read(lab/"verified-full/train/manifest.jsonl",summary["training_sha256"],restricted=True)
    return selected(source,index,want,chars)


def selected(source,index,want,chars):
    result={}
    for i,(raw,key) in enumerate(zip(source.splitlines(),index.splitlines(),strict=True)):
        item=json.loads(key)
        link=item["bucket"],item["slot"]
        if item["split"]!="fit" or link not in want:
            continue
        check(item["index"]==i and item["strict"] is False and link not in result,
              "Unexpected reference mapping")
        text=json.loads(raw)["ref"]
        check(type(text) is str and 1<=len(text)<=128 and set(text)<=set(chars),"Invalid training reference")
        result[link]=text
    check(result.keys()==want,"Incomplete reference set")
    return result


def authenticate(lab):
    root=lab/"margin79"
    for name,pin in PINS.items():
        read(Path(__file__).with_name(name),pin)
    read(root/"bundle.sha256",BUNDLE,restricted=True)
    read(root/"observer79/emit_rows79.py",observe.OBSERVER,restricted=True)
    check(observe.observer_bytes()==read(root/"observer79/emit_rows79.py",restricted=True),"Changed observer")
    sizes=observe.counts(lab,observe.INPUTS)
    check(sizes==observe.COUNTS,"Unexpected raster set")
    info=json.loads(read(root/"crops.json",CROPS,restricted=True))
    check(info["inputs"]==observe.INPUTS and info["boxes"]==crops.BOXES and info["models"]==crops.LOCK
          and info["program"]==PINS["hand_margin_crops79.py"] and info["source"]==crops.STAGE,
          "Unbound image stage")
    links=json.loads(read(root/"links.json",info["links"],restricted=True))
    records,boxes=crops.pages(lab)
    check(len(links)==len(records) and all(p["id"]==r["image_sha256"] and
          set(p["routes"])==set(metrics.METHODS) for p,r in zip(links,records,strict=True)),"Changed page order")
    _,summary=vocabulary(lab)
    return dict(models=crops.LOCK,boxes=crops.BOXES,inputs=observe.INPUTS,crops=CROPS,links=info["links"],
                source=crops.STAGE,script=digest(read(Path(__file__))),pins=PINS,alphabet=summary["vocabulary_sha256"],
                observer=observe.digest(Path(observe.__file__)),bundle=BUNDLE,decoder=observe.PRIOR_LOADER,
                recognizers=observe.LOCK,prior=observe.base.previous.PRIOR,method="beam_lm"),(records,boxes,links)


def aligned(links,boxes,traces,chars,sizes):
    slots={}
    for key,row in zip(observe.base._slots(sizes),traces,strict=True):
        check(key==(row["bucket"],row["slot"]),"Different slot order")
        ids,bad=observe.base.replay.order.logical(row["raw"]["beam_lm"])
        check(all(1<=v<=len(chars) for v in ids),"Bad decoded channel")
        slots[key]=dict(text="".join(chars[i-1] for i in ids),bucket=key[0],markers=bad)
    used=set()
    output={k:[] for k in boxes}
    for j,page in enumerate(links):
        for arm,uses in output.items():
            rows=[]
            for i,(box,crop) in enumerate(zip(boxes[arm][j],page["routes"][arm]["crops"],strict=True),1):
                natural,w=metrics.width(box)
                check(crop["ordinal"]==i and box==crop["box_r"]==crop["actual_box_r"] and
                      crop["natural"]==natural and crop["bucket"]==w and crop["unsupported"]==(w is None),
                      "Moved box or changed order")
                if w is None:
                    check(crop["slot"] is None,"Unsupported raster has an observation")
                    rows.append(dict(text="",bucket=None,markers=0))
                else:
                    key=(w,crop["slot"])
                    check(key in slots,"Missing raster")
                    used.add(key)
                    rows.append(slots[key])
            uses.append(rows)
    check(used==slots.keys(),"Unconsumed OCR observation")
    return output


def score(lab,plan,emitted,decoded):
    root=lab/"margin79"
    now,(records,boxes,links)=authenticate(lab)
    recipe=json.loads(read(root/"plan.lock",plan,restricted=True))
    start=datetime.fromisoformat(recipe["created"])
    check(start.tzinfo==timezone.utc and packed(recipe)==packed(dict(now,created=recipe["created"])),
          "Changed recipe or observations predate plan")
    proof=read(root/"decoded.lock",decoded,restricted=True)
    data,_,sizes=observe._sealed(lab,observe.INPUTS,emitted)
    info,rows=observe._readback(root/"both",emitted,sizes,data["runs"])
    check(proof==observe.seal.encode(dict(evidence=data,emissions=emitted,results={"both":info})),
          "Changed decoding or observation receipts")
    for k,entry in data["runs"].items():
        doc=observe.seal.document(root/"emissions"/k/"summary.json",entry["summary"])
        check(datetime.fromisoformat(doc["start"])>start,"Observation predates precommitment")
    readings=aligned(links,boxes,rows,vocabulary(lab)[0],sizes)
    refs=references(lab,records)
    result=metrics.score(records,boxes,refs,readings)
    return observe.save(lab/"scores/margin79.json",observe.seal.encode(
        dict(plan=plan,emitted=emitted,decoded=decoded,**result)))


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=cli.add_subparsers(dest="action",required=True)
    for op in ("plan","score"):
        arg=sub.add_parser(op)
        arg.add_argument("lab",type=Path)
        if op=="score":
            for key in ("plan","emitted","decoded"):
                arg.add_argument("--"+key,required=True)
    args=cli.parse_args()
    if args.action=="plan":
        record,_=authenticate(args.lab)
        print(observe.save(args.lab/"margin79/plan.lock",
              observe.seal.encode(dict(record,created=datetime.now(timezone.utc).isoformat()))))
    else:
        print(score(args.lab,args.plan,args.emitted,args.decoded))
