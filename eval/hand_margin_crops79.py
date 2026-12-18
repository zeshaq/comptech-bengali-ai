"""Private study 79 crop inventory and blind image bundle. No training labels or predictions."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import PIL

from . import hand_fit79 as stage, hand_crops74 as old, hand_margin_geometry79 as geometry

base,prior = stage.base,old.prior
read,check,digest,packed = base.read,base.check,base.digest,base.packed
STAGE = "8a0c19a7127e310f587ec285f6039f4c07fe6e88616066ab62a00415a72b7e02"
BOXES = "173dd764ce9fd856380091f77df1b013146c26c3ce4d6c92cbe999cbf8240fd6"
LOCK = "d03217b3d525a43e01a4ce28ab8ac0cfd42042fa19d3818e7a002df0bacde754"
PINS = {"hand_crops74.py":"f9deca464ecc3612ab60e2d4e02fbcced9b9158756927a6a238d540088f54eb9",
        "hand_layout67.py":"b8404587f821a9f29804b88ce0f1b00d146df1f995d5ec600eb3b9b525f4e3c2",
        "hand_fit79.py":"c3001f54981b67906a855cb5249c278c3760bc9fed3a1b2ac3449c6b8a9f1557",
        "hand_margin_geometry79.py":"9bd13a53036be7e086778d79d1c9ec6ff5cfd8fc8f6e6817656bb088ae751987",
        "hand_margin_boxes79.py":"21f07f173b8671f107931c19c3109488cecbb25081d9c08ee0620324cfc4b9f4"}


def pages(lab):
    for name,pin in PINS.items():
        read(Path(__file__).with_name(name),pin)
    root=lab/"margin79"
    base.private(root)
    read(root/"models.lock",LOCK,restricted=True)
    proposals=json.loads(read(root/"proposals.json",BOXES,restricted=True))
    records=[r for r in stage.verify(lab/"fit79",STAGE)[1] if 41<=r["folder_group"]<=60]
    boxes=proposals["routes"]
    check(proposals["program"]==PINS["hand_margin_boxes79.py"] and
          proposals["order"]==digest(packed([r["image_sha256"] for r in records]))
          and proposals["models"]==LOCK and proposals["stage"]["source"]==STAGE and
          proposals["stage"]["boxes"]==digest(packed(boxes["base"])),"Unexpected proposal order")
    geometry._validate(records,boxes,full=True)
    return records,boxes


def inventory(records,pool):
    arrays=prior.archive(records,pool)
    buckets=[dict(width=w,n=len(pool[w]),sha256=digest(arrays[f"images_{w}.npy"]))
             for w in sorted(pool) if pool[w]]
    n=sum(x["n"] for x in buckets)
    check(1<=n<=6000 and set(pool)<=set(prior.BUCKETS),"Unexpected observer input size")
    arrays["hashes.json"]=packed(dict(version=old.VERSION,n=n,buckets=buckets))+b"\n"
    return arrays


def build(lab):
    runtime=dict(python=sys.version.split()[0],cv2=cv2.__version__,pillow=PIL.__version__,numpy=np.__version__)
    check(runtime==prior.RUNTIME,"Use the study 67 image stack")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    refs,boxes=pages(lab)
    records,pool=[],defaultdict(dict)
    for i,record in enumerate(refs):
        image=stage.gray(lab/"fit79",record)
        table={k:old.layout(pool,image,boxes[k][i]) for k in geometry.METHODS}
        records.append(dict(id=record["image_sha256"],routes=table))
    arrays=inventory(records,pool)
    links=packed(records)+b"\n"
    counts={}
    for k in geometry.METHODS:
        rows=[c for r in records for c in r["routes"][k]["crops"]]
        counts[k]=dict(uses=len(rows),unsupported=sum(c["unsupported"] for c in rows),
                       distinct=len({c["raster_sha256"] for c in rows if not c["unsupported"]}))
    summary=dict(attribution=base.LICENSE,changes="Crops from original grayscale pages and padded line arrays",
                 source=STAGE,models=LOCK,boxes=BOXES,order=geometry.METHODS,scripts=PINS,
                 runtime=runtime,program=digest(read(Path(__file__))),links=digest(links),counts=counts,
                 pages=len(refs),distinct=sum(map(len,pool.values())),inputs=digest(arrays["hashes.json"]))
    return {**{"inputs/"+k:v for k,v in arrays.items()},"links.json":links,"crops.json":packed(summary)+b"\n"}


def publish(lab,replay):
    root=lab/"margin79"
    base.private(root)
    if replay is None:
        check(all(not os.path.lexists(root/name) for name in ("inputs","links.json","crops.json")),
              "Fresh image inventory required")
    else:
        read(root/"crops.json",replay,restricted=True)
    files=build(lab)
    if replay is None:
        (root/"inputs").mkdir(mode=0o700)
        for k,v in files.items():
            with (root/k).open("xb") as stream:
                stream.write(v)
    base.private(root/"inputs")
    check({"inputs/"+p.name for p in (root/"inputs").iterdir()}=={k for k in files if k.startswith("inputs/")}
          and all(read(root/k,digest(v),restricted=True)==v for k,v in files.items()),
          "Changed blind input or linkage")
    return digest(files["crops.json"])


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("--replay")
    args=cli.parse_args()
    print(publish(args.lab,args.replay))
