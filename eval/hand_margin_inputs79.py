"""Replay the six frozen detectors and export matched edge strips on training ranks only."""
import argparse
from io import BytesIO
from pathlib import Path
import os
import sys
import numpy as np

from finetune.hand_lines import margins79 as margins
from . import hand_select74 as detector

import cv2

base = detector.base
read, check, packed, digest = base.read, base.check, base.packed, base.digest
SELECTION = "f22390b5fbbe971b14952767cdc0f5e20bca3e04b3ecf2af538905b7f852041c"
PLAN = "3d203af6b1dd54552f7c7227bbf8d26adb248d73a474d1aa0372454bb1bdf7f1"
PINS = {"hand_select74.py":"5ec5f4631e5d95baf4df471e19d8b3754c888584493964ff54f4d1f2ce45d6d1",
        "margins79.py":"b8f4cd2bea09df33dbf27a25ad3e967b4845c9efb96e9d169b48ecb6bec4b956"}
SPLITS = {"fit":(61,127,334,6046,6019), "comparison":(41,61,80,1410,1405)}
FILES = ("strips.npy","deltas.npy")


def split(cues,records,part):
    lo,hi,npages,nboxes,nlinks = SPLITS[part]
    idx = [i for i,r in enumerate(records) if lo <= r["folder_group"] < hi]
    pages = [records[i] for i in idx]
    check(len(cues) == len(records) and len(pages) == npages and
          {r["folder_group"] for r in pages} == set(range(lo,hi)) and
          sum(len(r["boxes"]) for r in pages) == nboxes and
          sum(x is not None for r in pages for x in r["links"]) == nlinks, "Changed margin split")
    return np.ascontiguousarray(cues[idx]),pages


def stack():
    detector.train.recipe()
    check(cv2.__version__ == "5.1.0" and np.__version__ == "2.5.1" and sys.version.split()[0] == "3.12.3",
          "Changed CPU stack")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    read(Path(margins.__file__).with_name("MARGINS79.md"),PLAN)
    for module in (detector,margins):
        path = Path(module.__file__)
        read(path,PINS[path.name])


def detect(lab,pin,part):
    from . import hand_fit79 as data
    stack()
    base.private(lab)
    proof = detector.document(lab/"detector74/selection.lock",SELECTION)
    check(packed(proof["method"]) == packed(detector.intended()), "Changed voting code or model plan")
    plan = proof["selected"]
    check(plan["pool"] == "combined" and plan["decoder"] == "peaks" and plan["best"]["threshold"] == .36,
          "Changed detector")
    # Do not invoke selection. Only the already sealed final fit states are needed.
    arr,records = split(*data.verify(lab/"fit79",pin),part)
    dims = [(row["width"],row["height"]) for row in records]
    boxes,heat,_ = detector.infer(lab,proof,arr,dims)
    stage = dict(part=part, source=pin, selection=SELECTION, maps=heat, boxes=digest(packed(boxes)),
                 cues=digest(arr.tobytes()), detector=PINS, plan=PLAN, n=len(arr),
                 proposals=sum(map(len,boxes)), exporter=digest(read(Path(__file__))),
                 stage_sha256=digest(read(Path(data.__file__))))
    return stage,records,boxes


def assignments(record,boxes):
    return detector.geometry.match(record["boxes"],boxes,record["width"],record["height"])


def npy(array):
    buf = BytesIO()
    np.lib.format.write_array(buf,array,version=(1,0),allow_pickle=False)
    return buf.getvalue()


def training(lab,pin):
    from . import hand_fit79 as data
    stage,records,boxes = detect(lab,pin,"fit")
    images,labels,keys = [],[],[]
    for r,b in zip(records,boxes,strict=True):
        check(61 <= r["folder_group"] < 127,"Unexpected fit page")
        matches = assignments(r,b)
        gray = data.gray(lab/"fit79",r)
        for j,i in matches:
            images.append(margins.edges(gray,b[j]))
            labels.append(margins.residual(b[j],r["boxes"][i]))
        keys.append(matches)
    delta = np.asarray(labels,dtype="<f8")
    files = dict(zip(FILES,(npy(np.stack(images)),npy(delta)),strict=True))
    info = dict(stage, pairs=digest(packed(keys)), matched=len(delta), shapes=margins.SHAPE,
                median=np.median(delta,axis=0).tolist(), files={k:digest(v) for k,v in files.items()},
                attribution=base.LICENSE, changes="Matched proposal edge strips and normalized displacements")
    files["summary.json"] = packed(info)+b"\n"
    return files


def publish(lab,pin,replay):
    root = lab/"margin79"
    base.private(root)
    out = root/"train"
    base.local(out)
    if replay is None:
        check(not os.path.lexists(out),"Expected a fresh folder")
    else:
        base.private(out)
        read(out/"summary.json",replay,restricted=True)
    files = training(lab,pin)
    if replay is None:
        out.mkdir(mode=0o700)
        for k,v in files.items():
            with (out/k).open("xb") as stream:
                stream.write(v)
    check(set(files)=={p.name for p in out.iterdir()} and all(
          read(out/k,digest(v),restricted=True)==v for k,v in files.items()),"Different edge-training export")
    return digest(files["summary.json"])


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("lab",type=Path)
    parser.add_argument("--source",required=True)
    parser.add_argument("--replay")
    args = parser.parse_args()
    print(publish(args.lab,args.source,args.replay))
