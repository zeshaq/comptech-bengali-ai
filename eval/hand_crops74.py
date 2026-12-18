"""Workstation only. Predict on blind PNGs, then export anonymous line arrays under the 67 image runtime."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import PIL
from PIL import Image

if "BENCH74" in os.environ:
    sys.path.append(os.environ["BENCH74"])
import cv2
from . import hand_fit74 as fit, hand_layout67 as prior

base = fit.base
check,digest,packed,read = base.check,base.digest,base.packed,base.read
MANIFEST = "67c6ad9da67bd7e0bef681138b4080b4f01127fc05e191b85e8c50d40c6c1ef2"
SELECTION = "5ec5f4631e5d95baf4df471e19d8b3754c888584493964ff54f4d1f2ce45d6d1"
LAYOUT = "b8404587f821a9f29804b88ce0f1b00d146df1f995d5ec600eb3b9b525f4e3c2"
OBSERVER = "20875168bed2c83f2121e11224987a1983a4d3fb7c15f90b9a94f4fbd67e5dd9"
VERSION = "hand-rows74-blind-v1"


def source(root):
    base.private(root)
    directory = root/"hand-page67/inputs"
    base.private(directory)
    raw = read(directory/"manifest.jsonl",MANIFEST,restricted=True)
    rows = [json.loads(line) for line in raw.splitlines()]
    check(len(rows) == len({r["id"] for r in rows}) == 33 and
          {f.name for f in directory.iterdir()} == {"manifest.jsonl",*(r["img"] for r in rows)},
          "Changed page set")
    for r in rows:
        check(set(r) == {"id","img","image_sha256","width","height"} and
              r["id"] == r["image_sha256"] and r["img"] == r["id"]+".png", "Unexpected metadata")
        data = read(directory/r["img"],r["id"],restricted=True)
        with Image.open(BytesIO(data)) as pg:
            check(pg.size == (r["width"],r["height"]) and pg.mode == "L"
                  and pg.format == "PNG" and not pg.info, "Different page type")
            arr = np.asarray(pg)
        yield r["id"],arr


def recipe():
    read(Path(prior.__file__),LAYOUT)
    read(Path(__file__).with_name("hand_select74.py"),SELECTION)
    read(base.ROOT/"finetune/hand_lines/emit_rows74.py",OBSERVER)
    return dict(manifest=MANIFEST,source=digest(read(Path(__file__))),selector=SELECTION,
                resizing=LAYOUT, observer=OBSERVER)


def detect(root,pin,replay=None):
    # The detector module and its dependency on Torch are needed only here.
    from . import hand_select74 as select
    folder = root/"detector74"
    base.private(folder)
    original = select.document(folder/"comparison.json",pin)
    locked = select.verified(root,original["selected"])
    check(cv2.__version__ == fit.STACK["cv2"],"Changed image channel extractor")
    keys, features, dims = [],[],[]
    for key, gray in source(root):
        keys.append(key)
        features.append(fit.features(gray))
        dims.append(gray.shape[::-1])
    arr = np.stack(features)
    boxes, maps, _ = select.infer(root,locked,arr,dims)
    report = dict(recipe=recipe(), comparison=pin, selection=original["selected"], feature=digest(arr),
                  heatmaps=maps, predictions=[dict(id=k,boxes=b) for k,b in zip(keys,boxes,strict=True)])
    output = folder/"predictions.json"
    if replay is None:
        return select.train.dump(output,report)
    check(read(output,replay,restricted=True) == packed(report)+b"\n", "Detector replay mismatch")
    return replay


def layout(pool,img,boxes):
    annotations = []
    check(type(boxes) is list,"Missing detections")
    for j,box in enumerate(boxes):
        check(type(box) is list and len(box) == 4 and all(type(i) is int for i in box),"Invalid box")
        x,y,u,v = box
        check(0 <= x < u <= img.shape[1] and 0 <= y < v <= img.shape[0],"Off-page prediction")
        annotations.append(dict(box=box,quad=[[x,y],[u,y],[u,v],[x,v]],ordinal=j+1))
    return prior.direct(pool,img,annotations)


def seal_inputs(records, pool):
    arrays = prior.archive(records,pool)
    buckets = [dict(width=w,n=len(pool[w]),sha256=digest(arrays[f"images_{w}.npy"]))
               for w in sorted(pool) if pool[w]]
    n = sum(x["n"] for x in buckets)
    check(1 <= n <= 2500 and set(pool) <= set(prior.BUCKETS),"Unexpected bucket count")
    blob = packed(dict(version=VERSION,n=n,buckets=buckets))+b"\n"
    return {**arrays,"hashes.json":blob},digest(blob)


def build(root,pin):
    runtime = dict(python=sys.version.split()[0],cv2=cv2.__version__,pillow=PIL.__version__,numpy=np.__version__)
    check(runtime == prior.RUNTIME,"Use the 67 image stack")
    doc = json.loads(read(root/"detector74/predictions.json",pin,restricted=True))
    check(doc["recipe"] == recipe(),"Different observer or detector procedure")
    pool,records = defaultdict(dict),[]
    for (key,gray), output in zip(source(root), doc["predictions"], strict=True):
        check(output["id"] == key,"Reordered detector inputs")
        record = dict(id=key, routes=dict(learnt=layout(pool,gray,output["boxes"])))
        records.append(record)
    inputs, blind = seal_inputs(records,pool)
    links = packed(records)+b"\n"
    summary = dict(inputs=blind, detector=pin, recipe=recipe(), runtime=runtime, links=digest(links),
                   pages=len(records), occurrences=sum(len(d["routes"]["learnt"]["crops"]) for d in records),
                   unique=sum(map(len,pool.values())), attribution=base.LICENSE,
                   changes="Training diagnostics. Model rectangles, grayscale crops and padded line arrays.")
    return {**{"inputs/"+k:v for k,v in inputs.items()},"links.json":links,"crops.json":packed(summary)+b"\n"}


def verify(folder,pin):
    base.private(folder)
    base.private(folder/"inputs")
    summary = json.loads(read(folder/"crops.json",pin,restricted=True))
    check(summary["recipe"] == recipe() and summary["runtime"] == prior.RUNTIME, "Changed procedure")
    files = json.loads(read(folder/"inputs/hashes.json",summary["inputs"],restricted=True))
    expected = {"hashes.json"}
    for b in files["buckets"]:
        name = "images_"+str(b["width"])+".npy"
        read(folder/"inputs"/name,b["sha256"],restricted=True)
        expected.add(name)
    check({p.name for p in (folder/"inputs").iterdir()} == expected,"Unexpected content in blind folder")
    return json.loads(read(folder/"links.json",summary["links"],restricted=True)),summary


def stage(root,pin,replay=None):
    dest = root/"page74"
    base.local(dest)
    if replay is None:
        check(not dest.exists(),"Expected a fresh page stage")
    files = build(root,pin)
    if replay is not None:
        verify(dest,replay)
        check(all(read(dest/name,restricted=True) == raw for name,raw in files.items()),"Changed crop replay")
        return replay
    result = digest(files["crops.json"])
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)/"stage"
        stage.mkdir(mode=0o700)
        (stage/"inputs").mkdir(mode=0o700)
        for name,raw in files.items():
            with (stage/name).open("xb") as out:
                out.write(raw)
        verify(stage,result)
        check(not dest.exists() and not dest.is_symlink(),"Stage already present")
        stage.rename(dest)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("mode",choices=("detect","crop"))
    cli.add_argument("lab",type=Path)
    cli.add_argument("pin")
    cli.add_argument("--replay")
    args = cli.parse_args()
    print((detect if args.mode == "detect" else stage)(args.lab,args.pin,args.replay))
