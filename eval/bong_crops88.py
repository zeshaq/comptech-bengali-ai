"""Workstation only. Replay sealed study 76 proposals with three fixed margin rules.

stage(lab, replay=None) creates lab/bong88, or rebuilds it against a trusted
crops.json digest. verify(folder, pin) checks links and blind arrays without
Torch, models, source scans or readings. Only inputs/ is blind.

Run staging in the pinned CPU environment of study 79. The 76 image stack
runs in a separate local interpreter. For each verified scan an anonymous
pipe carries one grayscale plane to the CPU worker and returns only boxes.
No intermediate page files, reference parsing or detector calls.
"""
import argparse
from collections import defaultdict
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

if "BENCH74" in os.environ:
    sys.path.append(os.environ["BENCH74"])
from finetune.hand_lines import margins79 as margins
from . import bong_crops76 as old

data, layout, base = old.data, old.layout, old.base
check, digest, packed, read = old.check, old.digest, old.packed, old.read
METHODS = ("base", "median", "learned")
COUNT, ROWS, MAX_ROWS = 111, 2065, 6195
VERSION = "hand-rows74-blind-v1"
PREVIOUS = "4278a01992a85da42421423bd1ccc500c98eb7cef577467f1ba0b9057122931b"
BASE = "c9544a97415e60b64a90d9b69dc8e9f800edbddc88d8b155ce904523999fb6b0"
BOXES = "f05e3c53a83f4a2e6f2cddc1def21fd7ba28c176bf23105428c8f4a8739d8045"
LOCK = "d03217b3d525a43e01a4ce28ab8ac0cfd42042fa19d3818e7a002df0bacde754"
PLAN = "07405375b5ab17ef82371c6eb8ea7ecc09442b908c738458b8df82859262bece"
PINS = {
    "eval/bong_inputs76.py":"4587eb9842981a2c63fc3cffd90e5645b904f101a825ed8c545101870dadabb1",
    "eval/bong_crops76.py":"6d94f1d80d8895ff8d4501eb7604bf48fc75af6bbb8c25718a0369b1bd398d3b",
    "eval/bong_boxes76.py":old.PROCEDURE, "eval/hand_layout67.py":old.RESIZE,
    "eval/hand_margin_boxes79.py":"21f07f173b8671f107931c19c3109488cecbb25081d9c08ee0620324cfc4b9f4",
    "eval/hand_margin_train79.py":"02abc1339ba172cbf09ae62b9a31800919dcb663d66ba91e975adc16b2002092",
    "finetune/hand_lines/margins79.py":"b8f4cd2bea09df33dbf27a25ad3e967b4845c9efb96e9d169b48ecb6bec4b956",
    "finetune/hand_lines/edge79.py":"0faca735af9efcf4f7e43089e554232d0ab674837ebd4e62ba67e46a3c2d7111",
    "finetune/hand_lines/MARGINS88.md":PLAN,
}


def recipe():
    for path,pin in PINS.items():
        read(base.ROOT/path,pin)
    return dict(previous=PREVIOUS, boxes=BOXES, models=LOCK, source=old.INPUT, plan=PLAN,
                program=digest(read(Path(__file__))), scripts=PINS, image_stack=layout.RUNTIME,
                order=list(METHODS), pages=COUNT, attribution=data.LICENSE,
                changes="Study 76 lines and fixed study 79 margin corrections, grayscale, resizing and padding.")


def document(path,pin):
    check(type(pin) is str and re.fullmatch("[a-f0-9]{64}",pin),"Expected a trusted SHA-256")
    raw = read(path,pin,restricted=True)
    item = json.loads(raw)
    check(packed(item)+b"\n" == raw,"Noncanonical JSON")
    return item


def restore(lab, edge):
    """Use only sealed aggregate training receipts and model states. Never call seal() or data()."""
    train, root = edge.training, lab/"margin79"
    base.private(root)
    base.private(root/"train")
    lock = document(root/"models.lock",LOCK)
    info = document(root/"train/summary.json",edge.TRAIN)
    read(Path(edge.stage.__file__),edge.STAGE_CODE)
    check(edge.LOCK == LOCK and lock["train"] == edge.TRAIN and packed(info) == packed(lock["input"])
          and info["part"] == "fit" and info["source"] == edge.STAGE
          and info["stage_sha256"] == edge.STAGE_CODE and info["matched"] == 6038
          and train.recipe()["program"] == edge.BUILDER and len(info["median"]) == 4
          and np.isfinite(info["median"]).all(), "Different edge training receipt")
    models, fits = [], {}
    for seed in edge.head.SEEDS:
        model,fit = train.restore(root,edge.TRAIN,seed,lock["receipts"][str(seed)])
        models.append(model)
        fits[str(seed)] = fit
    check(len({v["final"] for v in fits.values()}) == 3 and packed(lock["fits"]) == packed(fits)
          and lock["receipts"].keys() == fits.keys(), "Different state, fit or seed")
    return models, info["median"], [v["final"] for v in fits.values()]


def projections(gray,boxes,models,bias,edge):
    """One 79 inference batch per page, including the unmodified order of every box."""
    height,width = gray.shape
    strips = [margins.edges(gray,b) for b in boxes]
    offsets = edge.predict(models,strips) if strips else np.empty((0,4),np.float64)
    routes, failures = {}, {}
    for method,deltas in zip(METHODS,([[0.]*4]*len(boxes),[bias]*len(boxes),offsets),strict=True):
        routes[method],failures[method] = edge.adjust(boxes,deltas,width,height)
    check(routes["base"] == boxes and not failures["base"], "Zero residual moved a line")
    return routes, failures, digest(offsets.tobytes())


def crop(pool,gray,box):
    margins.check_box(box,*gray.shape[::-1])
    x,y,u,v = box
    route = dict(inverse=[[1,0,0],[0,1,0]], crops=[])
    layout.occurrence(pool,route,dict(box_r=box),gray[y:v,x:u])
    return dict(box=box, **{k:route["crops"][0][k] for k in ("bucket","slot","unsupported","raster_sha256")})


def inventory(records,pool):
    arrays = layout.archive(records,pool)
    buckets = [dict(width=w,n=len(pool[w]),sha256=digest(arrays[f"images_{w}.npy"]))
               for w in sorted(pool) if pool[w]]
    n = sum(r["n"] for r in buckets)
    check(1 <= n <= MAX_ROWS and set(pool) <= set(layout.BUCKETS),"Unexpected image inventory")
    arrays["hashes.json"] = packed(dict(version=VERSION,n=n,buckets=buckets))+b"\n"
    return arrays


def slots(folder,pin):
    """Rehash every individual padded image and enforce the complete canonical blind format."""
    base.private(folder)
    doc = document(folder/"hashes.json",pin)
    check(doc.keys() == {"version","n","buckets"} and doc["version"] == VERSION
          and type(doc["n"]) is int and 1 <= doc["n"] <= MAX_ROWS, "Invalid blind header")
    result, files, last = {}, {"hashes.json"}, 0
    for b in doc["buckets"]:
        w,n = b["width"],b["n"]
        check(b.keys() == {"width","n","sha256"} and type(w) is type(n) is int and 0 < n <= doc["n"]
              and w in layout.BUCKETS and w > last, "Invalid bucket order or size")
        last = w
        name = f"images_{w}.npy"
        files.add(name)
        raw = read(folder/name,b["sha256"],restricted=True)
        images = np.load(BytesIO(raw),allow_pickle=False)
        check(images.dtype == np.uint8 and images.shape == (n,48,w) and images.flags.c_contiguous
              and raw == data._npy(images) and (images[:,:,:8] == 255).all()
              and (images[:,:,-8:] == 255).all(),"Wrong raster format or padding")
        keys = [digest(row.tobytes()) for row in images]
        check(keys == sorted(set(keys)), "Duplicate or unordered raster")
        result.update({(w,j):k for j,k in enumerate(keys)})
    check(len(result) == doc["n"] == len(set(result.values()))
          and {p.name for p in folder.iterdir()} == files,"Incomplete or unexpected blind files")
    return result


def validate_link(c,lookup):
    box = c["box"]
    check(type(box) is list and len(box) == 4 and all(type(x) is int for x in box),
          "Unknown proposal geometry")
    x,y,u,v = box
    check(x >= 0 and y >= 0, "Negative edge")
    _,bucket = layout.geometry(u-x,v-y)
    check(c["unsupported"] is (bucket is None) and c["bucket"] == bucket, "Changed support")
    if bucket is None:
        check(c["slot"] is c["raster_sha256"] is None, "Unsupported line assigned a slot")
        return None
    key = bucket,c["slot"]
    check(type(c["bucket"]) is type(c["slot"]) is int and key in lookup
          and lookup[key] == c["raster_sha256"], "Crop and raster disagree")
    return key


def signature(pages):
    """Entire ordered baseline with slot numbers removed, since the new union changes sorting."""
    return digest(packed([[{k:c[k] for k in ("box","bucket","unsupported","raster_sha256")}
                           for c in page] for page in pages]))


def history(lab):
    path = lab/"bong76"
    base.private(path)
    summary = document(path/"crops.json",PREVIOUS)
    records = document(path/"links.json",summary["links"])
    index = slots(path/"inputs",summary["inputs"])
    prior = document(lab/"bong76-boxes.json",BOXES)
    check(prior["source"] == old.PROCEDURE and prior["inputs"] == old.INPUT
          and len(records) == COUNT and len(index) == summary["unique"] == 3817,
          "Wrong proposal archive")
    pages = []
    for i,(r,boxes) in enumerate(zip(records,prior["predictions"],strict=True)):
        check(r["index"] == i, "Changed page order")
        crops = r["routes"]["learnt"]["crops"]
        page = [dict(c,box=b) for c,b in zip(crops,boxes,strict=True)]
        for c in page:
            validate_link(c,index)
        pages.append(page)
    check(signature(pages) == BASE,"Changed study 76 raster or proposal")
    return prior["predictions"]

def counts(records):
    summary = {}
    for method in METHODS:
        rows = [c for r in records for c in r["routes"][method]["crops"]]
        summary[method] = dict(uses=len(rows), unsupported=sum(c["unsupported"] for c in rows),
                               distinct=len({c["raster_sha256"] for c in rows if not c["unsupported"]}))
    return summary


def validate(records,index):
    check(type(records) is list and len(records) == COUNT,"Missing page")
    seen,baseline = set(),[]
    for i,r in enumerate(records):
        check(r.keys() == {"index","routes"} and type(r["index"]) is int and i == r["index"]
              and r["routes"].keys() == set(METHODS), "Changed page or route")
        r["routes"] = {k:r["routes"][k] for k in METHODS}
        original = r["routes"]["base"]["crops"]
        baseline.append(original)
        for route in r["routes"].values():
            check(route.keys() == {"crops"} and type(route["crops"]) is list
                  and len(route["crops"]) == len(original), "Changed line count")
            for c in route["crops"]:
                check(c.keys() == {"box","bucket","slot","unsupported","raster_sha256"},
                      "Unexpected crop metadata")
                key = validate_link(c,index)
                if key is not None:
                    seen.add(key)
    check(sum(map(len,baseline)) == ROWS and signature(baseline) == BASE and seen == index.keys(),
          "Incomplete coverage or mismatch with historical Base")


def verify(folder,pin):
    """Verify a trusted local stage, including raw row bindings. No Torch or model access."""
    folder = Path(folder)
    base.private(folder)
    summary = document(folder/"crops.json",pin)
    fixed = recipe()
    check(packed({k:summary[k] for k in fixed}) == packed(fixed)
          and summary.keys() == fixed.keys() | {"links","inputs","counts","distinct","fallbacks","residuals"}
          and summary["fallbacks"].keys() == set(METHODS) and summary["fallbacks"]["base"] == 0
          and all(type(v) is int and 0 <= v <= ROWS for v in summary["fallbacks"].values())
          and re.fullmatch("[a-f0-9]{64}",summary["residuals"]), "Different source or adjustments")
    records = document(folder/"links.json",summary["links"])
    index = slots(folder/"inputs",summary["inputs"])
    validate(records,index)
    check(packed(summary["counts"]) == packed(counts(records))
          and type(summary["distinct"]) is int and summary["distinct"] == len(index), "Changed totals")
    return records,summary


def save(path,raw):
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(),0o600)
        stream.write(raw)
    return digest(raw)


def image_job(lab,folder):
    """Child interpreter with the exact pinned Pillow, OpenCV and NumPy of study 76."""
    base.private(folder)
    recipe()
    cues,dimensions = data.verify(lab/"bong76-input",old.INPUT)
    boxes = document(lab/"bong76-boxes.json",BOXES)["predictions"]
    pool,records = defaultdict(dict),[]
    for (i,gray),size,proposal in zip(data.pages(data.SOURCE,gray=True),dimensions,boxes,strict=True):
        check(i == size["index"] == len(records) and gray.shape == (size["height"],size["width"])
              and np.array_equal(cues[i],data.fit.features(gray)), "Different page order or features")
        pixels = gray.tobytes()
        sys.stdout.buffer.write(pixels)
        sys.stdout.buffer.flush()
        message = json.loads(sys.stdin.buffer.readline())
        routes = message["boxes"]
        check(message["index"] == i and message["page"] == digest(pixels)
              and routes["base"] == proposal and routes.keys() == set(METHODS)
              and all(len(v) == len(proposal) for v in routes.values()),"Changed page binding")
        row = {m:dict(crops=[crop(pool,gray,b) for b in routes[m]]) for m in METHODS}
        records.append(dict(index=i,routes=row))
    arrays = inventory(records,pool)
    (folder/"inputs").mkdir(mode=0o700)
    for name,raw in arrays.items():
        save(folder/"inputs"/name,raw)
    save(folder/"links.json",packed(records)+b"\n")


def exchange(lab,folder,edge,models,bias):
    """Use a local pipe between two incompatible, pinned CPU image and tensor stacks."""
    from . import bong_boxes76 as source
    _,dims = source.load(lab/"bong76-input",old.INPUT)
    proposals = history(lab)
    bench = Path(os.environ["BENCH74"])
    check(bench == Path.home()/"comptech-document-reader/.benchmark-env/lib/python3.12/site-packages",
          "Expected the fixed image environment")
    exe = bench.parents[2]/"bin/python"
    command = [str(exe),"-B","-c",
               "from eval.bong_crops88 import image_job,Path,sys; image_job(*map(Path,sys.argv[1:]))",
               str(lab),str(folder)]
    env = dict(PYTHONPATH="/usr/lib/python3/dist-packages",CUDA_VISIBLE_DEVICES="",
               PYTHONNOUSERSITE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
               HOME=str(Path.home()))
    totals,blocks,geometry = dict.fromkeys(METHODS,0),[],[]
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=base.ROOT,env=env) as child:
        try:
            for i,((w,h),boxes) in enumerate(zip(dims,proposals,strict=True)):
                raw = child.stdout.read(w*h)
                check(len(raw) == w*h,"Image worker ended before completing a page")
                gray = np.frombuffer(raw,np.uint8).reshape(h,w)
                routes,failures,block = projections(gray,boxes,models,bias,edge)
                for m in METHODS:
                    totals[m] += failures[m]
                blocks.append(block)
                geometry.append(routes)
                child.stdin.write(packed(dict(index=i,page=digest(raw),boxes=routes))+b"\n")
                child.stdin.flush()
            child.stdin.close()
            check(not child.stdout.read(1) and child.wait() == 0, "Image worker failure")
        finally:
            if child.poll() is None:
                child.kill()
    return geometry,totals,digest(packed(blocks))


def build(lab,folder):
    from . import hand_margin_boxes79 as edge
    settings = recipe()
    models,bias,states = restore(lab,edge)
    geometry,fallbacks,residuals = exchange(lab,folder,edge,models,bias)
    check(states == [edge.training.state(m) for m in models] and settings == recipe()
          and not edge.torch.cuda.is_initialized(), "Changed model, program or device")
    read(lab/"margin79/models.lock",LOCK,restricted=True)
    raw = read(folder/"links.json",restricted=True)
    rows = json.loads(raw)
    check(geometry == [{m:[c["box"] for c in r["routes"][m]["crops"]] for m in METHODS} for r in rows],
          "Reordered proposals")
    blind = read(folder/"inputs/hashes.json",restricted=True)
    summary = dict(settings,inputs=digest(blind),links=digest(raw),counts=counts(rows),
                   distinct=json.loads(blind)["n"],fallbacks=fallbacks,residuals=residuals)
    result = save(folder/"crops.json",packed(summary)+b"\n")
    verify(folder,result)
    return result


def publish(lab,dest,replay):
    base.private(lab)
    base.private(dest.parent)
    base.local(dest)
    if replay is None:
        check(not os.path.lexists(dest),"Need a fresh output directory")
    else:
        verify(dest,replay)
    with TemporaryDirectory(dir=dest.parent) as work:
        folder = Path(work)/"stage"
        folder.mkdir(mode=0o700)
        result = build(lab,folder)
        if replay is not None:
            check(result == replay, "Non-reproducible crop receipt")
            for path in folder.rglob("*"):
                if path.is_file():
                    check(read(path,restricted=True) == read(dest/path.relative_to(folder),restricted=True),
                          "Non-reproducible stage bytes")
        else:
            check(not os.path.lexists(dest),"Output appeared during staging")
            folder.rename(dest)
    return result


def stage(lab,replay=None):
    lab = Path(lab).absolute()
    return publish(lab,lab/"bong88",replay)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("--replay")
    print(stage(**vars(cli.parse_args())))
