"""Only approved offline evidence handlers. Issue bodies are never commands."""
import ast
from collections import Counter
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import time

from PIL import Image, ImageChops, ImageFilter, ImageStat
from eval import gcer, hybrid01
from . import document_catalogue as catalog, fleet, issue_batch, lab_job
from .worker_budget import save


def require(ok):
    if not ok:
        raise ValueError("Evidence failed validation")


def read(path):
    return json.loads(path.read_text())


def verified(path,pin):
    require(lab_job.digest(path)==pin)
    return read(path)


def classify(rows):
    require(len({r["id"] for r in rows})==len(rows))
    count=Counter(r["sha256"] for r in rows)
    groups=Counter(r["family"] for r in rows)
    return dict(files=len(rows), unique=len(count), copies=len(rows)-len(count),
                duplicate_groups=sum(n>1 for n in count.values()), groups=groups,
                pages=sum(r.get("pages",0) for r in rows),training=0,quarantine=len(rows),
                disposition=Counter(r["disposition"] for r in rows))


def intake(folder):
    receipt=verified(folder/"receipt.json","778d091deac52fce4c951553676af2c6f002bfc9f6fcac26daa527c79de04538")
    for f,pin in receipt["sha256"].items():
        require(lab_job.digest(folder/f)==pin)
    rows=hybrid01.source.load(folder/"pdfs.jsonl")
    sources=read(folder/"sources.json")
    require({s["family"] for s in sources}==set(catalog.SOURCES))
    counts=classify(rows)
    require((counts["files"],counts["unique"],counts["pages"],counts["copies"],
             counts["duplicate_groups"])==(2186,2165,88494,21,18))
    require(all(re.fullmatch("[a-f0-9]{64}",r[k]) for r in rows for k in ("id","sha256")))
    return rows, sources, counts


def queue_entries(rows):
    counts=Counter(r["sha256"] for r in rows)
    for r in rows:
        flags=[r["disposition"]]
        if counts[r["sha256"]]>1:
            flags.append("duplicate group")
        yield dict(id=r["id"],family=r["family"],sha256=r["sha256"],
                   disposition="quarantine",reasons=flags,training=False)


def remote(host,program):
    try:
        return json.loads(subprocess.check_output(
            ["ssh","-oBatchMode=yes","-oStrictHostKeyChecking=yes","-oConnectTimeout=8",
             "--",host,"python3","-I","-B","-"],input=program,text=True,
            stderr=subprocess.DEVNULL,timeout=45))
    except subprocess.SubprocessError as e:
        raise issue_batch.Transient from e


def audit(lab):
    _,sources,counts=intake(lab/"data01-20261226")
    folder=lab/"data02-private-20261226/run"
    layer=verified(folder/"receipt.json","d423f548f77e60812241076b47f750be9c0a29d8c5d45ee4f7f7b1dc874b0a90")
    require(lab_job.digest(folder/"layers.jsonl")==layer["layers"])
    pages=hybrid01.source.load(folder/"layers.jsonl")
    require(len(pages)==386 and not any(r["text_verified"] or r["geometry_verified"] for r in pages))
    folder=lab/"data03-prior-20261226"
    mapping=read(folder/"receipt.json")
    require(lab_job.digest(folder/"mapping.jsonl")==mapping["mapping_sha256"])
    require((mapping["review"],mapping["verified"],mapping["quarantine"])==(44,0,290))
    return dict(collections=[dict(family=r["family"],files=sum(r["files"].values()),
                 disposition=r["disposition"],rights=r["rights"]) for r in sources],
                pdfs=counts["files"], newly_cleared=0, layer_pages=len(pages),
                raw_bengali=sum(r["bengali"]>0 for r in pages),
                verified_text=0, mapping_review=44,mapping_quarantine=290)


def pairs(folder):
    # Require an explicit owner-reviewed registry. Never infer permission from a filename.
    registry=folder/"pairs.json"
    entries=read(registry) if registry.is_file() else []
    accepted=[]
    used=set()
    families=set()
    for row in entries:
        if not all(row.get(k) is True for k in ("permission","text_verified","aligned","prior_use_checked")):
            continue
        if row.get("split")!="calibration" or not all(row.get(k) for k in ("terms","provenance","family")):
            continue
        for key in ("original","capture"):
            name=row[key]
            require(re.fullmatch("[a-f0-9]{64}",name) and name not in used)
            require(lab_job.digest(folder/(name+".png"))==name)
            used.add(name)
        accepted.append(row)
        families.add(row["family"])
    return dict(cleared=len(accepted),families=len(families),pending=len(entries)-len(accepted),
                records=accepted)


def compare(clean,capture):
    require(clean.size==capture.size and clean.mode==capture.mode=="L")
    def ink(im):
        return sum(im.histogram()[:160])/(im.width*im.height)
    def mae(im):
        return ImageStat.Stat(ImageChops.difference(im,capture)).mean[0]
    scores=[(mae(clean.filter(ImageFilter.GaussianBlur(s))),s) for s in (0,.5,1,1.5,2)]
    best,sigma=min(scores)
    return dict(mae=mae(clean),ink_delta=ink(capture)-ink(clean),
                best_blur=sigma,residual=best)


def scanner(folder,fixture,host):
    rows=pairs(folder)["records"]
    receipt=read(fixture/"receipt.json")
    for f in ("clean","scan"):
        require(receipt[f]==lab_job.digest(fixture/(f+".png")))
    require(receipt["calibrated"] is False)
    with Image.open(fixture/"clean.png") as a, Image.open(fixture/"scan.png") as b:
        demo=compare(a,b)
        # Only generated monochrome fixture pixels go to the compute node.
        import zlib
        packed=[zlib.compress(im.tobytes()).hex() for im in (a,b)]
        result=remote(host,"import zlib,json\na,b=[zlib.decompress(bytes.fromhex(x)) for x in "+
                      repr(packed)+"]\nprint(json.dumps(sum(abs(x-y) for x,y in zip(a,b,strict=True))/len(a)))")
        require(abs(result-demo["mae"])<1e-8)
    values=[]
    for row in rows:
        with Image.open(folder/(row["original"]+".png")) as a, Image.open(folder/(row["capture"]+".png")) as b:
            values.append(compare(a,b))
    return dict(synthetic=demo, physical=values, calibrated=False,
                status="review" if len(values)>=20 else "needs authorized pairs")


def error_page(lines,readings):
    rt=hybrid01.rt
    counts=Counter(rt.page(lines,readings))
    a,b=[gcer.seg(gcer.norm(" ".join(seq))) for seq in (lines,readings)]
    hits,_=rt.matched(a,b)
    mask=[bool(gcer.conj_class(c)) for c in a]
    group="same" if len(lines)==len(readings) else ("fewer" if len(readings)<len(lines) else "more")
    counts.update(conjuncts=sum(mask), missed_conjuncts=sum(m and not h for m,h in zip(mask,hits)))
    counts[group+"_pages"]+=1
    counts[group+"_words"]+=counts["words"]
    counts[group+"_miss"]+=counts["words"]-counts["words_read"]
    return counts


def errors(lab):
    totals,jobs=hybrid01.archive(lab)
    results={}
    for key in ("muse","syllable-27"):
        counts=Counter()
        for lines,readers in jobs:
            counts.update(error_page(lines,readers[key]))
        require(all(counts[k]==n for k,n in totals[key].items()))
        require(counts["chars"]==103501 and len(jobs)==91)
        results[key]=counts
    require(results["muse"]["conjuncts"]==results["syllable-27"]["conjuncts"]>0)
    return results


def training_plan():
    folder=lab_job.ROOT/"finetune/ocr_adapter"
    values={}
    for name in ("train.py","adapter.py"):
        for node in ast.parse((folder/name).read_text()).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                key=node.targets[0].id
                if key in {"RANK","TRAIN_SHA","DEV_SHA","BATCH","LR","SEED","EPOCHS"}:
                    values[key]=ast.literal_eval(node.value)
    require(values["TRAIN_SHA"]!=values["DEV_SHA"])
    revision="89dff80b34cb7c70e914d75deb67d3ab414a3c02"
    require(revision in (lab_job.ROOT/"scripts/bench_ocr.py").read_text())
    paths=[folder/f for f in ("train.py","adapter.py","predict.py","prepare.py","score.py")]
    paths.extend(lab_job.ROOT/f for f in ("scripts/bench_ocr.py","eval/gcer.py","eval/hw_score.py","eval/score_ocr_lines.py"))
    return dict(parent="v1", revision=revision, scope="existing BPS adapter development rehearsal",
        launch=False, train=values["TRAIN_SHA"],dev=values["DEV_SHA"],rank=values["RANK"],
        batch=values["BATCH"],epochs=values["EPOCHS"],seed=values["SEED"],lr=values["LR"],
        source_digests={p.name:lab_job.digest(p) for p in paths},
        required=["study approval","verified rights and disjoint manifests","pinned environment",
                  "reserved GPU and memory measurement","separate development scoring"],
        evaluation=dict(control="frozen v1",adapter="last epoch",decode="matched greedy",
                        batch_size=8,metrics=["exact","GER","conjunct recall","paired interval"]))


def execute(n,root):
    cfg=read(root/"local.json")
    lab=Path(cfg["lab"])
    if n==36:
        sample=read(root/"fleet.json")
        if not 0<=time.time()-sample["at"]<300 or None in sample["nodes"]:
            raise issue_batch.Transient
        require(len(sample["nodes"])==2)
        return dict(gpus=sum(len(fleet.validate(v)["gpu"]) for v in sample["nodes"]),
                    reservation="unknown",nodes=2)
    if n==28:
        rows,_,counts=intake(lab/"data01-20261226")
        # Remote verification receives ordinal duplicate groups only, no document identifiers.
        ids={}
        redacted=[dict(id=i,sha256=ids.setdefault(r["sha256"],len(ids)),family=r["family"],
                       pages=r["pages"],disposition=r["disposition"]) for i,r in enumerate(rows)]
        src="from collections import Counter\nimport json\n"+inspect.getsource(require)+inspect.getsource(classify)
        check=remote(cfg["hosts"][0],src+"\nprint(json.dumps(classify("+repr(redacted)+")))")
        require(check==counts)
        save(root,"quarantine.jsonl","".join(json.dumps(v)+"\n" for v in queue_entries(rows)))
        return counts
    if n==29:
        return audit(lab)
    if n==40:
        return {k:v for k,v in pairs(root/"pairs").items() if k!="records"}
    if n==41:
        return scanner(root/"pairs",Path(cfg["fixture"]),cfg["hosts"][1])
    if n==43:
        return errors(lab)
    if n==45:
        return training_plan()
    raise ValueError("Unapproved issue")


def preflight(stage):
    """CPU-only pin and split checks. Never loads model weights or opens test data."""
    from . import bench_ocr as bench
    plan=training_plan()
    require(plan["revision"]==bench.MODELS["v1"].revision)
    groups={}
    for split,size in (("train",3044),("dev",401)):
        folder=stage/split
        require(lab_job.digest(folder/"manifest.jsonl")==plan[split])
        groups[split]=bench.load_records(folder)
        require(len(groups[split])==size)
        for row in groups[split]:
            require(row["ref"].strip() and int(row["writer"])%5!=0)
            require((int(row["writer"])%10==1)==(split=="dev"))
    for key in ("writer","id","image_sha256"):
        require({r[key] for r in groups["train"]}.isdisjoint(r[key] for r in groups["dev"]))
    plan.update(counts={k:len(v) for k,v in groups.items()},gpu_slots=1,
                memory_estimate=dict(historical_reserved_mib=6498,historical_allocated_mib=5391,
                    historical_seconds=140.68,historical_examples=3097,
                    source="results/OCR-ADAPTER-TRIALS.md#7d9ef81",current_verified=False),
                decision="stop pending owner approval and resource validation",
                weight_digest=bench.MODELS["v1"].digest,
                training_args=["--lab","/lab","--data","/data","--out","/out/run","--model","v1"],
                control_args=["--model","v1","--lab","/lab","--input","/dev-images",
                              "--out","/out/run","--batch-size","8"],
                adapter_args=["--adapter","/adapter","--model","v1","--lab","/lab",
                              "--input","/dev-images","--out","/out/run","--batch-size","8"])
    return plan


def prepare():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["preflight","intake","compare"])
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--capture",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    folder=args.out.resolve()
    require(not folder.is_relative_to(args.source.resolve()) and
            not any((x/".git").exists() for x in (folder,*folder.parents)))
    if args.action=="preflight":
        data=preflight(args.source)
    elif args.action=="intake":
        receipt=read(args.source/"receipt.json")
        path=args.source/"pdfs.jsonl"
        require(lab_job.digest(path)==receipt["sha256"]["pdfs.jsonl"])
        rows=hybrid01.source.load(path)
        data=classify(rows)
        require(data["files"]==receipt["pdfs"] and data["unique"]==receipt["distinct"])
    else:
        if not args.capture:
            p.error("Supply an approved, registered grayscale --capture")
        with Image.open(args.source) as a, Image.open(args.capture) as b:
            data=compare(a,b)
        data.update(calibrated=False, original=lab_job.digest(args.source),capture=lab_job.digest(args.capture))
    folder.mkdir(mode=0o700)
    if args.action=="intake":
        save(folder,"quarantine.jsonl","".join(json.dumps(v)+"\n" for v in queue_entries(rows)))
    lab_job.publish(folder,data)


if __name__=="__main__":
    prepare()
