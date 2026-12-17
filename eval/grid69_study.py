"""Check frozen readers, replay projective evidence, and score the printed table transfer panel."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

import grid62_stage as layout
import numeral_study as numbers
import retention_study as retain

grid, ev, batches = layout.grid, numbers.ev, numbers.batches
check, digest, read, checked = layout.require, layout.digest, layout.read, layout.checked
PANEL = "50bcd66aecbbf6f824cf3744d961babbb23f3dba5794eb6e2a05cdd999a66ce6"
BLIND = "cd26506cf5b6b0e5a2ae5f7e6790fc8dd3d440c19ea7a435d8d1f3c6b31a6597"
SUMMARY = "54c9422d045007e22e81c69f40c9dd5b34a56bedc4f748b0501d7beb3e8b8dab"
ORIGIN = "b8fcdaca9be178a2711ef927cb5d7223a5223d6f8350fc9652eaf8628c8858ec"
PREDICTIONS = "5ba8f5d4c4541b464ed0bca90c3d2eb770a0a099d45458dbb365f708ae246956"
PROTOCOL = "850af02e23861c43a817c50ab96a99b061cb60338775928d64fc5efeeb304cce"
ARMS = ("numbers42-homogeneous", "numbers42-mixed", "keep48-latin")
ORDER = ("syllable-27", *(f"{arm}-{s}" for i,s in enumerate(numbers.SEEDS) for arm in ARMS[i:]+ARMS[:i]))
FOLDER = "grid69"
FILES = ("summary.json", "predictions.jsonl")


def models(lab):
    """Recompute training fingerprints, including common cuts and Latin/control stream identity."""
    old = numbers.model_lock(lab)
    check(checked(lab/"numbers42/models.lock",retain.OLD) == ev.encode(old), "Original state drift")
    root = lab/"keep48"
    reports, selected = {}, {}
    reader = retain.reader
    for name in reader.TAGS[1:]:
        state = reader.verify(root/"models.lock", retain.LOCK, name, root/name)
        report = reports[name] = layout.parse(read(root/name/"training.json"))
        check(report["model_sha256"] == state and all(digest(read(retain.CODE/k)) == v
              for k,v in report["scripts"].items()), "Training source or checkpoint drift")
        if name.startswith("control-"):
            check(report["reader_sha256"] == old["models"]["numbers42-mixed-"+name.split("-")[1]]["reader"],
                  "Different mixed control")
    reader.validate(reports)
    for tag in ORDER:
        if tag.startswith("keep48-"):
            name = tag.removeprefix("keep48-")
            path = root/name
            cfg = read(path/"config.json")
            info = layout.parse(cfg)
            weights = read(path/"printed.safetensors")
            report = reports[name]
            _, hashes = numbers.checkpoint(weights,cfg,info)
            check(hashes["cuts"] == old["frozen_cuts"] and hashes["reader"] == report["reader_sha256"]
                  and all(report[k] == v for k,v in info.items()), "Changed Latin recognizer")
            selected[tag] = dict(reader=hashes["reader"], model_sha256=digest(weights), config_sha256=digest(cfg),
                                 training_sha256=digest(read(path/"training.json")),training_scripts=info["scripts"],
                                 stage=info["stage"])
        else:
            selected[tag] = old["models"][tag]
    check(len({m["reader"] for m in selected.values()}) == 10, "Repeated reader")
    return selected


def reference(lab):
    meta, records = layout.lock(lab/"grid62-observer",PANEL)
    previous = lab/"results/obs29-grid62"
    info = layout.parse(checked(previous/"summary.json",SUMMARY))
    check(info["input_sha256"] == meta["inputs_sha256"] == BLIND and info["predictions_sha256"] == PREDICTIONS
          and info["model_sha256"] == numbers.PARENT, "Changed original reading")
    rows = [layout.parse(x) for x in checked(previous/"observations.jsonl", ORIGIN).splitlines()]
    items = [{k:r[k] for k in grid.reader.IDENTITY} for r in rows]
    check(len(items) == 1357 and digest(b"".join(map(grid.encode,items))) == BLIND, "Original ordering mismatch")
    return records, items, rows


def plan(lab):
    checked(grid.ROOT/"results/GRID69-PROTOCOL.md",PROTOCOL)
    for name,h in retain.SOURCES.items():
        checked(retain.CODE/name,h)
    return dict(models=models(lab), order=ORDER, source=digest(read(Path(__file__))), protocol=PROTOCOL,
                panel=PANEL, input=BLIND, original=SUMMARY, projection=PREDICTIONS, cuts=retain.LOCK,
                numerals=retain.OLD, batch=32, scripts=retain.SOURCES)


def submission(folder, tag, settings, items, parent):
    run = folder/tag
    layout.private(run)
    check({p.name for p in run.iterdir()} == set(FILES), "Unexpected output")
    meta, raw = [read(run/name) for name in FILES]
    proof = {name:digest(content) for name,content in zip(FILES,(meta,raw),strict=True)}
    check(read(folder/(tag+".hashes")) == "".join(f"{value}  {key}\n" for key,value in proof.items()).encode(),
          "Transfer did not match")
    audit, _ = ev.align(items,raw)
    check(audit["complete"], "Malformed or missing observation")
    if tag == ORDER[0]:
        check(digest(raw) == PREDICTIONS, "Parent is not byte-identical")
    output = [layout.parse(r) for r in raw.splitlines()]
    check(all([w["box"] for w in r["words"]] == [w["box"] for w in base["words"]]
              for r,base in zip(output,parent,strict=True)), "Word boundaries changed")
    expected = dict(batches.SETTINGS, input_sha256=BLIND, predictions_sha256=digest(raw),
                    batch=32, n=len(items), regions=sum(len(r["words"]) for r in output), tag=tag,
                    **{k:settings[k] for k in ("training_scripts","model_sha256","stage")})
    start, gpu, stats = batches.validate(ev.parse(meta), expected)
    check(gpu == retain.reader.GPU and expected["regions"] == 4030, "Wrong GPU or region count")
    return start, dict(hashes=proof, timing=stats), output


def lift(records, parent, predictions):
    """Use the observed input ink extent only after every box matches the parent."""
    by_key = {r["id"]:(r["words"], p["extent"]) for r,p in zip(predictions,parent,strict=True)}
    result = []
    for record in records:
        readings = {}
        for method,route in record["routes"].items():
            lines = readings[method] = []
            for i,crop in enumerate(route["crops"]):
                words, extent = by_key[crop["id"]]
                check(crop["eligible"] and bool(extent) == bool(words), "Unexpected crop or extent")
                if not words:
                    continue
                projected = [dict(quad=grid.project(route,crop,w["box"]),text=w["text"]) for w in words]
                lines.append(dict(crop=i,quad=grid.project(route,crop,extent),
                                  words=projected,text=" ".join(w["text"] for w in words)))
        result.append(dict(record,lines=readings))
    return result


def verify(lab, pin):
    folder = lab/FOLDER
    layout.private(folder)
    raw = checked(folder/"models.lock",pin)
    cfg = plan(lab)
    check(grid.encode(cfg) == raw, "Changed model plan")
    records, items, parent = reference(lab)
    previous = None
    receipts,outputs = {},{}
    for tag in ORDER:
        start,receipt,rows = submission(folder,tag,cfg["models"][tag],items,parent)
        check(previous is None or start > previous, "Out-of-order readers")
        previous = start+timedelta(seconds=receipt["timing"]["seconds"])
        receipts[tag] = receipt
        outputs[tag] = rows
    return dict(lock=pin, receipts=receipts), records, parent, outputs


def score(lab, pin, frozen):
    import grid69_metrics as metrics

    proof,records,parent,outputs = verify(lab,pin)
    check(grid.encode(proof) == checked(lab/FOLDER/"runs.lock",frozen), "Unfrozen runs")
    runs = {tag:lift(records,parent,rows) for tag,rows in outputs.items()}
    return dict(**proof, frozen=frozen, metrics=digest(read(Path(metrics.__file__))), results=metrics.score(runs))


def write_once(path, obj):
    raw = grid.encode(obj)
    layout.write(path,raw)
    return digest(checked(path,digest(raw)))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","order","freeze","score"))
    cli.add_argument("lab",type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--frozen")
    args = cli.parse_args()
    lab = args.lab
    layout.private(lab)
    folder = lab/FOLDER
    if args.action == "prepare":
        reference(lab)
        cfg = plan(lab)
        folder.mkdir(mode=0o700)
        print(write_once(folder/"models.lock",cfg))
    elif args.action == "order":
        cfg = plan(lab)
        check(checked(folder/"models.lock",args.pin) == grid.encode(cfg), "Changed plan")
        for tag in ORDER:
            print(tag,cfg["models"][tag]["model_sha256"])
    elif args.action == "freeze":
        print(write_once(folder/"runs.lock",verify(lab,args.pin)[0]))
    else:
        print(json.dumps(score(lab,args.pin,args.frozen),sort_keys=True,allow_nan=False))
