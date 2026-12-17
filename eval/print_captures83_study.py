"""Verify three private transfers, reconstruct positions and score the fixed JPEG contrasts."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

if __package__:
    from . import print_captures83 as panel, print_captures83_metrics as metrics
else:
    import print_captures83 as panel
    import print_captures83_metrics as metrics
import print_tracking_metrics as m
import spacing59_lock as lock

check, digest, dump = lock.require, lock.digest, lock.dump
SEEDS, MODES = lock.SEEDS, ("original", "robust", "line")
FILES = ("summary.json", *(k+".jsonl" for k in MODES))
HISTORY = "faef16a1cbd917ee3fa3a939a206499f357bbd499b77bef8ec2baf8199dfb487"
COUNT, BATCH = 7680, 32
HERE = Path(__file__).resolve().parent
CODE = HERE.parent/"finetune/printed_words"
private = panel.panel.private


def sources():
    names = ("print_captures83_study", "print_captures83", "print_captures83_metrics",
             "print_tracking_metrics", "print_tracking_geometry", "printed_evidence")
    check(all((HERE/(k+".py")).resolve() == Path(sys.modules[key].__file__).resolve()
              for k in names[1:] for key in (k,"eval."+k) if key in sys.modules),
          "Imported another evaluator")
    files = [*(HERE/(k+".py") for k in names), CODE/"read_captures83.py", CODE/"CAPTURES83.md"]
    return dict(panel.scripts(), **{p.name:digest(p) for p in files})


def source_pin():
    return sha256(dump(sources())).hexdigest()


def history(lab):
    """Verify the original reader, narrow extractor and archived boundary fit."""
    path = lab/"spacing59.lock"
    private(path)
    private(lab/"track52.lock")
    check(digest(path) == HISTORY and dump(lock.local(lab)) == path.read_bytes()
          and dump(lock.prior.local(lab)) == (lab/"track52.lock").read_bytes()
          and MODES == metrics.MODES and SEEDS == metrics.SEEDS == m.SEEDS
          and metrics.CAPTURES == panel.CAPTURES, "A study input changed")
    seal = json.loads(path.read_bytes())
    seal["sources"]["read_captures83.py"] = digest(CODE/"read_captures83.py")
    check(all(not (CODE/k).is_symlink() and digest(CODE/k) == v for k,v in seal["sources"].items()),
          "Unexpected observer source")
    return seal


def runtime(info, seal, seed, after, inputs):
    fixed = dict(seed=seed, lock=HISTORY, scripts=seal["sources"], gpu=seal["gpu"], inputs=inputs,
                 torch="2.8.0+cu128", cuda="12.8", benchmark=False, tf32=False, conv_tf32=True)
    check(type(info) is dict and info.keys() == {*fixed, "timestamp", "batch_seconds", "receipts",
          "peak_allocated_mib", "peak_reserved_mib", "gaps"}
          and all(dump(info[k]) == dump(v) for k,v in fixed.items()), "Unexpected runtime record")
    start = datetime.fromisoformat(info["timestamp"])
    times = info["batch_seconds"]
    memory = [info[k] for k in ("peak_allocated_mib","peak_reserved_mib")]
    check(start.tzinfo == timezone.utc and start.timestamp() > after and type(times) is list
          and len(times) == COUNT//BATCH and all(type(x) is float and 0 < x < math.inf for x in times+memory)
          and memory[0] <= memory[1] and type(info["gaps"]) is int and info["gaps"] > 0
          and type(info["receipts"]) is dict and info["receipts"].keys() == set(MODES),
          "Invalid timing, memory or incomplete observation")
    return start.timestamp()+math.fsum(times)


def read(path, receipt, items):
    raw = path.read_bytes()
    check(type(receipt) is dict and receipt.keys() == {"sha256","n","geometry","regions"}
          and receipt["sha256"] == sha256(raw).hexdigest()
          and type(receipt["n"]) is type(receipt["regions"]) is int and receipt["n"] == len(items) == COUNT
          and type(receipt["geometry"]) is str and re.fullmatch("[0-9a-f]{64}",receipt["geometry"]),
          "Unbound prediction row count or geometry")
    words = [m.decode(line,item) for line,item in zip(raw.splitlines(),items,strict=True)]
    check(sum(map(len,words)) == receipt["regions"], "Unaccounted predictions")
    return words


def verify_positions(folder, items, predictions, layouts):
    """Recompute field projections. Robust line logits remain available only as a digest."""
    signatures = {k:sha256() for k in MODES[:2]}
    gaps = cuts = 0
    for j,item in enumerate(items):
        pixels = m.ink.load_image(folder,item)
        original = m.ink.Line.observe(pixels)
        robust = m.robust_ink.RobustLine.observe(pixels)
        gaps += len(robust.gaps)
        for k,line in zip(MODES,(original,robust,robust),strict=True):
            positions = [[[int(v) for v in w["box"]] for w in predictions[k][s][j]] for s in SEEDS]
            boxes = positions[0]
            check(all(b == boxes for b in positions), "Reader-specific boundaries")
            if k == "line":
                cuts += len(m.partition(line,boxes))
            else:
                check(line.regions([False]*len(line.gaps)) == boxes, "Field changed or split")
                signatures[k].update(dump(dict(id=item["id"],extent=list(line.extent),gaps=[],boxes=boxes)))
    check(all(h.hexdigest() == layouts[k] for k,h in signatures.items()), "Different field projection")
    return dict(gaps=gaps, selected=cuts, geometry=layouts)


def verify(lab, items, inputs, host):
    seal = history(lab)
    check(len(set(host)) == len(host) == len(SEEDS) and len(items) == COUNT, "Incomplete roster")
    predictions = {k:{} for k in MODES}
    hardware, layouts = {}, {}
    train = json.loads((lab/"results/spacing59-varied/training.json").read_bytes())
    end = datetime.fromisoformat(train["timestamp"]).timestamp()+train["elapsed"]
    for seed,pin in zip(SEEDS,host,strict=True):
        folder = lab/"captures83/reads"/str(seed)
        record = folder.with_suffix(".hashes")
        private(folder,True)
        private(record)
        for k in FILES:
            private(folder/k)
        check({p.name for p in folder.iterdir()} == set(FILES) and digest(record) == pin
              and lock.record(folder,FILES) == record.read_bytes(), "Incomplete transfer")
        raw = (folder/"summary.json").read_bytes()
        doc = json.loads(raw)
        check(raw == dump(doc), "Noncanonical observer summary")
        end = runtime(doc,seal,seed,end,inputs)
        for mode,row in doc["receipts"].items():
            predictions[mode][seed] = read(folder/(mode+".jsonl"), row, items)
            check(layouts.setdefault(mode,row["geometry"]) == row["geometry"], "Different cuts across seeds")
        hardware[seed] = {k:v for k,v in doc.items() if k not in ("scripts","gpu")}
    proof = verify_positions(lab/"captures83-dev/inputs",items,predictions,layouts)
    check(all(v["gaps"] == proof["gaps"] for v in hardware.values()), "Candidate count mismatch")
    return predictions, hardware, proof


def score(lab, pack, host, source):
    check(source_pin() == source and not any((p/".git").exists() for p in (lab,*lab.resolve().parents)),
          "Use the sealed program and private lab")
    root = lab/"captures83-dev"
    groups = panel.load(root,pack)
    rows = sorted((record for group in groups.values() for record in group),key=lambda x:x[0])
    check([j for j,_,_ in rows] == list(range(COUNT)), "Unexpected blind order")
    inputs = digest(root/"inputs/manifest.jsonl")
    readings,runtime_records,proof = verify(lab,[item for _,_,item in rows],inputs,host)
    result = metrics.score([ref for _,ref,_ in rows],readings)
    check(source_pin() == source and digest(root/"summary.json") == pack
          and digest(root/"inputs/manifest.jsonl") == inputs, "Source or receipt drift")
    return dict(result, sources_sha256=sources(), source_pin=source, pack=pack, inputs=inputs, lock=HISTORY,
                host=dict(zip(SEEDS,host,strict=True)), runtime=runtime_records, positions=proof)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--pack", required=True)
    cli.add_argument("--host", nargs=3, required=True)
    cli.add_argument("--source", required=True)
    args = cli.parse_args()
    print(json.dumps(score(**vars(args)),allow_nan=False,sort_keys=True))
