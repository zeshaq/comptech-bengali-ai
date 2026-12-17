"""Rejoin every crop of each layout only after all three reading methods have been sealed.

Run prepare before any observation. Run freeze with the three execution
digests before scoring. Only score opens page references, on this workstation.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys

from . import bong_crops76 as crops, bong_observe76 as obs

base, pilot = crops.base, obs.base.pilot
check, digest, read, packed = base.check, base.digest, base.read, base.packed
CROPS = "4278a01992a85da42421423bd1ccc500c98eb7cef577467f1ba0b9057122931b"
BUNDLE = "50a58b9dc0cb48ffe1f3432b727135735818b4ed7bc58fef976e717c1c958f36"
HISTORY = "2e0bf769bfb29e6d0aff1c3c8b3428a415f29dcb3c17d5b14923be21d3fef6fd"
PRIOR_RESULTS = "244f7e518f17ccf7a767e88aefeb7d29269638874f95a708f4b3ae8ed5eb7060"
V1 = {"summary.json":"84af521680293abdbd632be7bbbbb80b885bb10165c19987222e8a245017e15e",
      "predictions.jsonl":"80879dd14c52502e54299c2297ed090086c8b0a4b0ea494054d6998359455878",
      "batches.jsonl":"ee988af57bd038e9c4ff184a0786ce6817a5292135c50c68bc379e07e01518b8"}
PINS = {"eval/bong_crops76.py":"6d94f1d80d8895ff8d4501eb7604bf48fc75af6bbb8c25718a0369b1bd398d3b",
        "eval/bong_observe76.py":"cfa624096555ea19a52e2f954d2654c0e3bc78199499bac1a1373c9cd9a95b2b",
        "eval/gcer.py":"f66f744e2987b738f0628bdec4e56ad9d571787872e162253626c025e039933e",
        "eval/score_ocr_lines.py":"aaca19fc5b22bbba1d938f10f6cb9f4d514b49f4da3123130f308622adfa2c10",
        "eval/bn_unused_score.py":"cd886e5bc84c818f198ee8b62991d12956c3e3dd2ff3d05aea0ba14f26b5839c",
        "scan-service/eval/bongabdo_seven.py":"34cff987627e7f1c1b935233b67e0ec702caafa0def93ad081ba69be602289f6",
        "scan-service/eval/bongabdo.py":crops.data.TRIAL,
        "scripts/bench_ocr.py":crops.STOCK,
        "finetune/ocr_adapter/score.py":"0ca7fb73a3a1c3032876e54522b3d67ddba09b1c880172fbd0d039ba538d9fc9",
        "finetune/hand_lines/BONG76.md":"95bc556d657c1172d6bd00edefc24222924df9ab03563033c093463043fa7ec2"}
MODES = {"prior":"beam_lm", "beam":"beam"}
LAYOUTS = crops.METHODS
EXTRA = ("unsupported", "pages_with_unsupported", "pages_with_empty_crop", "pages_without_detections", "markers")
PRIMARY = "prior/learnt minus prior/v5"


def historical():
    """Restore the historical benchmark's script search path immediately after import."""
    for name,pin in PINS.items():
        read(base.ROOT/name, pin)
    paths = list(sys.path)
    try:
        sys.path.insert(0, str(base.ROOT/"scan-service/eval"))
        import bongabdo_seven as seven
    finally:
        sys.path[:] = paths
    for module in (seven, seven.pages, seven.study, seven.bench, seven.pages.gcer,
                   sys.modules[seven.pages.paired_interval.__module__], sys.modules[seven.load_run.__module__]):
        name = str(Path(module.__file__).resolve().relative_to(base.ROOT))
        check(name in PINS, "Unrecognized previous scorer")
    return seven


def stock_run(seven, folder, pins, manifest, lock, after, *, old=False):
    # Original private run has a 0700 parent, with legacy 0644 files.
    base.private(folder)
    check({p.name for p in folder.iterdir()} == set(V1) == set(pins), "Unexpected stock run inventory")
    for name,sha in pins.items():
        read(folder/name, sha, restricted=not old)
    info, rows = seven.load_run(folder, manifest)
    seven.study.check_arm("v1", info, lock, after)
    seven.check_experiment(info, rows, seven.read_rows(folder/"batches.jsonl"))
    fields = {"id","img","image_sha256","engine","revision","raw_hyp","hyp","tokens","truncated","prompt_tokens"}
    warm = info["warmup"]
    check(0 < warm["generate_seconds"] <= warm["seconds"] < math.inf
          and all(r.keys() == fields and type(r["hyp"]) is str for r in rows), "Unexpected prediction or warmup")
    return {k:info[k] for k in seven.RUNTIME}, {r["id"]:r for r in rows}


def palette(lab):
    root = lab/"lines47"
    summary = json.loads(read(root/"summary.json", pilot.SUMMARY, restricted=True))
    sha = summary["vocabulary_sha256"]
    chars = json.loads(read(root/"vocabulary.json", sha, restricted=True))["characters"]
    check(len(chars) == len(set(chars)) == 161, "Incorrect character inventory")
    return sha, chars


def links(records, manifest, order, added, sizes):
    by_id = {}
    positions = set()
    for page, old in zip(records, order, strict=True):
        check(page["routes"].keys() == set(LAYOUTS), "Different layouts")
        for name in LAYOUTS:
            items = page["routes"][name]["crops"]
            if name != "learnt":
                check([c["id"] for c in items] == old[name], "Changed historical layout")
            for item in items:
                key, w, slot = item["id"], item["bucket"], item["slot"]
                check(type(item["unsupported"]) is bool, "Invalid width flag")
                if item["unsupported"]:
                    check(w is None and slot is None and item["raster_sha256"] is None, "Unsupported slot")
                    target = None
                else:
                    check(type(w) is type(slot) is int and w in sizes and 0 <= slot < sizes[w], "Invalid slot")
                    target = (w,slot)
                    positions.add(target)
                check(by_id.setdefault(key, target) == target, "Inconsistent repeated crop")
    check(len(by_id) == len(manifest)+len(added) and set(by_id) == {r["id"] for r in (*manifest,*added)}
          and positions == set(obs.base._slots(sizes)), "Unused or missing observation")
    return by_id


def plan(lab):
    base.private(lab)
    seven = historical()
    folder = lab/"bong76"
    read(folder/"bundle.sha256", BUNDLE, restricted=True)
    records, summary, added = crops.verify(folder, CROPS)
    manifest, order = seven.inputs(lab/"bongabdo/pages")
    check(seven.bench.load_records(folder/"stock") == added, "Changed blind PNGs")
    sizes = obs.counts(lab, summary["inputs"])
    table = links(records, manifest, order, added, sizes)
    lock = json.loads(read(lab/"bong28/lock.json", HISTORY, restricted=True))
    old_scores = json.loads(read(lab/"scores/bong28.json", PRIOR_RESULTS, restricted=True))
    check(old_scores["lock_sha256"] == HISTORY and lock["manifest_sha256"] == crops.MANIFEST
          and lock["order_sha256"] == crops.ORDER, "Historical binding")
    previous, stock = stock_run(seven, lab/"results/bong28/v1", V1, manifest, lock,
                                datetime.fromisoformat(lock["created"]), old=True)
    check(previous == old_scores["runs"]["v1"], "Historical stock summary")
    alphabet, chars = palette(lab)
    evidence = dict(source=digest(read(Path(__file__))), pins=PINS, crops=CROPS, bundle=BUNDLE,
                    stock=summary["stock"], inputs=summary["inputs"], alphabet=alphabet, history=HISTORY,
                    included=V1, baseline=PRIOR_RESULTS, models=obs.LOCK, gpu=lock["gpu_uuid"], primary=PRIMARY,
                    modes=MODES, methods=list(LAYOUTS), source_order=crops.data.ORDER, counts=summary["totals"])
    return evidence, (seven, records, table, lock, stock, added, old_scores, chars)


def new_files(folder, sha):
    raw = read(folder/"stock.hashes", sha, restricted=True)
    pins = {name:digest(read(folder/"v1"/name, restricted=True)) for name in V1}
    check(raw == "".join(f"{v}  {k}\n" for k,v in pins.items()).encode(), "Stock transfer digest mismatch")
    return pins


def decode(rows, table, chars, mode):
    per_slot = {}
    for row in rows:
        raw = row["raw"][MODES[mode]]
        ids, markers = obs.base.replay.order.logical(raw)
        slot = row["bucket"],row["slot"]
        check(all(1 <= i <= len(chars) for i in ids) and slot not in per_slot, "Invalid logical reading")
        per_slot[slot] = dict(hyp="".join(chars[i-1] for i in ids), truncated=False, markers=markers)
    check(set(per_slot) == set(table.values())-{None}, "Missing or unused decoder slot")
    blank = dict(hyp="", truncated=False, markers=0)
    return {k:blank if v is None else per_slot[v] for k,v in table.items()}


def predictions(lab, prepared, emissions, decoded, stock_pin, *, recheck):
    evidence, objects = plan(lab)
    seven, records, table, lock, stock, added, old_scores, chars = objects
    folder = lab/"bong76"
    receipt = json.loads(read(folder/"plan.lock", prepared, restricted=True))
    created = datetime.fromisoformat(receipt["created"])
    check(created.tzinfo == timezone.utc and packed(receipt) == packed(dict(evidence, created=receipt["created"])),
          "Changed observation plan")
    pins = new_files(folder, stock_pin)
    times, current = stock_run(seven, folder/"v1", pins, added, lock, created)
    check(stock.keys().isdisjoint(current) and stock.keys() | current.keys() == table.keys(),
          "Wrong stock keys")
    verified = read(folder/"decoded.lock", decoded, restricted=True)
    # Freeze replays all observers. Scoring can reload that exact sealed receipt and its pinned raw paths.
    if recheck:
        result = obs.reviewed(lab, evidence["inputs"], emissions)
        check(verified == obs.seal.encode(result), "Decode seal mismatch")
    else:
        result = json.loads(verified)
    check(result["emissions"] == emissions and result["evidence"]["inputs"] == evidence["inputs"],
          "Observation seal mismatch")
    for tag in obs.TAGS:
        row = result["evidence"]["runs"][tag]
        info = json.loads(read(folder/"emissions"/tag/"summary.json", row["summary"], restricted=True))
        check(datetime.fromisoformat(info["start"]) > created, "Stale inference")
    traces = read(folder/"both/traces.jsonl", result["results"]["both"]["traces"], restricted=True)
    rows = list(map(json.loads, traces.splitlines()))
    readers = {m:decode(rows,table,chars,m) for m in MODES}
    readers["v1"] = {**stock, **current}
    receipt = dict(prepared=prepared, emissions=emissions, decoded=decoded, stock=stock_pin, files=pins, times=times)
    return receipt, (seven, records, readers, old_scores)


def combine(pages, items, readings):
    keys = [c["id"] for c in items]
    text, counts = pages.combine(keys, readings)
    # Match stock's definition of an empty reply also for all-whitespace CTC paths.
    # The page text itself was joined and normalized exactly once by the historical scorer.
    counts["empty_crops"] = sum(not readings[k]["hyp"].strip() for k in keys)
    counts.update(unsupported=sum(c["unsupported"] for c in items),
                  pages_with_unsupported=int(any(c["unsupported"] for c in items)),
                  pages_with_empty_crop=int(counts["empty_crops"] > 0),
                  pages_without_detections=int(not items), markers=sum(readings[k].get("markers",0) for k in keys))
    return text, counts


def evaluate(seven, entries, records, readers, map_fn, expected):
    unique, pending = {}, {}
    for model, values in readers.items():
        for method in LAYOUTS:
            tasks = pending[model+"/"+method] = []
            for (_,writer,ref), record in zip(entries, records, strict=True):
                group = record["routes"][method]["crops"]
                hyp, stats = combine(seven.pages, group, values)
                pair = ref,hyp
                unique[pair] = None
                tasks.append((writer,pair,stats))
    measures = dict(zip(unique, map_fn(seven.pages.measure, unique), strict=True))
    reports, totals = {}, {}
    for name, tasks in pending.items():
        report = reports[name] = []
        total = Counter()
        for writer, pair, stats in tasks:
            result = measures[pair].copy()
            result.update(stats)
            report.append((writer,result))
            total.update(result)
        check(all(total[k] == v for k,v in expected.items()), "Incomplete reference counts")
        for kind,unit in zip(("cer","ger","wer"), ("cp","g","w"), strict=True):
            total[kind] = round(100*total[unit+"_err"]/total[unit+"_ref"], 3)
        totals[name] = dict(total)
    pairs = []
    for model in readers:
        pairs.extend((model+"/"+a,model+"/"+b) for a,b in (("learnt","v5"),("learnt","v3"),("v5","v3")))
    for method in LAYOUTS:
        pairs.extend((a+"/"+method,b+"/"+method) for a,b in (("prior","beam"),("prior","v1")))
    changes = {a+" minus "+b:seven.difference(reports[b],reports[a]) for a,b in pairs}
    return dict(totals=totals, changes=changes, primary=changes[PRIMARY])


def score(lab, frozen, workers):
    check(1 <= workers <= 8, "Invalid worker count")
    raw = read(lab/"bong76/readings.lock", frozen, restricted=True)
    proof = json.loads(raw)
    rebuilt, (seven, records, readers, prior) = predictions(
        lab, proof["prepared"], proof["emissions"], proof["decoded"], proof["stock"], recheck=False)
    check(obs.seal.encode(rebuilt) == raw, "Readings were changed")
    entries = seven.pages.pages(crops.data.SOURCE)
    check(digest(packed([seven.pages.digest(p) for p,_,_ in entries])) == crops.data.ORDER,
          "Image and reference order mismatch")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = evaluate(seven, entries, records, readers, pool.map, seven.REFERENCE)
    for name in LAYOUTS[:2]:
        now = result["totals"]["v1/"+name]
        check({k:v for k,v in now.items() if k not in EXTRA} == prior["pages"]["v1"][name],
              "Unreproduced stock baseline")
    check(result["changes"]["v1/v5 minus v1/v3"] == prior["v5_minus_v3"]["v1"], "Different bootstrap")
    return obs.save(lab/"scores/bong76.json", obs.seal.encode(dict(frozen=frozen, **result)))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    for op in ("prepare","freeze","score"):
        p = sub.add_parser(op)
        p.add_argument("lab", type=Path)
        if op == "freeze":
            for pin in ("prepared","emissions","decoded","stock"):
                p.add_argument("--"+pin, required=True)
        elif op == "score":
            p.add_argument("--frozen", required=True)
            p.add_argument("--workers", type=int, default=6, choices=range(1,9))
    a = cli.parse_args()
    if a.action == "prepare":
        payload, _ = plan(a.lab)
        print(obs.save(a.lab/"bong76/plan.lock", obs.seal.encode(dict(payload,
                       created=datetime.now(timezone.utc).isoformat()))))
    elif a.action == "freeze":
        sealed, _ = predictions(a.lab, a.prepared, a.emissions, a.decoded, a.stock, recheck=True)
        print(obs.save(a.lab/"bong76/readings.lock", obs.seal.encode(sealed)))
    else:
        print(score(a.lab, a.frozen, a.workers))
