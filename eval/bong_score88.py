"""Blind plan and workstation scoring for frozen Bongabdo margin transfer.

prepare LAB --crops SHA seals the geometry, observation method and contrasts.
score LAB --plan SHA --emitted SHA --decoded SHA authenticates the complete
new observations before opening any earlier readings or reference text.
Only aggregate statistics are written. No threshold or model is fitted.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
from unicodedata import decimal

from . import bong_observe88 as obs, bong_score76 as old, bong_distribution76 as distribution

check, read, digest, encode = old.check, old.read, obs.digest, obs.seal.encode
PROTOCOL = "07405375b5ab17ef82371c6eb8ea7ecc09442b908c738458b8df82859262bece"
SCORER = "12a5bd0a4a85a95c9411421c808ff597aa89d77ef72de13c93d919e53edbe77d"
INFLUENCE = "83ab7e3ddc43815280d97efbf897819fa9ba3953903dac6330e29e79067b3b71"
PREVIOUS = dict(emitted="54fbba6f745ca7e82a5c652f6a4d348b103879d1aa060cbfd0be5c197d230c63",
                decoded="a8e2f134e9441ddbc835f628d7c9b3c3011f31b730bc11704509233a93ead3ef",
                scores="5c21515544c3de660f5c1a86804deb3ce42fec70de116d05a95b734db8a6f9dd")
METHODS = ("base", "median", "learned")
PAIRS = (("learned", "base"), ("median", "base"), ("learned", "median"))
PRIMARY = "prior/learned minus prior/base"
ROWS = 2065


def pinned(path, sha):
    check(obs.base._sha(sha), "Expected an external SHA-256")
    return read(path, sha, restricted=True)


def key(crop):
    if crop["unsupported"]:
        check(crop["bucket"] is crop["slot"] is crop["raster_sha256"] is None, "Unsupported slot")
        return None
    return crop["bucket"], crop["slot"]


def aligned(current, archived, proposals, sizes):
    """Match occurrences, never array indices across differently batched observations."""
    seen, count = set(), 0
    result = {method: [] for method in (*METHODS, "archive")}
    for i, (now, before, boxes) in enumerate(zip(current, archived, proposals, strict=True)):
        check(i == now["index"] == before["index"] and now["routes"].keys() == set(METHODS),
              "Changed pages or treatments")
        rows = before["routes"]["learnt"]["crops"]
        prior = [dict(c, box=b, id=key(c)) for c,b in zip(rows, boxes, strict=True)]
        result["archive"].append(prior)
        for method in METHODS:
            crops = now["routes"][method]["crops"]
            check(len(crops) == len(boxes), "Lost detection")
            batch = [dict(c, id=key(c)) for c in crops]
            result[method].append(batch)
            seen.update(c["id"] for c in batch if c["id"] is not None)
        for a,b in zip(prior, result["base"][-1], strict=True):
            check(all(a[k] == b[k] for k in ("box","bucket","unsupported","raster_sha256")),
                  "Base differs from study 76 geometry or pixels")
        count += len(rows)
    check(seen == set(obs.base._slots(sizes)) and count == ROWS, "Unused readings or missing occurrences")
    return result


def plan(lab, crops_pin):
    from . import bong_crops88 as crops

    old.base.private(lab)
    read(old.base.ROOT/"finetune/hand_lines/MARGINS88.md", PROTOCOL)
    read(Path(old.__file__), SCORER)
    read(Path(distribution.__file__), INFLUENCE)
    obs.observer_bytes()
    seven = old.historical()
    check(crops.METHODS == METHODS, "Wrong transfer routes")
    folder = lab/"bong88"
    records, summary = crops.verify(folder, crops_pin)
    sizes = obs.counts(lab, summary["inputs"])
    before, summary76, _ = old.crops.verify(lab/"bong76", old.CROPS)
    boxes = json.loads(pinned(lab/"bong76-boxes.json", old.crops.BOXES))["predictions"]
    routes = aligned(records, before, boxes, sizes)
    alphabet, chars = old.palette(lab)
    meta = dict(protocol=PROTOCOL, scorer=SCORER, influence=INFLUENCE, source=digest(Path(__file__)),
                stage=digest(Path(crops.__file__)), verifier=digest(Path(obs.__file__)), observer=obs.OBSERVER,
                archive=PREVIOUS, inputs76=summary76["inputs"], crops76=old.CROPS, models=obs.LOCK,
                boxes=old.crops.BOXES, crops=crops_pin, inputs=summary["inputs"], alphabet=alphabet,
                schedule=list(obs.TAGS), modes=old.MODES, methods=list(METHODS), pairs=PAIRS,
                primary=PRIMARY, source_order=old.crops.data.ORDER, expected=seven.REFERENCE)
    return meta, (seven, routes, chars)


def prepare(lab, pin):
    folder = lab/"bong88"
    check(not any(os.path.lexists(folder/p) for p in ("emissions.lock","decoded.lock","both"))
          and (not os.path.lexists(folder/"emissions") or not any((folder/"emissions").iterdir())),
          "Plan must precede observation")
    data, _ = plan(lab, pin)
    return obs.save(folder/"plan.lock", encode(dict(data, created=datetime.now(timezone.utc).isoformat())))


def restore(folder, data, emitted, proof, sizes):
    record, rows = obs._readback(folder/"both", emitted, sizes, data["runs"])
    check(encode(dict(emissions=emitted, evidence=data, results={"both":record})) == proof,
          "Changed decoding or observations")
    return rows


def locked(lab, prepared, emitted, decoded):
    folder = lab/"bong88"
    raw = pinned(folder/"plan.lock", prepared)
    receipt = json.loads(raw)
    stamp = receipt["created"]
    created = datetime.fromisoformat(stamp)
    meta, objects = plan(lab, receipt["crops"])
    check(created.tzinfo == timezone.utc and created.isoformat() == stamp
          and encode(dict(meta, created=stamp)) == raw, "Changed study plan")
    proof = pinned(folder/"decoded.lock", decoded)
    data, _, sizes = obs._sealed(lab, meta["inputs"], emitted)
    for tag in obs.TAGS:
        run = data["runs"][tag]
        info = json.loads(pinned(folder/"emissions"/tag/"summary.json", run["summary"]))
        start = datetime.fromisoformat(info["start"])
        prep = math.fsum(run["times"][k] for k in obs.base.COSTS)
        check(start-timedelta(seconds=prep) > created, "Prior observation")
    rows = restore(folder, data, emitted, proof, sizes)

    # The new trace and its independent decoding receipt have now been authenticated.
    folder = lab/"bong76"
    previous = PREVIOUS["emitted"]
    history = json.loads(pinned(folder/"emissions.lock", previous))
    check(history["inputs"] == meta["inputs76"] and history["lock"] == meta["models"],
          "Archived input or recognition mismatch")
    old_sizes = old.obs.counts(lab, meta["inputs76"])
    old_proof = pinned(folder/"decoded.lock", PREVIOUS["decoded"])
    archived = restore(folder, history, previous, old_proof, old_sizes)
    scores = json.loads(pinned(lab/"scores/bong76.json", PREVIOUS["scores"]))["totals"]
    return objects, rows, archived, scores


def readings(rows, chars, mode):
    slots = {(x["bucket"],x["slot"]): x["raw"][old.MODES[mode]] for x in rows}
    slots[None] = None
    results = old.decode(rows, {k:k for k in slots}, chars, mode)
    for k, value in results.items():
        value["path"] = slots[k]
    return results


def digits(text):
    literal = "".join(c for c in text if c.isdecimal())
    return literal, tuple(map(decimal, literal))


def change(counter, a, b):
    x,u = digits(a)
    y,v = digits(b)
    counter.update(n=1, text=int(a != b), digits=int(x != y), script_only=int(x != y and u == v),
                   value=int(u != v), new_empty=int(bool(a.strip()) and not b.strip()),
                   recovered=int(bool(b.strip()) and not a.strip()))


def drift(left, right):
    pages, crops, counts = Counter(), Counter(), Counter()
    for (a, one, old_text), (b, two, new_text) in zip(left, right, strict=True):
        change(pages, old_text, new_text)
        x, y = any(c["unsupported"] for c in a), any(c["unsupported"] for c in b)
        counts.update(new_unsupported_pages=int(y and not x), recovered_support_pages=int(x and not y))
        for p,q in zip(a,b,strict=True):
            u,v = one[p["id"]], two[q["id"]]
            change(crops, u["hyp"], v["hyp"])
            counts.update(boxes=int(p["box"] != q["box"]), buckets=int(p["bucket"] != q["bucket"]),
                          new_unsupported=int(q["unsupported"] and not p["unsupported"]),
                          recovered_support=int(p["unsupported"] and not q["unsupported"]),
                          raw_path=int(u["path"] != v["path"]), markers=int(u["markers"] != v["markers"]))
    return dict(crops=dict(crops), pages=dict(pages), **counts)


def consistent(diff, effect, moved):
    groups = effect["groups"]
    return (diff["paired_ger_delta_95"][1] < 0 and diff["better"] > diff["worse"]
            and groups["fewer"] > groups["more"] and moved["pages"]["new_empty"] == 0
            and moved["new_unsupported_pages"] == 0)


def evaluate(seven, entries, routes, readers, map_fn, archive):
    pairs, pending, joined = {}, {}, {}
    for name, reader in readers.items():
        method = name.split("/")[1]
        pending[name], joined[name] = [], []
        for (_, writer, ref), items in zip(entries, routes[method], strict=True):
            hyp, stats = old.combine(seven.pages, items, reader)
            pairs[ref,hyp] = None
            pending[name].append((writer,(ref,hyp),stats))
            joined[name].append((items,reader,hyp))
    errors = dict(zip(pairs,map_fn(seven.pages.measure,pairs),strict=True))
    reports, totals = {}, {}
    for name, tasks in pending.items():
        reports[name] = []
        total = Counter()
        for writer, pair, stats in tasks:
            result = dict(errors[pair], **stats)
            reports[name].append((writer,result))
            total.update(result)
        check(total["crops"] == ROWS and all(total[k] == v for k,v in seven.REFERENCE.items()),
              "Incomplete references")
        for metric, unit in (("cer","cp"),("ger","g"),("wer","w")):
            total[metric] = round(100*total[unit+"_err"]/total[unit+"_ref"], 3)
        totals[name] = dict(total)
    changes, influence, movement = {}, {}, {}
    for mode in old.MODES:
        check(totals[mode+"/archive"] == archive[mode+"/learnt"], "Archived totals did not reproduce")
        for a,b in (*PAIRS, ("base","archive")):
            after, before = mode+"/"+a, mode+"/"+b
            key = after+" minus "+before
            movement[key] = drift(joined[before], joined[after])
            if b == "archive":
                continue
            left, right = reports[before], reports[after]
            changes[key] = seven.difference(left,right)
            effect = [(x["g_ref"], y["g_err"]-x["g_err"], y["crops"]-x["crops"], label)
                      for (label,x),(_,y) in zip(left,right,strict=True)]
            influence[key] = distribution.influence(effect)
    return dict(totals=totals, changes=changes, influence=influence, drift=movement, primary=PRIMARY,
                consistent=consistent(changes[PRIMARY],influence[PRIMARY],movement[PRIMARY]))


def score(lab, prepared, emitted, decoded, workers):
    check(type(workers) is int and 1 <= workers <= 8, "Expected one to eight workers")
    objects, rows, archived, previous = locked(lab, prepared, emitted, decoded)
    seven, routes, chars = objects
    entries = seven.pages.pages(old.crops.data.SOURCE)
    check(old.digest(old.packed([seven.pages.digest(p) for p,_,_ in entries])) == old.crops.data.ORDER
          and len({label for _,label,_ in entries}) == 49, "Incorrect references")
    readers = {}
    for mode in old.MODES:
        current = readings(rows, chars, mode)
        for method in METHODS:
            readers[mode+"/"+method] = current
        readers[mode+"/archive"] = readings(archived, chars, mode)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = evaluate(seven, entries, routes, readers, pool.map, previous)
    record = dict(plan=prepared, emitted=emitted, decoded=decoded, source=digest(Path(__file__)), **result)
    old.base.private(lab/"scores")
    return obs.save(lab/"scores/bong88.json", encode(record))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    first = sub.add_parser("prepare", allow_abbrev=False)
    first.add_argument("lab", type=Path)
    first.add_argument("--crops", required=True)
    last = sub.add_parser("score", allow_abbrev=False)
    last.add_argument("lab", type=Path)
    for pin in ("plan","emitted","decoded"):
        last.add_argument("--"+pin, required=True)
    last.add_argument("--workers", type=int, choices=range(1,9), default=8)
    args = cli.parse_args()
    if args.action == "prepare":
        print(prepare(args.lab, args.crops))
    else:
        print(score(args.lab, args.plan, args.emitted, args.decoded, args.workers))
