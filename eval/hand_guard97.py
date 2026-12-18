"""Geometry-only width guard and verified, two-step replay on the study 79 training subset."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np

from . import hand_margin_score79 as old

check, read, observe, metrics = old.check, old.read, old.observe, old.metrics
PLAN = "5f426ac8c5187960751e7067c46c4e383c6ea206ede8d048f575004b455bda79"
EMIT = "4964a72ac26b7a1138e967ef9cc82d238ebf226eb1daee507537fe78d8c62173"
DECODE = "de9fff2ab3abcfcfd10d035a6c55585026cd85d719624063a7009daa64d53cb8"
RESULT = "af8c60579407a9b3af87070898eb35eca3f7b0f0482d6736ad68542ee84f9be1"
SCORE = "075ba25637868dc80d2255002c3ef0a9340ff7aaf79a77fe603c18352f535564"
DOC = Path(__file__).resolve().parents[1]/"finetune/hand_lines/GUARD97.md"
BUCKETS = metrics.BUCKETS
ARMS = ("base", "learned", "guard")
FIELDS = ("ordinal", "box_r", "natural", "bucket", "slot", "raster_sha256")


def encoded(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def source_pin():
    paths = (Path(__file__), DOC, Path(old.__file__))
    check(observe.digest(paths[2]) == SCORE, "Different margin analysis")
    return sha256(encoded({p.name: observe.digest(p) for p in paths})).hexdigest()


def choose(base, learned):
    """An equal supported width admits the correction. An unsupported request keeps Base."""
    check(all(w is None or type(w) is int and w in BUCKETS for w in (base, learned)), "Invalid width")
    return "learned" if learned is not None and (base is None or learned <= base) else "base"


def workload(widths):
    counts = Counter(widths)
    check(not counts.keys()-{None, *BUCKETS}, "Invalid input width")
    strata = {}
    for w in BUCKETS:
        n = counts[w]
        batches = (n+31)//32
        strata[str(w)] = dict(n=n, batches=batches, tail=n%32, columns=n*w, frames=n*(w//4),
                              full_columns=batches*32*w)
    totals = {k: sum(r[k] for r in strata.values()) for k in ("n", "batches", "columns", "frames", "full_columns")}
    return dict(unsupported=counts[None], widths=strata, **totals)


def compare(widths, other):
    proof = {}
    for limit in BUCKETS:
        common = lost = gained = absent = baseline = current = added = removed = 0
        for a, b in zip(widths, other, strict=True):
            left, right = a is not None and a <= limit, b is not None and b <= limit
            if left and right:
                common += 1
                baseline += a
                current += b
            elif left:
                lost += 1
                removed += a
            elif right:
                gained += 1
                added += b
            else:
                absent += 1
        proof[str(limit)] = dict(common=common, lost=lost, gained=gained, neither=absent,
                                 common_before=baseline, common_after=current, added=added, removed=removed)
    return proof


def decisions(pages):
    """The rule has only two bucket inputs. Save the entire identity of the chosen crop."""
    schedule, parts = [], []
    widths = {a: [] for a in ARMS}
    for page in pages:
        current = []
        pair = [page["routes"][a]["crops"] for a in ARMS[:2]]
        for j, (a, b) in enumerate(zip(*pair, strict=True), 1):
            for crop in (a, b):
                check(crop["ordinal"] == j and (crop["natural"], crop["bucket"]) == metrics.width(crop["box_r"])
                      and crop["actual_box_r"] == crop["box_r"], "Changed order or geometry")
            route = choose(a["bucket"], b["bucket"])
            crop = a if route == "base" else b
            parts.append(encoded(dict(id=page["id"], route=route, **{k: crop[k] for k in FIELDS})))
            current.append(route)
            for name, item in zip(ARMS, (a, b, crop), strict=True):
                widths[name].append(item["bucket"])
        schedule.append(current)
    comparisons = {a: compare(widths["base"], widths[a]) for a in ARMS[1:]}
    guard = comparisons["guard"]
    check(all(r["lost"] == 0 and r["common_after"] <= r["common_before"] for r in guard.values()),
          "Invalid budget guard")
    report = dict(work={k: workload(v) for k, v in widths.items()}, compared_to_base=comparisons,
                  choices=dict(Counter(r for page in schedule for r in page)), n=len(parts), pages=len(pages))
    return schedule, b"".join(parts), report


def geometry(lab, plan):
    """Authenticate the existing ledger, then parse only rows in the approved 80-page archive."""
    root, source = lab/"margin79", lab/"fit79"
    for folder in (lab, root, source):
        old.crops.base.private(folder)
    for name, pin in {**old.PINS, **old.crops.PINS}.items():
        read(Path(__file__).with_name(name), pin)
    read(root/"models.lock", old.crops.LOCK, restricted=True)
    read(root/"bundle.sha256", old.BUNDLE, restricted=True)
    check(observe.observer_bytes() == read(root/"observer79/emit_rows79.py", observe.OBSERVER,
                                         restricted=True), "Changed observer")
    summary = json.loads(read(source/"summary.json", old.crops.STAGE, restricted=True))
    raw = read(source/"geometry.jsonl", summary["files"]["geometry.jsonl"], restricted=True)
    crops = json.loads(read(root/"crops.json", old.CROPS, restricted=True))
    proposals = json.loads(read(root/"proposals.json", old.crops.BOXES, restricted=True))
    check(plan["links"] == crops["links"] and plan["inputs"] == crops["inputs"] == observe.INPUTS
          and plan["models"] == crops["models"] == old.crops.LOCK and plan["source"] == old.crops.STAGE
          and plan["crops"] == old.CROPS and plan["boxes"] == old.crops.BOXES and plan["script"] == SCORE
          and plan["pins"] == old.PINS and plan["method"] == "beam_lm" and plan["recognizers"] == observe.LOCK,
          "Unexpected archive")
    links = json.loads(read(root/"links.json", plan["links"], restricted=True))
    ids = [p["id"] for p in links]
    check(len(set(ids)) == len(ids) == 80 and proposals["order"] == old.digest(old.packed(ids)),
          "Wrong page roster")
    keep = set(ids)
    records = []
    for line in raw.splitlines():
        match = re.search(rb'"image_sha256"\s*:\s*"([a-f0-9]{64})"', line)
        check(match is not None, "Malformed geometry ledger")
        if match[1].decode() in keep:
            records.append(json.loads(line))
    check([r["image_sha256"] for r in records] == ids and all(41 <= r["folder_group"] <= 60 for r in records),
          "Unexpected geometry subset")
    boxes = proposals["routes"]
    metrics.geometry._validate(records, boxes, full=True)
    return records, boxes, links


def archive(lab):
    root = lab/"margin79"
    plan = json.loads(read(root/"plan.lock", PLAN, restricted=True))
    start = datetime.fromisoformat(plan["created"])
    records, boxes, links = geometry(lab, plan)
    data, _, sizes = observe._sealed(lab, observe.INPUTS, EMIT)
    info, traces = observe._readback(root/"both", EMIT, sizes, data["runs"])
    check(start.tzinfo == timezone.utc and sizes == observe.COUNTS and
          read(root/"decoded.lock", DECODE, restricted=True) ==
          observe.seal.encode(dict(evidence=data, emissions=EMIT, results={"both": info})),
          "Unexpected decode record")
    for k, entry in data["runs"].items():
        record = observe.seal.document(root/"emissions"/k/"summary.json", entry["summary"])
        check(datetime.fromisoformat(record["start"]) > start, "Pre-plan observation")
    slots = {}
    for w in sizes:
        images = np.load(root/"inputs"/f"images_{w}.npy", allow_pickle=False, mmap_mode="r")
        for j, raster in enumerate(images):
            slots[w, j] = sha256(raster).hexdigest()
    for page in links:
        for name in metrics.METHODS:
            for crop in page["routes"][name]["crops"]:
                key = crop["bucket"], crop["slot"]
                check(key in slots and slots[key] == crop["raster_sha256"], "Different observation slot")
    schedule, raw, counts = decisions(links)
    check(counts["n"] == 1410, "Wrong number of detector proposals")
    readings = old.aligned(links, boxes, traces, old.vocabulary(lab)[0], sizes)
    return (records, boxes, readings, schedule), raw, counts


def select(arms, schedule):
    return [[arms[route][p][i] for i, route in enumerate(page)] for p, page in enumerate(schedule)]


def remap(arms, schedule):
    """Use the two correction slots of the frozen scorer. Restore explicit names on output."""
    return dict(base=arms["base"], median=arms["learned"], learned=select(arms, schedule), direct=arms["direct"])


def evaluate(lab, records, boxes, readings, schedule):
    archived = json.loads(read(lab/"scores/margin79.json", RESULT, restricted=True))
    refs = old.references(lab, records)
    recalculated = metrics.score(records, remap(boxes, schedule), refs, remap(readings, schedule))
    aliases = {"base": "base", "learned": "median", "guard": "learned"}
    routes = {k: recalculated["routes"][v] for k, v in aliases.items()}
    geom = recalculated["geometry"]
    geometry = {k: geom["routes"][v] for k, v in aliases.items()}
    contrasts = {"learned-base": "median-base", "guard-base": "learned-base", "guard-learned": "learned-median"}
    pairs = {k: recalculated["paired"][v] for k, v in contrasts.items()}
    fresh = {k: geom["comparisons"][v] for k, v in contrasts.items()}
    check(all(encoded(routes[k]) == encoded(archived["routes"][k]) and
              encoded(geometry[k]) == encoded(archived["geometry"]["routes"][k]) for k in ARMS[:2])
          and encoded(pairs["learned-base"]) == encoded(archived["paired"]["learned-base"])
          and encoded(fresh["learned-base"]) == encoded(archived["geometry"]["comparisons"]["learned-base"]),
          "Archival control changed")
    return dict(routes=routes, geometry=geometry, paired=pairs, fresh=fresh,
                bootstrap=recalculated["bootstrap"], primary=pairs["guard-base"]["lines"]["rates"]["ger"])


def gates(result, costs):
    intervals = result["primary"]
    width = costs["compared_to_base"]["guard"]
    flags = dict(primary=intervals["undefined_draws"] == 0 and intervals["interval_pp"][1] < 0,
                 support=all(not v["lost"] for v in width.values()),
                 columns=all(v["common_after"] <= v["common_before"] for v in width.values()))
    for threshold in ("iou50", "iou75"):
        flags[threshold] = (result["geometry"]["guard"][threshold]["tp"] >=
                            result["geometry"]["base"][threshold]["tp"])
    for cut, keys in (("lines", ("exact", "conj_ok", "digits_ok", "value_ok", "invented_digits")),
                      ("pages", ("exact", "g_err"))):
        original, guarded = [result["routes"][k][cut]["total"] for k in ("base", "guard")]
        for k in keys:
            flags[cut+"_"+k] = (guarded[k] <= original[k] if k in ("invented_digits", "g_err")
                                else guarded[k] >= original[k])
    return dict(flags, advance=all(flags.values()))


def run(lab, source, pin=None):
    root = lab/"guard97"
    out = lab/"scores/guard97.json"
    old.crops.base.private(lab/"scores")
    check(source_pin() == source and not os.path.lexists(out), "Wrong source or occupied output")
    state, raw, costs = archive(lab)
    document = encoded(dict(source=source, plan=PLAN, emissions=EMIT, decoded=DECODE,
                            decisions=sha256(raw).hexdigest(), costs=costs))
    check(source_pin() == source, "Changed source")
    if pin is None:
        root.mkdir(mode=0o700)
        observe.save(root/"choices.jsonl", raw)
        return observe.save(root/"summary.json", document)
    old.crops.base.private(root)
    check({p.name for p in root.iterdir()} == {"choices.jsonl", "summary.json"}
          and read(root/"summary.json", pin, restricted=True) == document
          and read(root/"choices.jsonl", restricted=True) == raw, "Different decisions")
    result = evaluate(lab, *state)
    check(source_pin() == source and read(root/"summary.json", pin, restricted=True) == document
          and read(root/"choices.jsonl", restricted=True) == raw, "Drift during scoring")
    return observe.save(out, encoded(dict(result, pin=pin, costs=costs, gates=gates(result, costs))))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--source", required=True)
    cli.add_argument("--pin")
    print(run(**vars(cli.parse_args())))
