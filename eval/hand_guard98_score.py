"""Measure matched CPU line and page outcomes after authenticating both decoders.

Usage: python -B -m eval.hand_guard98_score LAB DECODED_SHA
No fitting or decoding. A separate locked L40S control checks reading drift.
"""
import argparse
from collections import Counter
from copy import deepcopy
from itertools import combinations
import os
from pathlib import Path

from . import hand_guard98_decode as decode, hand_crops98 as crops, hand_score74 as prior

check, digest, seal, obs = decode.check, decode.digest, decode.seal, decode.obs
metrics, original, pilot = prior.metrics, prior.original, prior.pilot
CROPS = "1a2d3e58c473adb8460b6fa5a91b5e7aa902d91769e46132ea7cb12d635e8f51"
GPU_SCORE = "60fb646cc68f553ae3ff08e5ae54ac0ec3d5b2fc3ffe8935439c7c1387ed28db"
GPU_DECODED = "97f016c724d32771a4c6bd09bbb9507eb7fa9209cc4920239a2fcc7213d03c07"
GPU_EMITTED = "18096a360557479124e231734e86c631a4f2a94bb5f0a95c915561a0e5ca9c09"
SOURCES = {decode: "2b17440a146e3ad5e60e35df6f4390dce11eb7ca0db6782089f3391c06903340",
           crops: "9c2a480dac7d211d65190e2ab70ff2b1c590c59172a2880918ff8eb35f72b9ee",
           prior: "1d681716d560ace754705a18f48a997f98f6cd10d030647ca5cd7d2a3f44e594", **prior.PINS}
PAIRS = (("gpu", "base"), *combinations(crops.METHODS, 2))
MODES = {"prior":"beam_lm", "beam":"beam"}


def sealed(lab, pin):
    check(all(digest(Path(m.__file__)) == h for m,h in SOURCES.items()), "Different scoring dependencies")
    path = lab/"guard98/decoded.lock"
    obs._private(path)
    doc = seal.document(path, pin)
    evidence, traces = decode.review(lab, doc["emissions"], [doc["results"][e]["summary"] for e in decode.ENGINES])
    check(seal.encode(evidence) == seal.encode(doc), "Changed blind evidence")
    return doc, traces


def history(lab, records):
    """Share raster identity with the current Base. Never match on text or on row number alone."""
    study = seal.document(lab/"scores/hand74.json", GPU_SCORE)
    evidence = seal.document(lab/"page74/decoded.lock", GPU_DECODED)
    check(study["emissions"] == evidence["emissions"] == GPU_EMITTED and study["decoded"] == GPU_DECODED
          and study["source"] == SOURCES[prior] and study["crops"] == prior.CROPS, "Wrong historic control")
    old, meta = prior.crops.verify(lab/"page74", prior.CROPS)
    sizes = obs.counts(lab, prior.INPUTS)
    check(meta["inputs"] == prior.INPUTS and sum(sizes.values()) == 705, "Unrecognized GPU observations")
    mapping = {}
    for a,b in zip(old, records, strict=True):
        check(a["id"] == b["id"], "Different control order")
        for x,y in zip(a["routes"]["learnt"]["crops"], b["routes"]["base"]["crops"], strict=True):
            check(x == dict(y, slot=x["slot"]), "Different Base boxes or pixels")
            mapping[metrics._slot(x)] = metrics._slot(y)
    check(mapping.keys() == set(obs._slots(sizes)) and len(set(mapping.values())) == 705
          and set(mapping.values()) <= set(obs._slots(decode.SIZES)), "Changed GPU crop linkage")
    rows = prior.read_traces(lab, evidence, "page74")
    obs._traces(rows, evidence["evidence"]["runs"], sizes)
    return study, old, sizes, mapping, rows


def offset(arm, widths):
    route = deepcopy(arm)
    for x in route["crops"]:
        slot = metrics._slot(x)
        if slot is not None:
            x["slot"] += widths[slot[0]]
    return route


def plans(pages, direct, records, archived, gpu_offset):
    """Assign each detector route exactly once. The four comparisons reuse those assignments.

    The unchanged 67 geometry engine assigns two detector streams at
    a time. Direct is always the same known-box control. The two CPU
    streams can share a slot only when their padded image bytes match.
    """
    roster = []
    for page, old, sample, earlier in zip(pages, direct, records, archived, strict=True):
        check(page["id"] == old["id"] == sample["id"] == earlier["id"], "Page linkage changed")
        arms = {k:offset(v, obs.old.COUNTS) for k,v in sample["routes"].items()}
        arms.update(direct=old["routes"]["direct"], gpu=offset(earlier["routes"]["learnt"], gpu_offset))
        roster.append((page["id"], arms))

    def assemble(left, right):
        aligned = [dict(id=k, routes=dict(direct=x["direct"], v3=x[left], v5=x[right])) for k,x in roster]
        return metrics.prepare(pages, aligned)

    one = assemble("base", "learned")
    two = assemble("guard", "gpu")
    check(one.membership == two.membership and one.geometry["direct"] == two.geometry["direct"]
          and one.matches["direct"] == two.matches["direct"] and one.matches["v3"] == two.matches["v5"]
          and one.geometry["v3"] == two.geometry["v5"], "Controls differ before scoring")
    lookup = {"direct":(one,"direct"), "base":(one,"v3"), "learned":(one,"v5"), "guard":(two,"v3"), "gpu":(two,"v5")}
    for a,b in zip(one.pages, two.pages, strict=True):
        check(a[:2] == b[:2] and a[2]["direct"] == b[2]["direct"], "Changed page order or direct control")

    def make(left, right):
        cols = dict(direct=lookup["direct"], v3=lookup[left], v5=lookup[right])
        rows = []
        for i, (group, labels, _) in enumerate(one.pages):
            keys = {k:p.pages[i][2][m] for k,(p,m) in cols.items()}
            rows.append((group, labels, keys))
        return metrics.Plan({k:p.geometry[m] for k,(p,m) in cols.items()},
                            {k:p.matches[m] for k,(p,m) in cols.items()}, tuple(rows), one.membership,
                            frozenset(s for _,_,row in rows for items in row.values() for s in items if s is not None))

    return {b+"_minus_"+a:make(a,b) for a,b in PAIRS}


def assignments(plan):
    """Count changed reference and detector identities, even when hit totals tie."""
    summary = Counter()
    for (_, labels, _), left, right in zip(plan.pages, plan.matches["v3"], plan.matches["v5"], strict=True):
        a, b = ({j:i for i,j in hits} for hits in (left,right))
        summary.update(pages=1, changed=int(a != b), lost=len(a.keys()-b.keys()), gained=len(b.keys()-a.keys()),
                       reassigned=sum(a[j] != b[j] for j in a.keys() & b.keys()),
                       same=len(set(a.items()) & set(b.items())), neither=len(labels)-len(a.keys() | b.keys()))
    return summary


def transport(rows, widths, offsets, key, chars):
    out = {}
    for row, (w,j) in zip(rows, obs._slots(widths), strict=True):
        check((row["bucket"], row["slot"]) == (w,j), "Changed trace order")
        ids, _ = obs.replay.order.logical(row["raw"][key])
        check(all(type(v) is int and 0 < v <= len(chars) for v in ids), "Bad logical character")
        out[w, offsets[w]+j] = "".join(chars[i-1] for i in ids)
    return out


def drift(old, new, mapping):
    current = {(r["bucket"],r["slot"]):r["raw"] for r in new}
    paired = [(r["raw"], current[mapping[r["bucket"],r["slot"]]]) for r in old]
    logical = obs.replay.order.logical
    return {k:dict(n=len(paired), raw=sum(a[k] != b[k] for a,b in paired),
                   logical=sum(logical(a[k])[0] != logical(b[k])[0] for a,b in paired)) for k in obs.replay.KEYS}


def evaluate(plan_map, refs, texts, archived, historic, truth, bounds):
    routes, pairs = {}, {}
    for name, plan in plan_map.items():
        right, left = name.split("_minus_")
        local = {k:texts[k] for k in plan.slots}
        report = metrics.score(plan, refs, local, archived)
        for control in ("jpeg", "direct"):
            check(report["routes"][control] == {cut:{k:v for k,v in data.items() if k != "percent"}
                  for cut,data in truth["routes"][control].items()}, "Mismatched known controls")
        # Calculate intervals on the four declared comparisons only.
        report["paired"] = {"v5_minus_v3":report["paired"]["v5_minus_v3"]}
        original.summarize(report, bounds, historic)
        for method, column in ((left,"v3"),(right,"v5")):
            values = report["routes"][column]
            check(routes.setdefault(method, values) == values, "Inconsistent scoring between contrasts")
        pairs[name] = report["paired"]["v5_minus_v3"]
    check(routes["gpu"] == truth["routes"]["learnt"], "L40S outcome drift")
    return dict(routes=routes, paired=pairs)


def decision(report, geometry, costs):
    pages = report["paired"]["guard_minus_base"]["pages"]
    effect = pages["bootstrap"]["metrics"]["ger"]
    a, b = (report["routes"][k] for k in ("base", "guard"))
    width = costs["compared_to_base"]["guard"]
    check(set(width) == {str(w) for w in obs.WIDTHS}, "Missing width ceiling")
    tests = dict(primary=effect["undefined_draws"] == 0 and effect["paired_95_pp"][1] < 0,
                 supported=all(x["lost"] == 0 for x in width.values()),
                 matched=geometry["guard"]["matched"] >= geometry["base"]["matched"],
                 ordered=geometry["guard"]["ordered_pages"] >= geometry["base"]["ordered_pages"],
                 pages=b["pages"]["total"]["exact"] >= a["pages"]["total"]["exact"])
    for k in ("exact","digits_ok","value_ok","conj_ok","invented_digits"):
        old, new = (r["all"]["total"][k] for r in (a,b))
        tests[k] = new <= old if k == "invented_digits" else new >= old
    return dict(delta_pp=pages["delta_pp"]["ger"], **effect, tests=tests, advance=all(tests.values()))


def score(lab, pin):
    doc, traces = sealed(lab, pin)
    records, stats = crops.verify(lab, CROPS)
    check(stats["inputs"] == decode.INPUTS, "Unsealed panel")
    earlier, old, sizes, mapping, gpu_rows = history(lab, records)
    gpu_offset = {w:n+decode.SIZES.get(w,0) for w,n in obs.old.COUNTS.items()}
    pages = original.layout.pages.verify(lab/"hand-page67", original.layout.SOURCE)
    known = original.layout.verify(lab/"hand-layout67", obs.old.LAYOUT)
    plan_map = plans(pages, known, records, old, gpu_offset)
    geometry = {}
    for name, table in plan_map.items():
        for k,column in zip(name.split("_minus_"),("v5","v3"),strict=True):
            geometry[k] = table.geometry[column]
    check(geometry["base"] == earlier["geometry"]["learnt"] and all(
          g["crops"] == 705 and g["ref"] == 706 and g["labelled_ref"] == 702 and g["unlabelled_ref"] == 4
          for g in geometry.values()), "Changed page coverage")
    pairs = {k:assignments(p) for k,p in plan_map.items()}
    original_lock = seal.document(lab/"page67/decoded.lock", prior.OLD_DECODED)
    direct = prior.read_traces(lab, original_lock, "page67")
    history61 = seal.document(lab/"scores/variation61.json", obs.old.RESULT)
    refs = pilot.reference(lab)
    bounds, results = obs.previous.metrics._Bounds(), {}
    for name, key in MODES.items():
        data = original.decode(direct, key, refs.characters)
        cpu = transport(traces, decode.SIZES, obs.old.COUNTS, key, refs.characters)
        gpu = transport(gpu_rows, sizes, gpu_offset, key, refs.characters)
        check(len(data | cpu | gpu) == len(data)+len(cpu)+len(gpu)
              and cpu.keys() | gpu.keys() <= set.union(*(set(p.slots) for p in plan_map.values())),
              "Slot collision or unused detector reading")
        path = lab/"variation61/native/both"/(name+".jsonl")
        pilot.pinned(path, history61["decoders"]["both"]["native"]["files"][name])
        archived = pilot.predictions(refs, path)
        historic = {cut:history61["scopes"][cut][name]["arms"]["both"] for cut in ("all","strict")}
        results[name] = evaluate(plan_map, refs, data | cpu | gpu, archived, historic, earlier["results"][name], bounds)
    return dict(crops=CROPS, inputs=stats["inputs"], decoded=pin, emissions=doc["emissions"], gpu=GPU_SCORE,
                drift=drift(gpu_rows,traces,mapping), costs=stats["decisions"], geometry=geometry,
                assignments=pairs, results=results, primary=decision(results["prior"], geometry, stats["decisions"]),
                source=digest(Path(__file__)), references=original.layout.SOURCE)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    print(decode.save(args.lab/"scores/guard98.json", seal.encode(score(args.lab, args.pin))))
