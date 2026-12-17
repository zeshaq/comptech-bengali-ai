"""Measure each #74 crop on #67's exact page task, retaining all originals and both earlier layouts."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path

from . import hand_crops74 as crops, hand_observe74 as obs, hand_score67 as original

metrics, previous, pilot = original.metrics, original.previous, original.pilot
check, digest = obs.check, obs.digest
seal = obs.seal
INPUTS = "81c15aa18376b7e3b4ae52bf3bfe0e573972f430ded223dc383fcbdd6713bf81"
CROPS = "9b2c340ba31ae6e4decdf14933f3107929fc19ff6c6965f3effc232c9bd8a0e8"
DETECTOR = "26249a21007e610cfa63d5f538927d07803933cae1cbbfbf830844749a1714b8"
COMPARISON = "cf7491178709a3f35c9fb31aebe45787f65162b6e98db0c930a2aebd2f14535f"
SELECTION = "f22390b5fbbe971b14952767cdc0f5e20bca3e04b3ecf2af538905b7f852041c"
ARCHIVE = "94157ce5d0f712e3a9def88121356a8682475ad7dffd21fed82de7bc39211891"
OLD_EMISSIONS = "4d06f0525fbcf85514bbb3e2375647c6074553b777593d2899b1e64cec672935"
OLD_DECODED = "fb407a1e56d48adc1cba5f999fd8b3e018ffbd9d40d2d82a1c9cdb0e39093cf7"
PINS = {**original.PINS,original:"f2fe525bba5f692ebaea820bc2099285622c21e3bbc32b4f52fe5999b17cb4a1",
        obs:"f294bc66d9cc7fbc3256a5969853a39e9ccf5887b587e8b0f31ab8b70d44f031",
        crops:"f9deca464ecc3612ab60e2d4e02fbcced9b9158756927a6a238d540088f54eb9"}


def plans(refs, old, new, sizes):
    """Keep #67's three input columns. Bind known boxes, one control and one candidate.

    Column order in that scorer is direct, v3, v5. Only labels in the
    adapter have these meanings. Assert exact control totals before
    translating any contrast. The candidate slots have a disjoint offset.
    """
    offset = obs.old.COUNTS
    expected = {(w,offset[w]+j) for w,n in sizes.items() for j in range(n)}
    aligned = []
    slots = set()
    for page, earlier, learnt in zip(refs,old,new,strict=True):
        check(page["id"] == earlier["id"] == learnt["id"] and set(learnt["routes"]) == {"learnt"},
              "Different or reordered pages")
        prediction = deepcopy(learnt["routes"]["learnt"])
        for entry in prediction["crops"]:
            key = metrics._slot(entry)
            if key is not None:
                w,j = key
                check(w in sizes and j < sizes[w], "Missing candidate crop")
                entry["slot"] = offset[w]+j
                slots.add((w,entry["slot"]))
        aligned.append((page["id"], earlier["routes"],prediction))
    check(slots == expected and slots.isdisjoint(obs.old.SLOTS), "Duplicate namespace or unused slot")
    table = {}
    for control in ("v3","v5"):
        records = [dict(id=k,routes=dict(direct=r["direct"],v3=r[control],v5=p)) for k,r,p in aligned]
        plan = metrics.prepare(refs,records)
        check(slots <= plan.slots and plan.slots-slots <= set(obs.old.SLOTS),"Unrecognized layout")
        table[control] = plan
    check(table["v3"].geometry["v5"] == table["v5"].geometry["v5"] and
          table["v3"].matches["v5"] == table["v5"].matches["v5"], "Different candidate pairings")
    return table


def sources(lab):
    check(all(digest(Path(m.__file__)) == v for m,v in PINS.items()), "Changed scoring code")
    path = lab/"detector74"
    for name,pin in (("selection.lock",SELECTION),("comparison.json",COMPARISON),("predictions.json",DETECTOR)):
        crops.read(path/name,pin,restricted=True)
    new, summary = crops.verify(lab/"page74",CROPS)
    check(summary["inputs"] == INPUTS and summary["detector"] == DETECTOR, "Wrong blind inputs")
    sizes = obs.counts(lab,INPUTS)
    old = original.layout.verify(lab/"hand-layout67",obs.old.LAYOUT)
    pages = original.layout.pages.verify(lab/"hand-page67",original.layout.SOURCE)
    table = plans(pages,old,new,sizes)
    study = json.loads(pilot.pinned(lab/"scores/hand67.json",ARCHIVE))
    check(study["decoded"] == OLD_DECODED and study["emissions"] == OLD_EMISSIONS and
          study["source"] == PINS[original] and study["reference"] == original.layout.SOURCE,
          "Unrecognized #67 control")
    for name,plan in table.items():
        check(plan.geometry["direct"] == study["geometry"]["direct"] and
              plan.geometry["v3"] == study["geometry"][name],"Earlier geometry disagrees")
    return table,sizes,study


def read_traces(lab,inputs,tag):
    receipt = inputs["results"]["both"]
    raw = pilot.pinned(lab/tag/"both/traces.jsonl",receipt["traces"])
    return list(map(json.loads, raw.splitlines()))


def readings(prior, recent, sizes, key, chars):
    observed = original.decode(prior,key,chars)
    for row,(w,j) in zip(recent,obs._slots(sizes),strict=True):
        ids,_ = obs.replay.order.logical(row["raw"][key])
        link = w,obs.old.COUNTS[w]+j
        check((row["bucket"],row["slot"]) == (w,j) and link not in observed and len(ids) <= w//4
              and all(type(i) is int and 1 <= i <= len(chars) for i in ids), "Bad candidate path")
        observed[link] = "".join(chars[i-1] for i in ids)
    return observed


def reduce_reports(reports,truth):
    """Recompute and check all earlier routes including every folder and paired contrast."""
    out = dict(routes=deepcopy(truth["routes"]), paired={})
    for name,report in reports.items():
        routes, pairs = report["routes"],report["paired"]
        for key,actual in (("jpeg","jpeg"),("direct","direct"),("v3",name)):
            check(routes[key] == truth["routes"][actual],"Changed control scores")
        for left in ("jpeg","direct"):
            check(pairs["v3_minus_"+left] == truth["paired"][name+"_minus_"+left],
                  "Changed control comparison")
        check(pairs["direct_minus_jpeg"] == truth["paired"]["direct_minus_jpeg"],
              "Different known-box controls")
        check(out["routes"].setdefault("learnt",routes["v5"]) == routes["v5"],"Different candidate scores")
        for label in ("jpeg","direct","v3"):
            contrast = "learnt_minus_"+(name if label == "v3" else label)
            events = pairs["v5_minus_"+label]
            check(out["paired"].setdefault(contrast,events) == events,"Different candidate comparison")
    check(len(out["paired"]) == 4, "Missing control")
    return out


def layout_effect(plan, refs, observations, name):
    """Descriptive whole-page errors by complete, missed, extra, both or out-of-order geometry."""
    result = {}
    for i,(_,labels,by_route) in enumerate(plan.pages):
        if None in labels:
            continue
        keys = by_route[name]
        matched = plan.matches[name][i]
        miss,extra = len(labels)-len(matched),len(keys)-len(matched)
        inverted = [j for _,j in matched] != sorted(j for _,j in matched)
        group = ("both" if miss and extra else "miss" if miss else "extra" if extra
                 else "reordered" if inverted else "complete")
        source = " ".join(refs.lines[j].text for j in labels)
        output = " ".join("" if k is None else observations[k] for k in keys)
        row = metrics.measure(metrics._parse(source),metrics._parse(output),set(refs.characters))
        result.setdefault(group,Counter()).update({k:int(row[k]) for k in
                ("n","g_ref","g_err","w_ref","w_err","exact","value_ok","digits_ok")})
    return result


def score(lab,emissions,decoded):
    table,sizes,study = sources(lab)
    evidence = obs.reviewed(lab,INPUTS,emissions)
    check(pilot.pinned(lab/"page74/decoded.lock",decoded) == seal.encode(evidence), "Unsealed predictions")
    old = obs.old.reviewed(lab,OLD_EMISSIONS)
    check(pilot.pinned(lab/"page67/decoded.lock",OLD_DECODED) == seal.encode(old),"Changed original predictions")
    last = read_traces(lab,old,"page67")
    recent = read_traces(lab,evidence,"page74")
    historic = json.loads(pilot.pinned(lab/"scores/variation61.json",obs.old.RESULT))
    check(historic["emission_pin"] == obs.old.ARCHIVE,"Different original reference")
    refs = pilot.reference(lab)
    bounds,results,breakdown = previous.metrics._Bounds(),{},{}
    for name,key in previous.NAMES.items():
        predictions = readings(last,recent,sizes,key,refs.characters)
        path = lab/"variation61/native/both"/(name+".jsonl")
        expected = historic["decoders"]["both"]["native"]["files"][name]
        pilot.pinned(path,expected)
        archived = pilot.predictions(refs,path)
        earlier = {cut:historic["scopes"][cut][name]["arms"]["both"] for cut in ("all","strict")}
        summaries = {}
        for control,plan in table.items():
            selected = {k:predictions[k] for k in plan.slots}
            report = metrics.score(plan,refs,selected,archived)
            summaries[control] = original.summarize(report,bounds,earlier)
        results[name] = reduce_reports(summaries,study["results"]["both"][name])
        if name == "prior":
            for route,column in (("v3","v3"),("v5","v3"),("learnt","v5")):
                plan = table["v5" if route == "learnt" else route]
                detail = breakdown[route] = layout_effect(plan,refs,predictions,column)
                total = results[name]["routes"][route]["pages"]["total"]
                check(all(sum(r[k] for r in detail.values()) == total[k] for k in next(iter(detail.values()))),
                      "Different joined-page counting")
    effect = results["prior"]["paired"]["learnt_minus_v5"]["pages"]
    geometry = dict(study["geometry"],learnt=table["v5"].geometry["v5"])
    return dict(emissions=emissions,decoded=decoded,crops=CROPS,detector=DETECTOR,comparison=COMPARISON,
                selection=SELECTION,archive=ARCHIVE,source=digest(Path(__file__)),geometry=geometry,
                primary=dict(delta_pp=effect["delta_pp"]["ger"],**effect["bootstrap"]["metrics"]["ger"]),
                breakdown=breakdown,results=results)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("--emissions",required=True)
    cli.add_argument("--decoded",required=True)
    args = cli.parse_args()
    print(obs.save(args.lab/"scores/hand74.json",seal.encode(score(args.lab,args.emissions,args.decoded))))
