"""Descriptive replay only. Count false offers supported by all six OCR readings on the same image."""
import argparse
from collections import defaultdict
import os
from pathlib import Path

from . import print_letter100_study as study

m, data, check = study.metrics, study.data, study.check
OUTCOME = "aaffcb4a86a36e4dde5e25a415e65561c419a44d259b5f167961e25e1dc7ccf3"


def count(refs, streams, checker, scores, thresholds, view):
    """Reduce within one capture before combining captures. Never count a refusal as agreement."""
    roster = set()
    methods = {k:defaultdict(set) for k in m.METHODS}
    for i, (ref, row) in enumerate(zip(refs, checker, strict=True)):
        check(ref["id"] == row["id"], "Changed input order")
        if ref["view"] != view:
            continue
        key = (ref["group"], ref["capture"])
        check(key not in roster and key[1] in m.old.CAPTURES, "Bad capture")
        roster.add(key)
        offer = row["offer"]
        if not offer:
            continue
        hits = {}
        for arm in m.base.ARMS:
            hits[arm] = sum(len(words) == 1 and words[0]["score"] >= m.prev.HIGH and
                            m.base.ev.nfc(words[0]["text"]) == offer
                            for words in (streams[arm][seed][i] for seed in m.old.SEEDS))
        events = dict(offers=True, any_high=any(hits.values()), marks_high=hits["marks"] == 3,
                      joint_high=hits["joint"] == 3, six_high=sum(hits.values()) == 6)
        for method, table in methods.items():
            if method != "unguarded" and float(scores[method][i]) > thresholds[method]:
                continue
            for k, present in events.items():
                if present:
                    table[k].add(key)
    check(len(roster) == 2*len({g for g,_ in roster}) > 0, "Incomplete capture pairs")
    return {name:{k:dict(images=len(t[k]),sources=len({g for g,_ in t[k]}))
                  for k in ("offers","any_high","marks_high","joint_high","six_high")}
            for name,t in methods.items()}


def run(lab):
    data.private(lab/"scores")
    main = data.read(lab/"scores/letter100.json", OUTCOME)
    original = data.read(lab/"letter100/index.json", main["index"])
    seal, items, streams, checker, scores = study.observe(lab, original["pins"])
    check(data.encoded(seal) == data.encoded(original) == data.encoded(main["evidence"])
          and main["panel"] == study.PANEL["dev"], "Changed observations")
    refs = study.panel.load(lab/"panel100/dev", main["panel"])
    check(all({k:ref[k] for k in study.panel.ink.KEYS} == item
              for ref,item in zip(refs,items,strict=True)), "Changed panel order")
    result = {}
    for view in ("letter", "code"):
        table = count(refs, streams, checker, scores, seal["fit"]["thresholds"], view)
        for method, values in table.items():
            check(values["offers"]["images"] == main["proposals"][method][view]["token"],
                  "Wrong original offers")
            for arm in m.base.ARMS:
                n = main["methods"][method][arm]["pooled"][view]["outside_high_agreement"]
                check(values["six_high"]["images"] <= values[arm+"_high"]["images"] <= n//3,
                      "Impossible intersection")
        result[view] = table
    return data.write(lab/"scores/letter100-agreement.json",
                      dict(outcome=OUTCOME, script=data.digest(Path(__file__)), results=result))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    print(run(**vars(parser.parse_args())))
