"""Rebuild expected raw byte and winner digests without opening page or line references."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from . import hand_observe74 as history

import decoder77 as cpu

old, pilot, seal, check = history.previous, history.pilot, history.seal, history.check
digest = history.digest
CODE = seal.CODE
PINS = {"TRIPLE77.md":"13264fab7f25e3890e502156b74449a0d90af42794bdb21489ae74bc1b0c34f1",
        "triple77.py":"2ec3cd05bfccd3cae914c7f30c61c96898b2fbeb639282548afa7194b9e1c732",
        "decoder77.py":"89dbe50e8dcaccb9f056496a121799cf5833f828f16da4a35993ae9ba073bb24",
        "bench_crnn.py":"09978fcec1e2eec7b3bb2b75628c5aebea82278f88a62bdba791bb9ab4440a62",
        "benchmark_beam.py":"80ea9a01eadfd7427f6dc8b2d687d6cb6fbe4b7006322be0a1a80f430e0e6ba5"}
PREFLIGHT = "88a2108e66638cf6e7837977fb9f0835d647845872a5a7a09b7ec102c58ab997"
INPUTS = history.ARCHIVE
RESULTS = history.old.RESULT
LOCK = history.LOCK
VERSION = "combined77-v1"
TAGS = history.TAGS


def reference(lab):
    check(all(digest(CODE/name) == pin for name,pin in PINS.items()) and
          cpu.search is history.ensemble and cpu.beam is old.beam and cpu.PRIOR == old.PRIOR and
          old.timing.timing.fingerprint is not None, "Changed algorithm")
    lock,_ = history._history(lab)
    evidence = old.evidence(lab, LOCK, INPUTS)
    check(evidence["prior"] == cpu.PRIOR and lock["inputs"] == seal.BLIND, "Changed study inputs")
    expected = json.loads(pilot.pinned(lab/"scores/variation61.json", RESULTS))
    check(expected["emission_pin"] == INPUTS and expected["evidence"] == evidence, "Changed prior baseline")
    decoders = expected["decoders"]["both"]
    folder = lab/"variation61"
    metadata = {}
    for tag in TAGS:
        run = evidence["observations"][tag]
        report = seal.document(folder/"emissions"/tag/"summary.json", run["summary"])
        pins = lock["models"][tag]
        check(report["files"] == run["files"] and report["pins"] == pins and report["tag"] == tag
              and report["inputs"] == lock["inputs"] and report["lock"] == LOCK, "Different fit")
        arrays = old.arrays(folder,tag,report)
        metadata[tag] = dict(logits={str(w):sha256(x).hexdigest() for w,x in arrays.items()},
                             summary=run["summary"], weights=pins["weights"])
    blocks = old.triples(lab,evidence,"both")
    fingerprint = old.timing.timing.fingerprint(blocks)
    answers = None
    slots = history._slots(pilot.BUCKETS)
    for name in ("python","native"):
        run = decoders[name]
        check(run["triples"] == fingerprint and run["pin"] == LOCK and run["run"] == INPUTS
              and run["prior"] == cpu.PRIOR and run["files"] == decoders["native"]["files"], "Decoder mismatch")
        root = folder/name/"both"
        traces = pilot.pinned(root/"traces.jsonl",run["files"]["traces"])
        rows = list(map(json.loads, traces.splitlines()))
        check([(r["bucket"],r["slot"]) for r in rows] == slots and
              old.predictions(rows,"beam_lm") == pilot.pinned(root/"prior.jsonl",run["files"]["prior"]),
              "Wrong prior path or order")
        winners = [r["raw"]["beam_lm"] for r in rows]
        check(answers is None or answers == winners, "Different CPU control")
        answers = winners
    preflight = seal.document(lab/"combined77/preflight.json", PREFLIGHT)
    check(preflight["sources"] == cpu.sources() and preflight["binary"] == cpu.BINARY
          and preflight["fit"] == seal.FIT and preflight["smoke"] == 12, "Different preflight")
    lm = old.beam.fit_lm(lab/"lines47/fit")
    table = cpu.search.Prior(lm)
    check(all(preflight[k] == v for k,v in cpu.fingerprint(table).items()), "Changed prior")
    with cpu.search.compiled() as (lib, _):
        output = [row for block in blocks for row in cpu.cpu.decode(lib,block,table,4)]
    check(output == answers and len(answers) == 702, "Conversion mismatch")
    return dict(version=VERSION, models=metadata, inputs=seal.BLIND, lock=LOCK, archive=INPUTS, scores=RESULTS,
                triples=fingerprint, raw=old.timing.timing.pinned_output(answers),
                logical=decoders["native"]["files"]["prior"], cpu=preflight, pins=PINS,
                source=digest(Path(__file__)), preflight=PREFLIGHT)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab",type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    folder = args.lab/"combined77"
    history._private(folder, True)
    check(not any((p/".git").exists() for p in (folder,*folder.resolve().parents)),"Private lab only")
    gold = folder/"gold.json"
    data = seal.encode(reference(args.lab))
    if args.pin:
        check(pilot.pinned(gold,args.pin) == data,"Gold mismatch")
        print(args.pin)
    else:
        print(history.save(gold,data))
