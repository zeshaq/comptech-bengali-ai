"""Reproduce every earlier greedy path before running fixed CTC alternatives on the workstation."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np

if __package__:
    from . import line_study as study
else:
    import line_study as study
from line_study import check, digest, order, pilot
import ctc_beam as beam

LOCK = "2e76ae432db648b53bbfbbdd34331f650c5787f124492c2a27f6077b8c1a0d01"
PILOT = "0fc9635b02b7637ca515215fbd023470bff0f1b6cb4be5b6d88a032b4061622c"
GPU_SOURCE = "d32091d42249e06167dc7352afc01e960a1cbba566a6e0095cf55cbd278c93b2"
DECODER = "424d699c057a20008ba8b4cadb8b32c51f6ca9e3089143d5353e21d5e5648a2a"
HOST = {
    "logical-1217": "969b96cec21d989a703c7897af197b6984babf2bc754b1082072a9ca50187f82",
    "logical-1218": "5920d83ec96d0e6eec2c3c36f42c2d8029532c870c5a8e95293c33f29b242004",
    "logical-1219": "fd48b2d33655d8a31964b15ab417d8ad5d398b70094f55070ff6abe91bdef9b2",
}
KEYS = ("greedy", "beam", "beam_lm") + tuple(f"{m}-{s}" for s in study.SEEDS
                                            for m in ("logical","beam","beam_lm"))


def verify_array(a, width, n):
    check(a.dtype.str == "<f4" and a.shape == (n, width//4, 165)
          and a.flags.c_contiguous and np.isfinite(a).all(), "Invalid logits")


def emissions(lab):
    archive = lab/"lines47"
    root = lab/"beam56/emissions"
    release = json.loads(pilot.pinned(archive/"models.lock", LOCK))
    previous = json.loads(pilot.pinned(lab/"scores/lines47.json", PILOT))
    check(previous["lock"] == LOCK and release["loader"] == study.LOADER
          and digest(study.CODE/"emit_line.py") == GPU_SOURCE and digest(Path(beam.__file__)) == DECODER
          and digest(Path(order.__file__)) == study.ORDERING and digest(study.CODE/"read_line.py") == study.LOADER
          and study.SEEDS == beam.SEEDS and beam.BEAM == 16, "Unrecognized model, decoder or loader")
    arrays = {width:[] for width in pilot.BUCKETS}
    reports = {}
    filenames = ["summary.json", "predictions.jsonl", "paths.jsonl"] + [f"logits_{w}.npy" for w in pilot.BUCKETS]
    for tag, pin in HOST.items():
        check(digest(root/(tag+".hashes")) == pin, "Changed host receipt")
        hashes = study.receipt(root, tag, {name:name for name in filenames})
        folder = root/tag
        info = json.loads((folder/"summary.json").read_bytes())
        check(info["tag"] == tag and info["lock"] == LOCK and info["inputs"] == study.BLIND
              and info["pins"] == release["models"][tag] and info["env"] == release["env"]
              and info["n"] == 702 and info["batch"] == 32 and info["source"] == GPU_SOURCE
              and info["tf32"] is False and info["dtype"] == "float32"
              and 0 < info["peak_allocated"] <= info["peak_reserved"]
              and info["files"] == {k:hashes[k] for k in filenames[1:]}, "Wrong emission summary")
        batches = [(w, min(n-i,32)) for w,n in pilot.BUCKETS.items() for i in range(0,n,32)]
        check([(v["width"],v["n"]) for v in info["batches"]] == batches
              and all(study.positive(v["seconds"]) and study.positive(v["copy_seconds"])
                      for v in info["batches"]), "Batch schedule changed")
        for key in ("paths", "predictions"):
            check(previous["runs"][tag]["host"][key] == hashes[key+".jsonl"], "Original greedy parity failed")
        paths = list(map(json.loads, (folder/"paths.jsonl").read_bytes().splitlines()))
        preds = list(map(json.loads, (folder/"predictions.jsonl").read_bytes().splitlines()))
        i = 0
        for width, n in pilot.BUCKETS.items():
            data = np.load(folder/f"logits_{width}.npy", mmap_mode="r", allow_pickle=False)
            verify_array(data, width, n)
            for slot, frame in enumerate(data):
                check(frame.argmax(axis=1).tolist() == paths[i]["path"], "Changed path from full logits")
                study.trace(paths[i], preds[i], width, slot, "logical")
                i += 1
            arrays[width].append(data)
        check(i == len(paths) == len(preds) == 702, "Incomplete replay")
        reports[tag] = info
    return arrays,reports


def serialize(rows):
    return "".join(json.dumps(r, sort_keys=True)+"\n" for r in rows).encode()


def decode(lab, out):
    check(not out.exists() and not out.is_symlink() and not any((p/".git").exists()
          for p in out.resolve().parents), "Fresh private CPU output only")
    arrays, reports = emissions(lab)
    start = datetime.now(timezone.utc).isoformat()
    t = time.perf_counter()
    lm = beam.fit_lm(lab/"lines47/fit")
    fit = time.perf_counter()-t
    rows = {k:[] for k in KEYS}
    raw, seconds, bad = [], [], Counter()
    for width, packed in arrays.items():
        for slot, frames in enumerate(zip(*packed,strict=True)):
            t = time.perf_counter()
            output = beam.decode(frames,lm)
            seconds.append(time.perf_counter()-t)
            check(output.keys() == rows.keys(), "Wrong decoder set")
            raw.append(dict(bucket=width,slot=slot,raw=output))
            for k, ids in output.items():
                values, malformed = order.logical(ids)
                bad[k] += malformed
                rows[k].append(dict(bucket=width,slot=slot,ids=values))
    out.mkdir(mode=0o700)
    hashes = {}
    for name, entries in {**rows,"traces":raw}.items():
        path = out/(name+".jsonl")
        check(len(entries) == 702, "Missing outputs")
        path.write_bytes(serialize(entries))
        hashes[name] = digest(path)
        if name in HOST:
            check(hashes[name] == reports[name]["files"]["predictions.jsonl"], "Mismatched greedy outputs")
    info = dict(start=start, lock=LOCK, pilot=PILOT, host=HOST, gpu=reports, decoder=DECODER, trainer=beam.FIT_PIN,
                source=digest(Path(__file__)), outputs=hashes, n=702, markers=dict(bad), numpy=np.__version__,
                lm_seconds=fit, lm_lines=lm.lines, lm_tokens=lm.tokens, decode_seconds=seconds)
    path = out/"summary.json"
    path.write_bytes(serialize([info]))
    return digest(path)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(decode(args.lab,args.out))
