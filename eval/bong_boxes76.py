"""Apply the frozen 74 detector to the sealed Bongabdo cues. Workstation CPU only."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from . import hand_select74 as selected, bong_inputs76 as inputs

SELECTION = "f22390b5fbbe971b14952767cdc0f5e20bca3e04b3ecf2af538905b7f852041c"
PLAN = "95bc556d657c1172d6bd00edefc24222924df9ab03563033c093463043fa7ec2"
PREPARE = "4587eb9842981a2c63fc3cffd90e5645b904f101a825ed8c545101870dadabb1"
SELECTOR = "5ec5f4631e5d95baf4df471e19d8b3754c888584493964ff54f4d1f2ce45d6d1"
base = inputs.base
check, digest, read, packed = base.check, base.digest, base.read, base.packed


def load(folder, pin):
    """The exact canonical image stage spans two runtimes. No decoding or resizing here."""
    base.private(folder)
    summary = read(folder/"summary.json", pin, restricted=True)
    files = {name: read(folder/name, restricted=True) for name in ("manifest.jsonl", "cues.npy")}
    check({p.name for p in folder.iterdir()} == {*files, "summary.json"}
          and inputs._summary(files) == summary, "Changed stage or receipt")
    records = [json.loads(line) for line in files["manifest.jsonl"].splitlines()]
    check(files["manifest.jsonl"] == inputs._manifest(records), "Changed dimensions or order")
    arr = np.load(BytesIO(files["cues.npy"]), allow_pickle=False)
    check(isinstance(arr, np.ndarray) and arr.shape == (inputs.COUNT, *inputs.fit.SHAPE[1:])
          and arr.dtype == np.uint8 and arr.flags.c_contiguous and inputs._npy(arr) == files["cues.npy"],
          "Changed feature array")
    return arr, [(row["width"], row["height"]) for row in records]


def detect(lab, pin, replay=None):
    base.private(lab)
    read(base.ROOT/"finetune/hand_lines/BONG76.md", PLAN)
    read(Path(inputs.__file__), PREPARE)
    read(Path(selected.__file__), SELECTOR)
    target = lab/"bong76-boxes.json"
    base.local(target)
    if replay is None:
        check(not os.path.lexists(target), "Need a fresh prediction file")
    cues, dims = load(lab/"bong76-input", pin)
    proof = selected.verified(lab, SELECTION)
    start = perf_counter()
    boxes, maps, timing = selected.infer(lab, proof, cues, dims)
    elapsed = perf_counter() - start
    check(len(boxes) == inputs.COUNT and 0 < sum(timing.values()) <= elapsed, "Incomplete detection")
    report = dict(plan=PLAN, inputs=pin, selector=SELECTOR, selected=SELECTION, source=digest(read(Path(__file__))),
                  heatmaps=maps, predictions=boxes)
    if replay is None:
        replay = selected.train.dump(target, report)
    check(read(target, replay, restricted=True) == packed(report)+b"\n", "Detector replay changed")
    counts = [len(lines) for lines in boxes]
    return dict(receipt=replay, pages=len(boxes), empty=counts.count(0), crops=sum(counts),
                minimum=min(counts), maximum=max(counts), total_seconds=elapsed, **timing)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--replay")
    print(json.dumps(detect(**vars(parser.parse_args())), sort_keys=True))
