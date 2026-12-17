"""Development-only upper bounds for the tracking panel. No gap model or transcription."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

import print_tracking as panel
from print_tracking import ink, check
import robust_ink


def required(text):
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))


def budget(box):
    x, y, u, v = box
    nominal = round(28 * (u-x) / (v-y))
    return nominal > 248, (min(248, max(16, nominal)) + 11)//4


def intervals(line):
    """All possible measured regions [i,j) in run coordinates, including unsplit."""
    x, _, u, _ = line.extent
    left = np.array([x, *(b for a, b in line.gaps)])
    right = np.array([*(a for a, b in line.gaps), u])
    starts, ends = np.triu_indices(len(left))
    ys = [np.flatnonzero(line.ink[:, a:b].any(axis=1)) for a, b in zip(left, right)]
    top, bottom = np.array([(y[0], y[-1]+1) for y in ys]).T
    # Minima and maxima of consecutive runs give exactly Line.regions' box.
    live = np.triu(np.ones((len(left), len(left)), dtype=bool))
    ymin = np.minimum.accumulate(np.where(live, top, line.ink.shape[0]), axis=1)
    ymax = np.maximum.accumulate(np.where(live, bottom, 0), axis=1)
    return starts, ends+1, (left[starts], ymin[starts, ends], right[ends], ymax[starts, ends])


def ceilings(line, words):
    """Ordered optimum with extras and separate full-partition feasibility."""
    if not words or not line.extent:
        return (0, int(not line.extent and not words))*2
    begin, end, (x, y, u, v) = intervals(line)
    sizes = (u-x)*(v-y)
    frames = (np.clip(np.rint(28*(u-x)/(v-y)).astype(int), 16, 248) + 11)//4
    # best[k] may leave unused ink (extra boxes) or references unmatched.
    # exact[k] must account for every run before k and every reference so far.
    n = len(line.gaps) + 1
    best = np.zeros((2, n+1), dtype=int)
    exact = np.zeros_like(best, dtype=bool)
    exact[:, 0] = True
    for w in words:
        a, b, c, d = w["box"]
        area = np.maximum(0, np.minimum(u, c)-np.maximum(x, a))*np.maximum(0, np.minimum(v, d)-np.maximum(y, b))
        ok = 3*area >= sizes + (c-a)*(d-b)  # IoU >= 1/2
        for k, valid in enumerate((ok, ok & (frames >= required(w["text"])))):
            i, j = begin[valid], end[valid]
            reach = exact[k, i]
            exact[k] = False
            np.logical_or.at(exact[k], j, reach)
            np.maximum.at(best[k], j, best[k, i]+1)
            np.maximum.accumulate(best[k], out=best[k])
    return tuple(int(v) for pair in zip(best[:, n], exact[:, n]) for v in pair)


def measure(line, ref, mask):
    words = ref["words"]
    scores = Counter(inputs=1, positives=int(bool(words)), words=len(words), output_ink=int(bool(line.extent)))
    hits, complete, frame_hits, frame_complete = ceilings(line, words)
    if not words:
        scores.update(negatives=1, false_foreground=int(bool(line.extent)))
        return scores, complete, frame_complete
    scores.update(max_words=hits, full_partition=complete, max_words_ctc=frame_hits,
                  full_partition_ctc=frame_complete, missed_foreground=int(not line.extent))
    for i, w in enumerate(words):
        x, y, u, v = w["box"]
        touched = int((mask[y:v, x:u] & line.ink[y:v, x:u]).any())
        compressed, capacity = budget(w["box"])
        scores.update(word_ink=touched, compressed=int(compressed),
                      insufficient_frames=int(required(w["text"]) > capacity))
        if w["text"].isdecimal():
            scores.update(codes=1, compressed_codes=int(compressed))
        if i == 0:
            continue
        mid = words[i-1]["box"][2]+x
        found = int(any(2*a <= mid < 2*b for a,b in line.gaps))
        scores.update(spaces=1, covered=found)
        if ref["view"].endswith("_two") and i == 3:
            scores.update(central_spaces=1, central_covered=found)
    mids = [a["box"][2]+b["box"][0] for a,b in zip(words, words[1:])]
    shared = sum(sum(2*a <= m < 2*b for m in mids) > 1 for a,b in line.gaps)
    scores.update(shared_gaps=shared, candidates=len(line.gaps))
    return scores, complete, frame_complete


def run(root, expected):
    info, rows = panel.load(root, expected)
    check(info["split"] == "dev" and info["files"]["sources.jsonl"] == panel.DEV, "Development only")
    sources = {s["group"]: s for s in map(json.loads, (root/"sources.jsonl").read_bytes().splitlines())}
    page_rows = [json.loads(line)["lines"] for line in (root/"pages.jsonl").read_bytes().splitlines()]
    placed = Counter(line["id"] for page in page_rows for line in page)
    methods = {"original": ink.Line, "robust": robust_ink.RobustLine}
    reports = {k:defaultdict(Counter) for k in methods}
    reachable = {k:{} for k in methods}
    for ref in rows:
        item = {k: ref[k] for k in ink.KEYS}
        pixels = ink.load_image(root/"inputs", item)
        bg, mode = panel.canvas(sources[ref["group"]], ref["kind"])
        mask = pixels != np.asarray(bg)
        check(mode == ref["paper"] and bool(mask.any()) != ref["blank"], "Invalid ink or paper")
        target = ref["kind"] == "target"
        check(placed[ref["id"]] == (1 if target else 4), "Bad page mapping")
        slices = ["unique", ref["kind"], ref["kind"]+"/"+mode]
        if target:
            slices += [ref["view"], "script/"+ref["script"]]
        for name, detector in methods.items():
            counts, geometry, feasible = measure(detector.observe(pixels), ref, mask)
            reachable[name][ref["id"]] = geometry, feasible
            for group in slices:
                reports[name][group].update(counts)
            reports[name]["placed"].update({k:v*placed[ref["id"]] for k,v in counts.items()})
    for name in methods:
        reports[name]["pages"] = dict(
            pages=len(page_rows),
            exact=sum(all(reachable[name][r["id"]][0] for r in page) for page in page_rows),
            exact_ctc=sum(all(reachable[name][r["id"]][1] for r in page) for page in page_rows))
    return dict(summary_sha256=expected, scripts={Path(f).name:ink.digest(Path(f)) for f in
                (__file__, panel.__file__, ink.__file__, robust_ink.__file__)},
                methods=reports)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("root", type=Path)
    cli.add_argument("expected")
    print(json.dumps(run(**vars(cli.parse_args())), sort_keys=True, separators=(",",":")))
