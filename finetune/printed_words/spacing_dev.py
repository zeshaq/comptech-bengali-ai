"""Offline development-only segmentation replay. No inference or synthesized OCR.

Usage: python3 -B finetune/printed_words/spacing_dev.py LAB [--time]
Only aggregate boundary results leave the process. The earlier score receipt
pins all three summaries, which in turn pin their complete observation files.
This replay uses those recorded geometries without loading images or models.

"partition" requires a one-to-one cut at every reference space and no extra
cuts. Blank controls require no extent and positives require visible ink.
This is independent of word-box IoU and text. Each synthetic source group has
repeated views. Development comparisons include choices of width, window,
fragment penalties and cutoff costs on these same rows. These descriptive
counts cannot estimate the accuracy of a frozen rule on a new population.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from relative_spacing import route, route_batch


SCORES = "d562df130777406f7062e4c9e38eeb02bf8e20c328eadd100dc7c918a8119651"
REFERENCES = "762519dff9c14e39d853b4b453b921fc303ea7388d6b249c60c1af9b091da7dd"
INPUTS = "cb262e2b84dd14ffca3644d4f43838f2699190d5c7953029012bb8cd99971601"
HEADS = ("parent", "replay", "narrow")
FIELDS = {"id", "img", "image_sha256", "width", "height"}


def require(check):
    if not check:
        raise ValueError("Unexpected development receipt, alignment or aggregate")


def checked(path, pin):
    require(path.is_file() and path.absolute() == path.resolve())
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin)
    return raw


def observations(lab, scores, head):
    key = "robust-" + head
    folder = lab / "results" / ("head36-dev-" + key)
    info = json.loads(checked(folder / "summary.json", scores["receipt"]["summaries"][key]))
    require(info["input_sha256"] == INPUTS and info["head"] == head and info["mask"] == "robust"
            and info["batch"] == 32 and info["cut_threshold"] == 0 and info["gap_batch"] == 1024)
    records = list(map(json.loads, checked(folder / "observations.jsonl", info["observations_sha256"]).splitlines()))
    require(info["n"] == len(records) and info["gaps"] == sum(len(r["gaps"]) for r in records)
            and info["regions"] == sum(len(r["words"]) for r in records))
    return records


@dataclass
class Geometry:
    extent: list
    gaps: list
    parent: list
    replay: list
    narrow: list


def geometry(item, records):
    first = records[0]
    gaps = [g[:2] for g in first["gaps"]]
    extent = first["extent"]
    for obs in records:
        require({k: obs[k] for k in FIELDS} == item and obs["extent"] == extent
                and obs["contrast"] == first["contrast"] and [g[:2] for g in obs["gaps"]] == gaps)
        spans = []
        if extent:
            left = extent[0]
            for a, b, score in obs["gaps"]:
                if score >= 0:
                    spans.append((left, a))
                    left = b
            spans.append((left, extent[2]))
        require(spans == [(w["box"][0], w["box"][2]) for w in obs["words"]])
    return Geometry(extent, gaps, *([g[2] for g in r["gaps"]] for r in records))


def load(lab):
    scores = json.loads(checked(lab / "scores/head36-dev.json", SCORES))
    require(scores["receipt"]["split"] == "dev")
    root = lab / "boundary34/dev"
    items = list(map(json.loads, checked(root / "inputs/manifest.jsonl", INPUTS).splitlines()))
    refs = list(map(json.loads, checked(root / "manifest.jsonl", REFERENCES).splitlines()))
    require(len({r["id"] for r in items}) == len(items))
    records = [observations(lab, scores, name) for name in HEADS]
    lines = []
    for item, ref, *obs in zip(items, refs, *records, strict=True):
        require(set(item) == FIELDS and item == {k: ref[k] for k in FIELDS}
                and ref["blank"] == (not ref["words"]))
        lines.append(geometry(item, obs))
    return lines, refs, scores["metrics"]


def decisions(line):
    """Direct heads, unfiltered union, whole-line zero-cut baseline and one candidate."""
    extent, gaps, parent = line.extent, line.gaps, line.parent
    wide = any(p >= 0 and 10*(b-a) >= 3*(extent[3]-extent[1])
               for (a, b), p in zip(gaps, parent, strict=True))
    return dict(parent=parent, replay=line.replay, narrow=line.narrow,
                union=[max(p, n) for p, n in zip(parent, line.narrow, strict=True)],
                whole=parent if wide else line.narrow,
                context=route(extent, gaps, parent, line.narrow))


def counts(boxes, line, logits):
    """Match each distinct reference gap midpoint as in eval/boundary_trial.cuts."""
    spaces = [u[2] + v[0] for u, v in zip(boxes, boxes[1:])]
    possible, selected = set(), set()
    cuts = 0
    for (a, b), value in zip(line.gaps, logits, strict=True):
        match = next((i for i, mid in enumerate(spaces) if 2*a <= mid < 2*b), None)
        if match is not None:
            possible.add(match)
        if value >= 0:
            cuts += 1
            if match is not None:
                selected.add(match)
    exact = bool(boxes) == bool(line.extent) and cuts == len(spaces) == len(selected)
    return dict(images=1, blank=int(not boxes), blank_correct=int(not boxes and not line.extent),
                no_mask=int(bool(boxes) and not line.extent), partition=int(exact),
                spaces=len(spaces), possible=len(possible), cuts=cuts, correct_cuts=len(selected),
                extra_cuts=cuts - len(selected), missed_cuts=len(spaces) - len(selected))


def summarize(lines, refs, archived):
    stats = defaultdict(lambda: defaultdict(Counter))
    paired = defaultdict(Counter)
    groups = set()
    for line, ref in zip(lines, refs, strict=True):
        calls = decisions(line)
        boxes = [w["box"] for w in ref["words"]]
        groups.add(ref["group"])
        section = ("blank" if not boxes else "single") if len(boxes) < 2 else ref["spacing"]
        scores = {key: counts(boxes, line, values) for key, values in calls.items()}
        for key, values in scores.items():
            for scope in ("all", section, "words_" + str(len(boxes))):
                stats[scope][key].update(values)
            if boxes:
                stats["positive"][key].update(values)
            if key != "context":
                before, after = values["partition"], scores["context"]["partition"]
                changed = any((x >= 0) != (y >= 0)
                              for x, y in zip(calls[key], calls["context"], strict=True))
                paired[key].update(gain=int(after > before), loss=int(after < before), changed=int(changed))
    for key in HEADS:
        old = archived["robust-" + key]["all"]
        require(all(v == old[k] for k, v in stats["all"][key].items()
                    if k not in ("partition", "missed_cuts")))
    return dict(usage="synthetic development only, no OCR estimates", groups=len(groups),
                gaps=sum(len(line.gaps) for line in lines), metrics=stats, context_vs=paired)


def decision_time(lines):
    """CPU selection cost only, using precomputed head lists in batches of 32."""
    batches = []
    for start in range(0, len(lines), 32):
        samples = lines[start:start+32]
        args = (samples, [v for line in samples for v in line.parent],
                [v for line in samples for v in line.narrow])
        require(route_batch(*args) == [v for line in samples for v in decisions(line)["context"]])
        batches.append(args)
    elapsed = []
    for _ in range(9):
        t = perf_counter_ns()
        for args in batches:
            route_batch(*args)
        elapsed.append(perf_counter_ns() - t)
    return median(elapsed) / len(lines) / 1000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    lines, refs, archive = load(args.lab)
    report = summarize(lines, refs, archive)
    if args.time:
        report["selection_only_median_us_per_line"] = decision_time(lines)
    print(json.dumps(report, allow_nan=False, sort_keys=True))
