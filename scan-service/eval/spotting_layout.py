"""Evaluate unchanged v3 and default v5 line crops on the frozen spotting pages."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import UUID

import cv2

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "eval")]
from layout_trial import coverage, segment, segment_v5
import spotting
from score_ocr_lines import bench, check_experiment, load_run, read_rows
from gcer import levenshtein_ops, norm, seg

METHODS = {"v3": (segment.segment_lines, segment.crops),
           "v5": (segment_v5.segment_lines_v5, segment_v5.crops_v5)}
CROPS = "36e8e7975af769b47f8699885dfb7e96e085d8e4a201e4baab82413aedb74695"


def pages(root):
    folder = root / "inputs"
    labels = (root / "refs.json").read_bytes()
    if (sha256(labels).hexdigest() != spotting.REFERENCES or
            sha256((folder / "manifest.jsonl").read_bytes()).hexdigest() != spotting.MANIFEST):
        raise ValueError("Unrecognized spotting fixture")
    for page, item in zip(json.loads(labels), bench.load_records(folder), strict=True):
        image = cv2.imread(str(folder / item["img"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if (page["id"] != item["id"] or image is None
                or image.shape[:2] != (page["height"], page["width"])):
            raise ValueError("Wrong page order or dimensions")
        yield page, image


def reconstruct(source):
    """Keep every occurrence. Bind the original polygon and deskewed box to its opaque ID."""
    cv2.setNumThreads(1)
    trials, records, files = [], [], {}
    for page, image in source:
        for method, (detect, cut) in METHODS.items():
            result = detect(image)
            lines = []
            for i, (line, crop) in enumerate(zip(result["lines"], cut(image, result), strict=True)):
                ok, png = cv2.imencode(".png", crop)
                if not ok:
                    raise ValueError("Crop encoding failed")
                data = png.tobytes()
                digest = sha256(data).hexdigest()
                join = [page["id"], method, i, float(result["angle"]), line, digest]
                key = sha256(json.dumps(join, sort_keys=True, allow_nan=False).encode()).hexdigest()
                records.append(dict(id=key, img=key + ".png", image_sha256=digest))
                files[key + ".png"] = data
                lines.append(dict(line, id=key))
            trials.append((method, page, lines))
    files["manifest.jsonl"] = "".join(json.dumps(r) + "\n" for r in records).encode()
    return trials, records, files


def stage(root, files, prepare):
    """Write a new private stage or require exact equality with the regenerated files."""
    folder = root / "inputs"
    if sha256(files["manifest.jsonl"]).hexdigest() != CROPS:
        raise ValueError("Changed detector output or crop encoding")
    if prepare:
        if any((p / ".git").exists() for p in (root.resolve(), *root.resolve().parents)):
            raise ValueError("Choose storage outside Git")
        root.mkdir(mode=0o700)
        folder.mkdir(mode=0o700)
        for name, data in files.items():
            spotting.write(folder / name, data)
        return
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != files.keys():
        raise ValueError("Changed crop inventory")
    for name, data in files.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise ValueError("Changed crop manifest or image files")


def measure(page, lines, readings=None):
    """Match without access to the transcription. Keep even unassigned crops in page GER."""
    refs = page["lines"]
    # Opposite corners of a tilted rectangle give its centre in the original image.
    regions = [dict(box=(*r["quad"][0], *r["quad"][2])) for r in refs]
    centers = coverage(lines, regions)
    if page["kind"] == "grid":
        centers["rows"] = len(regions) // 2
        centers["merged_rows"] = sum(bool(coverage(lines, regions[i:i + 2])["combined"])
                                     for i in range(0, len(regions), 2))
    overlaps = [[spotting.iou(line["poly"], r["quad"]) for r in refs] for line in lines]
    pairs = spotting.match(overlaps)
    used = {i for i, _ in pairs}
    order = [j for _, j in pairs]
    n, k = len(refs), len(pairs)
    counts = Counter(pages=1, references=n, predicted=len(lines), matches=k,
                     misses=n - k, extras=len(lines) - k, iou_sum=sum(overlaps[i][j] for i, j in pairs),
                     duplicates=sum(i not in used and max(row, default=0) >= .5
                                    for i, row in enumerate(overlaps)),
                     order_pairs=k * (k - 1) // 2,
                     inversions=sum(a > b for i, a in enumerate(order) for b in order[i + 1:]),
                     text_pages=int(n > 0), same_count=int(n > 0 and n == len(lines)),
                     blank_pages=int(not n), blank_detected=int(not n and bool(lines)))
    counts.update({"center_" + key: value for key, value in centers.items()})
    if readings is None:
        return counts
    rows = [readings[line["id"]] for line in lines]
    hyps = [norm(r["hyp"]) for r in rows]
    counts.update(caps=sum(r["truncated"] for r in rows), empty=sum(not h for h in hyps))
    if not n:
        counts.update(blank_raw_nonempty=int(any(r["raw_hyp"] for r in rows)),
                      blank_nonempty=int(any(hyps)))
        return counts
    truth = [norm(r["ref"]) for r in refs]
    correct = sum(not rows[i]["truncated"] and hyps[i] == truth[j] for i, j in pairs)
    text = seg(" ".join(truth))
    edits = levenshtein_ops(text, seg(norm(" ".join(hyps))))[0]
    counts.update(exact=correct, exact_pages=int(correct == n == len(lines) and order == list(range(n))),
                  empty_positive=int(not any(hyps)), g_ref=len(text), g_err=edits)
    return counts


def totals(trials, readings=None):
    result = {method: defaultdict(Counter) for method in METHODS}
    for method, page, lines in trials:
        stats = measure(page, lines, readings)
        for kind in ("all", page["kind"]):
            result[method][kind].update(stats)
    for groups in result.values():
        for stats in groups.values():
            if stats["g_ref"]:
                stats["ger_percent"] = round(100 * stats["g_err"] / stats["g_ref"], 3)
    return result


def score(trials, records, runs):
    report, devices = {}, set()
    methods = {line["id"]: method for method, _, lines in trials for line in lines}
    for model, directory in zip(("base", "v1"), runs, strict=True):
        info, rows = load_run(directory, records)
        batches = read_rows(directory / "batches.jsonl")
        check_experiment(info, rows, batches)  # Also pin versions, attention and warmup.
        snapshot = bench.MODELS[model]
        uid = info.get("gpu_uuid")
        if (info["repo"] != snapshot.repo or info["revision"] != snapshot.revision
                or info["batch_size"] != 1 or info["gpu"] != "NVIDIA L40S"
                or not isinstance(uid, str) or not UUID(uid).int):
            raise ValueError("Expected stock base and v1 singleton L40S runs")
        devices.add(uid)
        seen, differences, usage = {}, 0, defaultdict(Counter)
        for row, timing in zip(rows, batches, strict=True):
            outcome = tuple(row[k] for k in ("raw_hyp", "truncated", "tokens", "prompt_tokens"))
            differences += seen.setdefault(row["image_sha256"], outcome) != outcome
            usage[methods[row["id"]]].update(calls=1, prompt=row["prompt_tokens"],
                                             generated=row["tokens"], seconds=timing["seconds"])
        report[model] = dict(revision=info["revision"], calls=len(rows), distinct_inputs=len(seen),
                             repeat_differences=differences, usage=usage,
                             metrics=totals(trials, {row["id"]: row for row in rows}))
    if len(devices) != 1:
        raise ValueError("Different GPUs")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--score", type=Path, nargs=2, metavar=("BASE", "V1"))
    args = parser.parse_args()
    trials, records, files = reconstruct(pages(args.pages))
    stage(args.stage, files, prepare=not args.score)
    report = score(trials, records, args.score) if args.score else totals(trials)
    print(json.dumps(dict(manifest=CROPS, crops=len(records), results=report), indent=2))
