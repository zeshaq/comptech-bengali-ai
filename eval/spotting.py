"""Score native line quads and two blind OCR rereads on the frozen spotting development pages."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re

from PIL import Image

from gcer import levenshtein_ops, norm, seg
from score_ocr_lines import bench, load_run, read_rows
from spotting_pages import write

MANIFEST = "e6fa15dfe12ef324eb5a1e02482f075d15cefe59f018ae681d21ec54e44bf373"
REFERENCES = "d19bafc8564febc4c8b57c522dde1d6a7e4a50b66d22d25cbe5f1763c269279e"
LOC = re.compile(r"<\|LOC_(0|[1-9][0-9]{0,2}|1000)\|>")


def side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def parse(raw, width, height, truncated):
    """Consume the complete payload or return zero lines and one failure code."""
    if truncated:
        return [], "cap"
    lines = []
    rest = raw.strip()
    while rest:
        start = rest.find("<|")
        if start < 0:
            return [], "syntax"
        text = rest[:start].strip()
        if not text or len(text.splitlines()) != 1 or "<" in text or ">" in text:
            return [], "syntax"
        numbers = []
        for _ in range(8):
            found = LOC.match(rest, start)
            if not found:
                return [], "syntax"
            numbers.append(int(found[1]))
            start = found.end()
        q = list(zip(numbers[::2], numbers[1::2]))
        a, b, c, d = q
        # These near-horizontal lines have a unique top-left corner. Do
        # the orientation tests in integers, before any pixel rounding.
        sums = [x * width + y * height for x, y in q]
        if (not (a[0] < b[0] and d[0] < c[0] and a[1] < d[1] and b[1] < c[1])
                or sums[0] >= min(sums[1:])
                or any(side(q[i - 2], q[i - 1], q[i]) <= 0 for i in range(4))):
            return [], "geometry"
        lines.append(dict(text=text, quad=[(x * width / 1000, y * height / 1000) for x, y in q]))
        rest = rest[start:].lstrip()
    return lines, None


def area(poly):
    return abs(sum(side(poly[0], poly[i - 1], poly[i]) for i in range(2, len(poly)))) / 2


def iou(first, second):
    """Clip a convex subject polygon to the four interior half-planes, y down."""
    clipped = first
    for i, b in enumerate(second):
        a = second[i - 1]
        if not clipped:
            return 0.0
        original, clipped = clipped, []
        for j, end in enumerate(original):
            start = original[j - 1]
            u, v = side(a, b, start), side(a, b, end)
            if (u >= 0) != (v >= 0):
                weight = u / (u - v)
                clipped.append(tuple(x + weight * (y - x) for x, y in zip(start, end)))
            if v >= 0:
                clipped.append(end)
    overlap = min(area(clipped), area(first), area(second))
    return overlap / (area(first) + area(second) - overlap)


def match(overlaps):
    """Maximize cardinality, then summed IoU, then prefer earlier indices. Text is unavailable."""
    # At most six reference regions per page. Update from the previous state
    # only, so a proposed line can never be assigned to two references.
    states = {0: (0.0, ())}
    for i, row in enumerate(overlaps):
        updated = states.copy()
        for used, (score, pairs) in states.items():
            for j, value in enumerate(row):
                bit = 1 << j
                if used & bit or value < 0.5:
                    continue
                option = (score - value, pairs + ((i, j),))
                key = used | bit
                if key not in updated or option < updated[key]:
                    updated[key] = option
        states = updated
    return min(states.values(), key=lambda s: (-len(s[1]), *s))[1]


def crop_bounds(quad, width, height):
    x, y = zip(*quad)
    margin = (max(y) - min(y)) * .10
    return (max(0, math.floor(min(x) - margin)), max(0, math.floor(min(y) - margin)),
            min(width, math.ceil(max(x) + margin)), min(height, math.ceil(max(y) + margin)))


def cases(root, run):
    folder = root / "inputs"
    labels = (root / "refs.json").read_bytes()
    if (sha256(labels).hexdigest() != REFERENCES
            or sha256((folder / "manifest.jsonl").read_bytes()).hexdigest() != MANIFEST):
        raise ValueError("Unrecognized spotting fixture")
    summary, rows = load_run(run, bench.load_records(folder), spotting=True)
    pages = []
    for ref, row in zip(json.loads(labels), rows, strict=True):
        if ref["id"] != row["id"]:
            raise ValueError("Out-of-order reference")
        lines, error = parse(row["raw_hyp"], ref["width"], ref["height"], row["truncated"])
        pages.append(dict(ref, detected=lines, error=error, nonempty=bool(row["hyp"]),
                          raw_nonempty=bool(row["raw_hyp"])))
    return summary, rows, pages


def crops(root, pages, output=None):
    """Rebuild predictions and controls deterministically, even when their pixels coincide."""
    if output is not None:
        path = output.resolve()
        if any((folder / ".git").exists() for folder in (path, *path.parents)):
            raise ValueError("Choose storage outside Git")
        output.mkdir(mode=0o700)
    manifest, joins = [], []
    for p, page in enumerate(pages):
        with Image.open(root / "inputs" / (page["id"] + ".png")) as image:
            if image.size != (page["width"], page["height"]):
                raise ValueError("Inconsistent page dimensions")
            for group in ("detected", "lines"):
                for i, line in enumerate(page[group]):
                    box = crop_bounds(line["quad"], *image.size)
                    stream = BytesIO()
                    image.crop(box).save(stream, format="PNG")
                    data = stream.getvalue()
                    digest = sha256(data).hexdigest()
                    key = sha256(f"{page['id']} {group} {i} {box} {digest}".encode()).hexdigest()
                    record = dict(id=key, img=key + ".png", image_sha256=digest)
                    manifest.append(record)
                    joins.append((p, group, i))
                    if output is not None:
                        write(output / record["img"], data)
    if output is not None:
        write(output / "manifest.jsonl", "".join(json.dumps(r) + "\n" for r in manifest).encode())
    return manifest, joins


def measure(page):
    truth, detected = page["lines"], page["detected"]
    overlaps = [[iou(p["quad"], r["quad"]) for r in truth] for p in detected]
    pairs = match(overlaps)
    seen = {i for i, _ in pairs}
    ordered = [j for _, j in pairs]
    n, k = len(truth), len(pairs)
    metrics = Counter(pages=1, references=n, predicted=len(detected), matches=k,
                      misses=n - k, extras=len(detected) - k, errors=int(bool(page["error"])),
                      blank_raw_nonempty=int(not truth and page["raw_nonempty"]),
                      blank_nonempty=int(not truth and page["nonempty"]),
                      blank_abstained=int(not truth and not page["nonempty"] and not page["error"]),
                      empty_positive=int(n > 0 and not page["nonempty"]),
                      duplicates=sum(i not in seen and max(row, default=0) >= .5
                                     for i, row in enumerate(overlaps)),
                      iou_sum=sum(overlaps[i][j] for i, j in pairs),
                      order_pairs=k * (k - 1) // 2,
                      inversions=sum(prev > j for i, j in enumerate(ordered) for prev in ordered[:i]))
    if page["error"]:
        metrics[page["error"]] += 1
    if not truth:
        return metrics
    refs = [norm(line["ref"]) for line in truth]
    text = seg(" ".join(refs))
    metrics.update(text_pages=1, g_ref=len(text))
    for name, lines, assignments in (("native", detected, pairs), ("reread", detected, pairs),
                                      ("control", truth, tuple(enumerate(range(n))))):
        field = "text" if name == "native" else "hyp"
        hyps = [norm(line[field]) for line in lines]
        caps = {i for i, line in enumerate(lines) if name != "native" and line["truncated"]}
        correct = sum(i not in caps and hyps[i] == refs[j] for i, j in assignments)
        metrics[name + "_exact"] = correct
        if name != "native":
            metrics[name + "_caps"] = len(caps)
            metrics[name + "_empty"] = sum(not h for h in hyps)
        metrics[name + "_pages"] = int(correct == n == len(lines)
                                        and [j for _, j in assignments] == list(range(n)))
        metrics[name + "_g_err"] = levenshtein_ops(text, seg(norm(" ".join(hyps))))[0]
    return metrics


def score(root, spotting, reread):
    first, rows, pages = cases(root, spotting)
    manifest, joins = crops(root, pages)
    second, answers = load_run(reread, manifest, allow_experiment=True)
    if (first.get("gpu") != "NVIDIA L40S" or not first.get("gpu_uuid")
            or any(first[k] != second[k] for k in ("repo", "revision", "batch_size", "gpu", "gpu_uuid"))
            or "decode_experiment" in second):
        raise ValueError("Expected a matched ordinary-cache crop run")
    times = read_rows(reread / "batches.jsonl")
    usage = defaultdict(Counter)
    usage["page"].update(calls=len(rows), prompt=sum(r["prompt_tokens"] for r in rows),
                         generated=first["tokens"], seconds=first["seconds"])
    for (p, group, i), row, timing in zip(joins, answers, times, strict=True):
        pages[p][group][i].update(hyp=row["hyp"], truncated=row["truncated"])
        usage["reread" if group == "detected" else "control"].update(
            calls=1, prompt=row["prompt_tokens"], generated=row["tokens"],
            caps=int(row["truncated"]), seconds=timing["seconds"])
    metrics = defaultdict(Counter)
    for page in pages:
        result = measure(page)
        metrics[page["kind"]].update(result)
        metrics["all"].update(result)
    keys = ("input_sha256", "peak_allocated_mib", "peak_reserved_mib", "batch_p95_seconds", "load_seconds")
    return dict(revision=first["revision"], gpu_uuid=first["gpu_uuid"], runtime=usage, metrics=metrics,
                memory=[{k: run[k] for k in keys} for run in (first, second)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("spotting", type=Path)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--prepare", type=Path, help="Write a fresh anonymous crop manifest and PNGs")
    task.add_argument("--score", type=Path, help="Directory containing ordinary OCR predictions on all crops")
    args = parser.parse_args()
    if args.prepare:
        _, _, pages = cases(args.fixtures, args.spotting)
        records, _ = crops(args.fixtures, pages, args.prepare)
        print(json.dumps(dict(crops=len(records))))
    else:
        print(json.dumps(score(args.fixtures, args.spotting, args.score), indent=2))
