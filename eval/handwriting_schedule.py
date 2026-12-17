"""Offline batch-8 scheduling study on exactly 499 verified BN-HTRd development lines."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import time

SOURCE = "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521"
ORDERS = {
    "original": "8f970e7d0c43e80a385199f835942562174de5c3b494c90882c4769a4f0d5168",
    "geometry": "85ed7f3025b397bd50e2e6e044066c1b273edbd2a46c7b0f5b4b6b4eec860b00",
}
SIZE = 8
CONTROL = "original-dynamic"
ALTERNATIVES = ("original-graph", "geometry-dynamic", "geometry-graph")


def digest(data):
    return sha256(data).hexdigest()


def chunks(items, n=SIZE):
    for i in range(0, len(items), n):
        yield items[i:i+n]


def schedule(sizes):
    """Group similar shapes using only pixel dimensions. Keep original order for ties."""
    area = [w * h for w, h in sizes]
    aspect = [Fraction(w, h) for w, h in sizes]
    ranked = sorted(range(len(sizes)), key=area.__getitem__, reverse=True)
    batches = []
    for block in chunks(ranked, 64):
        batches.extend(chunks(sorted(block, key=aspect.__getitem__, reverse=True)))
    # Warm the static cache with a large batch. A partial batch always comes last.
    batches.sort(key=lambda b: (len(b), max(area[i] for i in b)), reverse=True)
    return [i for batch in batches for i in batch]


def blind(sha):
    return dict(id=sha, img=sha + ".jpg", image_sha256=sha)


def encode(rows):
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def source_rows(source):
    from score_ocr_lines import bench

    if digest((source / "manifest.jsonl").read_bytes()) != SOURCE:
        raise ValueError("unexpected validation revision")
    rows = bench.load_records(source)
    if len(rows) != 499 or len({row["image_sha256"] for row in rows}) != len(rows):
        raise ValueError("missing or duplicate line")
    return rows


def plan(source, out):
    from PIL import Image

    labels = source_rows(source)
    started = time.perf_counter()
    sizes = []
    for row in labels:
        with Image.open(source / row["img"]) as img:
            if (img.format != "JPEG" or [(name, len(data)) for name, data in img.applist] != [("APP0", 14)]
                    or not img.applist[0][1].startswith(b"JFIF\x00")):
                raise ValueError("expected basic JFIF with no embedded metadata")
            sizes.append(img.size)
    headers = time.perf_counter() - started
    started = time.perf_counter()
    order = schedule(sizes)
    sorting = time.perf_counter() - started
    out.mkdir(mode=0o700)
    for name, indices in (("original", list(range(len(labels)))), ("geometry", order)):
        payload = encode([blind(labels[i]["image_sha256"]) for i in indices])
        if digest(payload) != ORDERS[name]:
            raise ValueError("schedule changed")
        (out / (name + ".jsonl")).write_bytes(payload)
        costs = {}
        for key, f in (("area", lambda w, h: w*h), ("aspect", lambda w, h: w/h), ("width", lambda w, h: w)):
            costs[key] = sum(len(group) * max(f(*sizes[i]) for i in group) for group in chunks(indices))
        print(name, digest(payload), costs)
    print("header seconds", headers, "sorting seconds", sorting)


def read_plan(folder):
    plans = {}
    for name, expected in ORDERS.items():
        payload = (folder / (name + ".jsonl")).read_bytes()
        if digest(payload) != expected:
            raise ValueError("unexpected or changed anonymous order")
        plans[name] = list(map(json.loads, payload.splitlines()))
    return plans


def stage(images, orders, out):
    """Host-side staging from existing JPEGs. No label manifest, Pillow or GPU needed."""
    plans = read_plan(orders)
    wanted = {r["id"] for r in plans["original"]}
    out.mkdir(mode=0o700)
    original = out / "original"
    geometry = out / "geometry"
    for folder in (original, geometry):
        folder.mkdir(mode=0o700)
    for path in images.glob("*.jpg"):
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected regular JPEGs")
        data = path.read_bytes()
        key = digest(data)
        if key not in wanted:
            raise ValueError("unknown or duplicate source")
        wanted.remove(key)
        name = key + ".jpg"
        (original / name).write_bytes(data)
        (geometry / name).hardlink_to(original / name)
    if wanted:
        raise ValueError("missing source")
    for name, rows in plans.items():
        (out / name / "manifest.jsonl").write_bytes(encode(rows))


def align(rows, ids):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() != set(ids) or len(ids) != len(rows):
        raise ValueError("predictions differ from the fixed line set")
    return [indexed[key] for key in ids]


def digits(text):
    return "".join(c for c in text if c.isdecimal())


def measure(refs, rows, baseline):
    from gcer import levenshtein_ops, seg
    from hw_score import hn

    totals = Counter()
    for ref, row, base in zip(refs, rows, baseline, strict=True):
        truth, hyp, prev = hn(ref["ref"]), hn(row["hyp"]), hn(base["hyp"])
        target, predicted, original = digits(ref["ref"]), digits(row["raw_hyp"]), digits(base["raw_hyp"])
        values = list(map(int, predicted))
        units = seg(truth)
        totals.update(n=1, g_err=levenshtein_ops(units, seg(hyp))[0], g_ref=len(units),
                      exact=int(hyp == truth), gained=int(hyp == truth and prev != truth),
                      lost=int(hyp != truth and prev == truth),
                      changed_raw=int(row["raw_hyp"] != base["raw_hyp"]),
                      changed_normalized=int(hyp != prev),
                      digit_refs=int(bool(target)), digit_errors=int(bool(target) and predicted != target),
                      digit_value_errors=int(bool(target) and values != list(map(int, target))),
                      invented_digits=int(not target and bool(predicted)),
                      changed_digits=int(predicted != original),
                      changed_values=int(values != list(map(int, original))))
    return dict(totals, ger=round(100 * totals["g_err"] / totals["g_ref"], 3))


def slots(rows):
    # A finished row stays padded until the longest response in its batch ends.
    return {key: sum(len(group) * max(r[key] for r in group) for group in chunks(rows))
            for key in ("prompt_tokens", "tokens")}


def load(folder, tag, plans, ids):
    from score_ocr_lines import bench, load_run

    order, mode = tag.split("-")
    meta, rows = load_run(folder / "run", plans[order], allow_experiment=True)
    fields = {"id", "img", "image_sha256", "engine", "revision", "hyp", "raw_hyp",
              "prompt_tokens", "tokens", "truncated"}
    if any(set(row) != fields for row in rows):
        raise ValueError("unexpected prediction fields")
    model = bench.MODELS["v1"]
    experiment = meta.get("decode_experiment", {})
    if ((meta["repo"], meta["revision"]) != (model.repo, model.revision)
            or meta["batch_size"] != SIZE or meta["gpu"] != "NVIDIA L40S" or not meta.get("gpu_uuid")
            or experiment.get("strategy", "dynamic") != mode):
        raise ValueError("wrong model, device, batch size or cache mode")
    memory = [meta[k] for k in ("peak_allocated_mib", "peak_reserved_mib")]
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in memory) or not 0 < memory[0] <= memory[1]:
        raise ValueError("invalid allocator measurements")
    return meta, rows, align(rows, ids)


def compare(source, orders, results, aligned):
    refs = source_rows(source)
    ids = [row["image_sha256"] for row in refs]
    plans = read_plan(orders)
    if plans["original"] != [blind(key) for key in ids] or align(plans["geometry"], ids) != plans["original"]:
        raise ValueError("order does not preserve the original images")
    trials = {key: load(results / key, key, plans, ids) for key in (CONTROL, *ALTERNATIVES)}
    fastest = max(ALTERNATIVES, key=lambda key: trials[key][0]["images_per_second"])
    for order in ORDERS:
        # A graph uses a different KV cache than the dynamic baseline. Reproduce
        # any differences with uncaptured static decode under exactly the same order.
        key = order + "-static"
        if trials[order + "-dynamic"][1] != trials[order + "-graph"][1] or (results / key).exists():
            trials[key] = load(results / key, key, plans, ids)
    for key in (fastest, CONTROL):
        trials["repeat-" + key] = load(results / ("repeat-" + key), key, plans, ids)
    if len({meta["gpu_uuid"] for meta, _, _ in trials.values()}) != 1:
        raise ValueError("device changed")
    baseline = trials[CONTROL][2]
    fixed = [r["id"] for r in plans["geometry"]]
    report = dict(fastest_alternative=fastest, scheduled_control_slots=slots(align(baseline, fixed)))
    for name, (meta, raw, restored) in trials.items():
        key = name.removeprefix("repeat-")
        order, mode = key.split("-")
        item = {k: meta[k] for k in ("n", "tokens", "seconds", "generate_seconds", "images_per_second",
                                     "batch_p50_seconds", "batch_p95_seconds", "peak_allocated_mib",
                                     "peak_reserved_mib", "empty", "truncated")}
        item["prompt_tokens"] = sum(r["prompt_tokens"] for r in raw)
        item["padded"] = slots(raw)
        item["decode_steps"] = sum(max(r["tokens"] for r in group) - 1 for group in chunks(raw))
        item["quality"] = measure(refs, restored, baseline)
        if "decode_experiment" in meta:
            item["decode_experiment"] = meta["decode_experiment"]
        if mode == "graph":
            reference = order + ("-static" if order + "-static" in trials else "-dynamic")
            item["graph_control"] = reference
            item["different_control_rows"] = sum(a != b for a, b in zip(restored, trials[reference][2], strict=True))
        if name != key:
            item["different_repeat_rows"] = sum(a != b for a, b in zip(restored, trials[key][2], strict=True))
        report[name] = item
    # Keep the actual decoded strings and token counts intact, in original order.
    # No original filenames, writer IDs or labels go into these private copies.
    aligned.mkdir(mode=0o700)
    for name, (_, _, restored) in trials.items():
        (aligned / (name + ".jsonl")).write_bytes(encode(restored))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, keys in (("plan", ("source", "orders")), ("stage", ("images", "orders", "output")),
                       ("compare", ("source", "orders", "results", "aligned"))):
        command = commands.add_parser(name)
        for key in keys:
            command.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        plan(args.source, args.orders)
    elif args.action == "stage":
        stage(args.images, args.orders, args.output)
    else:
        print(json.dumps(compare(args.source, args.orders, args.results, args.aligned), indent=2))


if __name__ == "__main__":
    main()
