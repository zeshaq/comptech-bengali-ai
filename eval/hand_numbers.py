"""Freeze six trained models, then join prediction IDs and compute private field diagnostics."""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import file_digest
import argparse
import json
import math
import os
from pathlib import Path
import random
import re

from gcer import levenshtein_ops


ARMS = ("plain", "varied")
SEEDS = (1217, 1218, 1219)
ORDER = ("plain-1217", "varied-1217", "varied-1218", "plain-1218", "plain-1219", "varied-1219")
DIGITS = "০১২৩৪৫৬৭৮৯"
VIEWS = ("normal", "faint", "small", "blank")
VERSION = "hand-numbers-crnn-v1"
SRC = "8640bf343ac4c64cd21e1c2c317b03542b66bfce2a71dd5652344dd04d5b7099"
TRAINER = "7e2898a04284478316a39954ffc74017b90bbf5e791e5f37c7161e4ba085bcba"
LOADER = "0d352f32919498923c8713f619adcb360b92bbf24852a5324bdd25b1e3b0c597"
TRAIN = "dc2918f1b32d809cc57ae445823f5dd3d51626e5a6a0592d82003301d0f48a3a"
PANELS = {
    "transfer": (2280, "hand46-transfer",
                 "a83fd9ef1fed3808e81ac5dfc139d18fca4796eba3f27c057cfb0124f0cee422",
                 "7d7d204ce8bf6d6c25a0ea2a9a69dfdc73f1ce1845034b8512c3b9499d10e3ee"),
    "bps": (328, "bps-fields20",
            "7ff02a6ff3e0f64bf652a2cd493744e450009bfcd6063a109eea10d3640814c0",
            "ec6010bc1f6b91099d7c7ce520b333bd73f7e244867644ccb57dec26c0ba9e5b"),
    "negative": (256, "hand46-negative",
                 "e7ca30324f5bbb2f629b706b042069eb70f2f2fefbbdd1971115daafc8068173",
                 "6e7e998f445173167edd5ea79c7c79508436d8baeb9980d6d4f1fcc2da97381a")
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Missing regular file")
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def files(root, tag, names):
    report = root / (tag + ".hashes")
    expected = {name: digest(root / tag / name) for name in names}
    check(not report.is_symlink() and not (root / tag).is_symlink() and
          report.read_text().splitlines() == [v+"  "+k for k, v in expected.items()],
          "Host digests do not match")
    return expected


def training(root):
    stamps, pins, records = [], {}, {}
    for tag in ORDER:
        sums = files(root, tag, ("field.safetensors", "training.json"))
        r = json.loads((root / tag / "training.json").read_bytes())
        pins[tag] = dict(weights=sums["field.safetensors"], training=sums["training.json"])
        check(r["version"] == VERSION and r["weights"] == pins[tag]["weights"]
              and f"{r['arm']}-{r['seed']}" == tag and r["training_code"] == TRAINER
              and r["env"]["torch"] == "2.8.0+cu128" and "L40S" in r["env"]["device"]
              and r["env"]["source"] == SRC and r["train_pin"] == TRAIN, "Unexpected training")
        check((r["steps"], r["n"], r["batch"], r["warmup"], r["peak_lr"], r["params"])
              == (4496, 71936, 256, 240, .0015, 599571)
              and r["scales"] == [1.]*5 + [.8, .8, .6, .6, .4], "Unexpected schedule")
        check(len(r["epochs"]) == 16 and all(e["epoch"] == i and e["steps"] == i*281
              and positive(e["seconds"]) and math.isfinite(e["loss"])
              for i, e in enumerate(r["epochs"], 1)), "Incomplete training")
        check(positive(r["seconds"]) and r["seconds"] < r["elapsed"]
              and math.isclose(r["fields_per_second"]*r["seconds"], 71936*16)
              and 0 < r["peak_allocated"] <= r["peak_reserved"], "Bad training telemetry")
        records[tag] = r
        stamps.append(datetime.fromisoformat(r["start"]).timestamp())
    check(all(b-a >= records[tag]["seconds"] for tag, a, b in zip(ORDER[:-1], stamps[:-1],
                                                                 stamps[1:], strict=True)), "Order")
    check(len({p["weights"] for p in pins.values()}) == 6 and
          all(r["env"] == records[ORDER[0]]["env"] for r in records.values()), "Model identity")
    for key in ("init", "plan"):
        check(len({r[key] for r in records.values()}) == 3 and
              all(records[f"plain-{s}"][key] == records[f"varied-{s}"][key] for s in SEEDS),
              "Unpaired initial state or transforms")
    return dict(models=pins, version=VERSION, source=SRC, reader=LOADER), records


def seal(root):
    lock, _ = training(root)
    path = root / "models.lock"
    with path.open("x") as dst:
        dst.write(json.dumps(lock, sort_keys=True) + "\n")
    return digest(path)


def reference(root, panel):
    n, folder, blind, truth = PANELS[panel]
    base = root / folder
    images = base / "inputs"
    index = images / "manifest.jsonl"
    ref = base / ("refs.json" if panel == "bps" else "manifest.jsonl")
    check(digest(ref) == truth and digest(index) == blind, "Changed panel")
    rows = json.loads(ref.read_bytes()) if panel == "bps" else list(map(json.loads, ref.read_bytes().splitlines()))
    items = [json.loads(line) for line in index.read_bytes().splitlines()]
    check(len(items) == n and len({item["id"] for item in items}) == n, "Panel size")
    for item, label in zip(items, rows, strict=True):
        check(digest(images / item["img"]) == item["image_sha256"] == item["id"] == label["id"],
              "Unmatched field")
        if panel == "bps":
            label.update(group=(label["sheet"], label["kind"]), label=label["ref"])
    return rows


def join(refs, paths):
    seen = set()
    for ref, row in zip(refs, paths, strict=True):
        score = row["ctc"]
        check(set(row) == {"id", "hyp", "ctc"} and row["id"] == ref["id"] and row["id"] not in seen
              and type(score) in (float, int) and 0. <= score <= 1. and type(row["hyp"]) is str
              and len(row["hyp"]) <= 72 and set(row["hyp"]) <= set(DIGITS), "Invalid prediction")
        seen.add(row["id"])
        yield ref, row["hyp"], score


def portions(text):
    yield "all"
    yield f"length_{len(text)}"
    if len(text) > 1 and text.startswith("০"):
        yield "leading"
    if len(set(text)) != len(text):
        yield "repeated"
    if any(a == b for a, b in zip(text, text[1:])):
        yield "adjacent"


def fields(rows):
    grouped = defaultdict(dict)
    for ref, hyp, score in rows:
        view, group = ref["view"], ref["group"]
        check(view in VIEWS and view not in grouped[group], "Unexpected group")
        grouped[group][view] = (ref["label"], hyp, score)
    totals, flags = defaultdict(Counter), {}
    for group, views in sorted(grouped.items()):
        check(set(views) == set(VIEWS), "Incomplete form")
        label = views["normal"][0]
        check(1 <= len(label) <= 6 and set(label) <= set(DIGITS), "Invalid target")
        outcomes = {}
        for view, (ref, hyp, p) in views.items():
            check(ref == ("" if view == "blank" else label), "Unpaired views")
            ok = hyp == ref
            outcomes[view] = ok
            counts = dict(n=1, exact=int(ok), empty=int(not hyp), high=int(p >= .99),
                          high_wrong=int(p >= .99 and not ok), digits=len(ref),
                          edits=levenshtein_ops(ref, hyp)[0],
                          leading_drop=int(ref.startswith("০") and len(ref) > 1 and hyp == ref[1:]))
            for key in portions(label):
                totals[key + "." + view].update(counts)
                if view != "blank":
                    totals[key + ".positive"].update(counts)
        outcomes["complete"] = all(outcomes.values())
        outcomes["three"] = all(outcomes[v] for v in VIEWS[:-1])
        for key in portions(label):
            totals[key].update(n=1, complete=int(outcomes["complete"]), three=int(outcomes["three"]))
        flags[group] = outcomes
    return dict(totals), flags


def negatives(rows):
    totals = defaultdict(Counter)
    for ref, hyp, p in rows:
        kind = ref["kind"]
        row = dict(n=1, nonempty=int(bool(hyp)), high_nonempty=int(bool(hyp) and p >= .99))
        if kind in ("mixed", "ascii"):
            row["value_preserved"] = int(hyp == "".join(DIGITS[int(c)] for c in ref["label"]))
        for scope in [kind, kind+"."+ref["view"]] + (["negative"] if kind != "mixed" else []):
            totals[scope].update(row)
    return dict(totals)


def compare(flags, resample=False):
    """Each draw keeps the three seed pairs and all four images for a form."""
    first = flags[ORDER[0]]
    check(first and all(flags[tag].keys() == first.keys() for tag in ORDER), "Unmatched groups")
    report = {}
    for view in (*VIEWS, "three", "complete"):
        deltas = Counter()
        by_seed = {}
        for s in SEEDS:
            a, b = (flags[f"{arm}-{s}"] for arm in ARMS)
            changes = {g: int(b[g][view])-int(a[g][view]) for g in first}
            by_seed[s] = dict(gains=sum(v == 1 for v in changes.values()),
                              losses=sum(v == -1 for v in changes.values()))
            deltas.update(changes)
        factor = 100 / (len(first) * len(SEEDS))
        stats = dict(seeds=by_seed, groups=len(first), delta_points=sum(deltas.values())*factor)
        if resample and view == "complete":
            rng = random.Random(1217)
            v = [deltas[k] for k in sorted(first)]
            draws = sorted(sum(rng.choices(v, k=len(v))) * factor for _ in range(10000))
            stats["interval"] = [draws[249], draws[9749]]
        report[view] = stats
    return report


def score(root, pin):
    model_dir = root / "hand46"
    lock, records = training(model_dir)
    lockfile = model_dir / "models.lock"
    check(digest(lockfile) == pin and json.loads(lockfile.read_bytes()) == lock, "Changed lock")
    refs = {key: reference(root, key) for key in PANELS}
    results = {}
    paired = defaultdict(dict)
    fitted, env = {}, None
    finished = max(datetime.fromisoformat(r["start"]).timestamp()+r["seconds"] for r in records.values())
    for tag in ORDER:
        preds = model_dir / "reads"
        hashes = files(preds, tag, ("summary.json", *(p+".jsonl" for p in PANELS)))
        record = json.loads((preds / tag / "summary.json").read_bytes())
        runtime = (record["env"], record["pillow"], record["numpy"])
        env = env or runtime
        check(runtime == env and record["env"] == records[tag]["env"] and record["tag"] == tag
              and record["pins"] == lock["models"][tag] and record["lock"] == pin
              and record["version"] == VERSION and record["batch"] == 128 and positive(record["load_seconds"])
              and record["loader"] == LOADER and set(record["data"]) == set(PANELS), "Inference identity")
        result = dict(sha256=hashes, measurements=record["data"], load=record["load_seconds"])
        for panel, (n, _, blind, _) in PANELS.items():
            item = record["data"][panel]
            file = preds / tag / (panel + ".jsonl")
            ts = datetime.fromisoformat(item["start"]).timestamp()
            check(ts > finished and item["n"] == n and item["inputs"] == blind
                  and item["predictions"] == hashes[file.name] and positive(item["preparation_seconds"])
                  and 0 < item["peak_allocated"] <= item["peak_reserved"]
                  and len(item["batches"]) == math.ceil(n/128) and all(map(positive, item["batches"])),
                  "Inference timing or workload")
            finished = ts + sum(item["batches"])
            check(re.fullmatch(r"[a-f0-9]{64}", item["fitted"]) and
                  fitted.setdefault(panel, item["fitted"]) == item["fitted"], "Changed fit")
            rows = join(refs[panel], map(json.loads, file.read_bytes().splitlines()))
            if panel == "negative":
                result[panel] = negatives(rows)
            else:
                result[panel], paired[panel][tag] = fields(rows)
                check(len(paired[panel][tag]) == n//4, "Bad group count")
        results[tag] = result
    timing = {tag: {k: r[k] for k in ("seconds", "elapsed", "fields_per_second", "peak_allocated",
                                       "peak_reserved", "params")} for tag, r in records.items()}
    return dict(lock=pin, training=timing, runs=results, pillow=env[1], numpy=env[2],
                comparison={p: compare(values, p == "transfer") for p, values in paired.items()})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("seal", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    if args.action == "seal":
        print(seal(args.root / "hand46"))
    else:
        print(json.dumps(score(args.root, args.pin), sort_keys=True, allow_nan=False, indent=2))
