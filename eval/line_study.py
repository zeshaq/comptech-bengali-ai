"""Verify the original six line states, greedy decoding paths and paired tests."""
from collections import Counter
from datetime import datetime
from hashlib import file_digest
import argparse
import json
import math
import os
from pathlib import Path
import sys

if __package__:
    from . import line_pilot as pilot
else:
    import line_pilot as pilot

CODE = Path(__file__).resolve().parents[1]/"finetune/hand_lines"
sys.path.insert(0, str(CODE))
import order

SEEDS = (1217, 1218, 1219)
TAGS = ("logical-1217", "reordered-1217", "reordered-1218", "logical-1218",
        "logical-1219", "reordered-1219")
SOURCE = "5548d8325bd40ba955d31752b6d937bbc20a6b27af8e951ebde3439f6ceac777"
TRAINER = "4e9acb7efd818aef35c9e7d4f2f375949e9100d1bd6d52ed8eb2a54b9559a580"
LOADER = "564226ce906947cc02086ea7382d298ad6fe833dad2c16f51d0fba13946b0da6"
ORDERING = "69df9db0c1be00f6a67620cdcc0b1cb01613255e3ed90cd227eb2e14e7738f54"
FIT = "39eaf35f1c265c90ba6b6dfc8b808a1e6ead33b4c2ef5337dca51f35c0823810"
BLIND = "89d866af697ed8c7fab4355cee201bc3d50b1c4d8191fe2b086049f9790233d0"
VERSION = "bn-lines-crnn-v1"
check = pilot.check


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Missing file")
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def receipt(root, tag, files):
    location = root/tag
    host = root/(tag+".hashes")
    check(not location.is_symlink() and not host.is_symlink() and
          {p.name for p in location.iterdir()} == set(files.values()), "Invalid output folder")
    sums = {k: digest(location/name) for k, name in files.items()}
    check(host.read_text().splitlines() == [sums[k]+"  "+name for k, name in files.items()],
          "Host hashes do not match")
    return sums


def positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def lock(root):
    records, pins = {}, {}
    after, env = 0, None
    check(digest(Path(order.__file__)) == ORDERING and digest(CODE/"read_line.py") == LOADER and
          digest(CODE/"fit_line.py") == TRAINER and digest(CODE/"line_crnn.py") == SOURCE,
          "Runtime sources changed")
    for tag in TAGS:
        pin = receipt(root, tag, dict(weights="lines.safetensors", config="config.json", training="training.json"))
        report = json.loads((root/tag/"training.json").read_bytes())
        config = json.loads((root/tag/"config.json").read_bytes())
        check(all(report[k] == v for k, v in config.items()) and report["inputs"] == FIT and
              report["version"] == VERSION and report["trainer"] == TRAINER and report["weights"] == pin["weights"]
              and f"{report['arm']}-{report['seed']}" == tag, "Unbound training inputs")
        env = env or report["env"]
        check(env == report["env"] and env["source"] == SOURCE and env["order"] == ORDERING
              and env["torch"] == "2.8.0+cu128" and env["device"] == "NVIDIA L40S", "Runtime changed")
        check((report["n"], report["params"], report["batch"], report["peak_lr"],
               report["warmup_steps"], report["steps"]) == (11234, 6766725, 64, .0012, 537, 11456),
              "Unexpected schedule")
        start = datetime.fromisoformat(report["start"]).timestamp()
        check(after < start and positive(report["seconds"]) and report["elapsed"] > report["seconds"]
              and math.isclose(report["seconds"]*report["lines_per_second"], 11234*64)
              and 0 < report["peak_allocated"] <= report["peak_reserved"], "Training order or timing")
        after = start+report["seconds"]
        check(len(report["epochs"]) == 64 and all(r["epoch"] == i and r["steps"] == i*179
              and positive(r["loss"]) and positive(r["seconds"])
              for i, r in enumerate(report["epochs"], 1)), "Incomplete training")
        records[tag], pins[tag] = report, pin
    for key in ("init", "plan"):
        check(len({r[key] for r in records.values()}) == 3 and all(
            records[f"logical-{s}"][key] == records[f"reordered-{s}"][key] for s in SEEDS),
            "Mismatched random initialization, samples or augmentation")
    check(len({r["weights"] for r in records.values()}) == 6, "Missing unique state")
    return dict(version=VERSION, loader=LOADER, env=env, inputs=BLIND, models=pins), records, after


def trace(row, result, width, slot, arm):
    check(set(row) == {"bucket", "slot", "path", "malformed"} and row["bucket"] == width
          and row["slot"] == slot and type(row["path"]) is list and len(row["path"]) == width//4
          and all(type(v) is int and 0 <= v <= 164 for v in row["path"]), "Wrong raw path")
    prev, ids = None, []
    for token in row["path"]:
        if token != prev and token:
            ids.append(token)
        prev = token
    check(arm in ("logical", "reordered"), "Unknown ordering")
    values, n = (order.logical if arm == "logical" else order.decode)(ids)
    check(type(row["malformed"]) is int and n == row["malformed"]
          and result == dict(bucket=width, slot=slot, ids=values), "Path does not explain prediction")
    return n


def pooled(reports, scope):
    """Compute the same folder draw across all three paired seeds per selected folder."""
    folders = []
    for i in range(8):
        grouped = [reports[s][scope]["folders"][i] for s in SEEDS]
        metrics = []
        for arm in ("logical", "reordered"):
            total = Counter()
            for pair in grouped:
                total.update({k: v for k, v in pair[arm].items() if type(v) is int})
            metrics.append(total)
        folders.append((*metrics, Counter()))
    a, b = [sum((f[k] for f in folders), Counter()) for k in (0, 1)]
    change = pilot.summary(a, b, Counter())["paired"]["delta_pp"]
    return dict(delta_pp=change, bootstrap=pilot.intervals(folders))


def score(lab, pin):
    root = lab/"lines47"
    expected, training, after = lock(root)
    seal = root/"models.lock"
    check(digest(seal) == pin and json.loads(seal.read_bytes()) == expected, "Model set changed")
    refs = pilot.reference(lab)
    outputs, runs = {}, {}
    for tag in TAGS:
        dest = root/"reads"/tag
        sums = receipt(root/"reads", tag, dict(summary="summary.json", predictions="predictions.jsonl",
                                               paths="paths.jsonl"))
        report = json.loads((dest/"summary.json").read_bytes())
        check(report["tag"] == tag and report["inputs"] == BLIND and report["lock"] == pin and
              report["env"] == expected["env"] and report["pins"] == expected["models"][tag] and
              report["source"] == LOADER and report["predictions"] == sums["predictions"]
              and report["paths"] == sums["paths"], "Inference identity changed")
        batches = report["batches"]
        check(report["n"] == 702 and report["batch"] == 32 and
              [(b["width"], b["n"]) for b in batches] ==
              [(w, min(32, n-j)) for w, n in pilot.BUCKETS.items() for j in range(0, n, 32)]
              and all(positive(b["seconds"]) for b in batches)
              and 0 < report["peak_allocated"] <= report["peak_reserved"]
              and positive(report["load_seconds"]) and positive(report["warmup_seconds"]), "Bad inference timing")
        start = datetime.fromisoformat(report["start"]).timestamp()
        check(start > after, "Wrong inference sequence")
        after = start+sum(b["seconds"] for b in batches)
        outputs[tag] = dest/"predictions.jsonl"
        results = map(json.loads, outputs[tag].read_bytes().splitlines())
        paths = map(json.loads, (dest/"paths.jsonl").read_bytes().splitlines())
        targets = ((w, i) for w, n in pilot.BUCKETS.items() for i in range(n))
        n = sum(trace(row, result, w, slot, training[tag]["arm"]) for row, result, (w, slot)
                in zip(paths, results, targets, strict=True))
        check(report["malformed"] == n, "Malformed count")
        runs[tag] = dict(malformed=n, host=sums, measured_seconds=after-start,
                         training={k: training[tag][k] for k in ("seconds", "elapsed", "lines_per_second",
                                   "peak_allocated", "peak_reserved")},
                         inference={k: report[k] for k in ("load_seconds", "warmup_seconds",
                                    "peak_allocated", "peak_reserved", "batches")})
    comparisons = {s: pilot.compare(refs, outputs[f"logical-{s}"], outputs[f"reordered-{s}"]) for s in SEEDS}
    return dict(lock=pin, runs=runs, comparisons=comparisons,
                pooled={scope: pooled(comparisons, scope) for scope in ("strict", "all")})


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action", choices=("seal", "score"))
    p.add_argument("lab", type=Path)
    p.add_argument("--pin")
    args = p.parse_args()
    if args.action == "seal":
        path = args.lab/"lines47/models.lock"
        record, _, _ = lock(path.parent)
        with path.open("x") as dst:
            print(json.dumps(record, sort_keys=True), file=dst)
        print(digest(path))
    else:
        print(json.dumps(score(args.lab, args.pin), sort_keys=True, indent=2, allow_nan=False))
