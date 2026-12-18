"""Freeze nine matched training runs. Score only paired, byte-verified hand route predictions."""
import argparse
from datetime import datetime
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import re

if __package__:
    from . import hand_route_metrics as metrics
else:
    import hand_route_metrics as metrics

check = metrics.panel.check
CODE = Path(__file__).resolve().parents[1]/"finetune/hand_numbers"
READER = "82efcf7061d6b394b29a7237516368290ffe364dc5e42bcf6ebcf2711dd32bce"
LOADER = "d1efbc145f32944ab4b0a96614741a2058202d977c87ccb6bcb642f149bcfc1f"
SCRIPTS = {"route_fit.py": "977594d2b5549884b31f2dd0dcaab8b09c69588ac3d017aedbc3b0b9c02ce0cf",
           "fit_hand.py": "7e2898a04284478316a39954ffc74017b90bbf5e791e5f37c7161e4ba085bcba",
           "hand_ctc.py": "8640bf343ac4c64cd21e1c2c317b03542b66bfce2a71dd5652344dd04d5b7099"}
NEGATIVES = dict(distinct="81ea7de14c5d2039e2f4a7ef6d961ec81c3b4e34000962732a342038c8491fa0",
                 repeat="98a162aa34e9084087022010b9cdf793e07fc51e703f09c396a7e164ed6dd473",
                 intruder="1b84badb17eacbaaf9da01ce12e4c68c807010151fbbc8aad15bf3c614bfe5da")
TAGS = tuple(f"{a}-{s}" for i, s in enumerate(metrics.SEEDS) for a in metrics.ARMS[i:]+metrics.ARMS[:i])


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected ordinary file")
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def parse(path):
    return json.loads(path.read_bytes(), object_pairs_hook=metrics.unique)


def verify(root, tag, files):
    folder, host = root/tag, root/(tag+".hashes")
    check(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(files.values())
          and host.is_file() and not host.is_symlink(), "Unrecognized transfer")
    actual = {k: digest(folder/v) for k, v in files.items()}
    check(host.read_bytes() == "".join(f"{actual[k]}  {name}\n" for k, name in files.items()).encode(),
          "Run does not match host digests")
    return actual


def same_seed(rows):
    check(set(rows) == set(TAGS), "Require all nine paired fits")
    for key in ("plan", "init"):
        check(all(re.fullmatch("[0-9a-f]{64}", row[key]) for row in rows.values())
              and len({row[key] for row in rows.values()}) == 3
              and all(len({rows[f"{a}-{s}"][key] for a in metrics.ARMS}) == 1 for s in metrics.SEEDS),
              "Changed pairing of order, scales or initialization")


def positive(value):
    return type(value) in (float, int) and 0 < value and math.isfinite(value)


def lock(lab):
    root = lab/"hand50"
    source = lab/"hand46/models.lock"
    check(digest(source) == READER and digest(CODE/"route_read.py") == LOADER
          and all(digest(CODE/name) == pin for name, pin in SCRIPTS.items()), "Changed reader, loader or trainer")
    reader = parse(source)
    env = None
    for seed in metrics.SEEDS:
        tag = f"varied-{seed}"
        record = lab/"hand46"/tag
        check(reader["models"][tag] == dict(weights=digest(record/"field.safetensors"),
                                            training=digest(record/"training.json")), "Changed recognizer")
        other = parse(record/"training.json")["env"]
        env = env or other
        check(other == env and env["torch"] == "2.8.0+cu128" and env["cuda"] == "12.8"
              and env["source"] == SCRIPTS["hand_ctc.py"] and env["device"] == "NVIDIA L40S",
              "Changed environment")
    after = 0
    pins, fits = {}, {}
    for tag in TAGS:
        arm, seed = tag.split("-")
        pins[tag] = verify(root, tag, dict(weights="router.safetensors", training="training.json"))
        rec = fits[tag] = parse(root/tag/"training.json")
        expected = dict(version="hand-number-router-v1", seed=int(seed), arm=arm, scripts=SCRIPTS,
                        positives="dc2918f1b32d809cc57ae445823f5dd3d51626e5a6a0592d82003301d0f48a3a",
                        indices="3e1e41c5b0096aa3fe33b07ee26e604511a2ce086ca3ecbfed4a1cecb89a9b75",
                        negatives=NEGATIVES[arm], env=env, n=134880, pairs=62944, blanks=8992, batch=240,
                        weights=pins[tag]["weights"], steps=6744, warmup=240, params=342577, peak_lr=.0015,
                        scales=[1.]*5+[.8]*2+[.6]*2+[.4])
        check(all(rec[k] == v for k, v in expected.items()) and len(rec["epochs"]) == 12
              and all(e["epoch"] == j and e["steps"] == 562*j and positive(e["seconds"]) and positive(e["loss"])
                      for j, e in enumerate(rec["epochs"], 1)) and 0 < rec["peak_allocated"] <= rec["peak_reserved"]
              and positive(rec["seconds"]), "Training data, final state or recipe mismatch")
        start = datetime.fromisoformat(rec["start"]).timestamp()
        check(start > after, "Out of schedule")
        after = start + rec["seconds"]
    same_seed(fits)
    spec = dict(env=env, models=pins, scripts=SCRIPTS, reader=READER, loader=LOADER, inputs=metrics.panel.INPUTS)
    return spec, reader["models"], fits, after


def score(lab, pin):
    root = lab/"hand50"
    spec, readers, fits, after = lock(lab)
    seal = root/"models.lock"
    check(digest(seal) == pin and parse(seal) == spec, "Changed model seal")
    files, hashes = ({a: {} for a in metrics.ARMS} for _ in range(2))
    runs = {}
    geometry, version = set(), set()
    for tag in TAGS:
        arm, seed = tag.split("-")
        reader_tag = "varied-"+seed
        folder = root/"reads"/tag
        preds = verify(root/"reads", tag, dict(summary="summary.json", predictions="predictions.jsonl"))
        report = parse(folder/"summary.json")
        expected = dict(tag=tag, reader_tag=reader_tag, reader_pins=readers[reader_tag], pins=spec["models"][tag],
                        reader=READER, loader=LOADER, lock=pin, env=spec["env"], inputs=spec["inputs"], n=3444,
                        batch=128, predictions=preds["predictions"])
        check(all(report[k] == v for k, v in expected.items()) and len(report["batch_seconds"]) == 27
              and all(positive(t) for t in report["batch_seconds"])
              and 0 < report["peak_allocated"] <= report["peak_reserved"]
              and re.fullmatch("[0-9a-f]{64}", report["fitted"]), "Unmatched inference")
        geometry.add(report["fitted"])
        version.add(report["pillow"])
        start = datetime.fromisoformat(report["start"]).timestamp()
        check(start > after, "Unordered inference or predictions before last fit finished")
        after = start + math.fsum(report["batch_seconds"])
        files[arm][int(seed)] = folder/"predictions.jsonl"
        hashes[arm][int(seed)] = preds["predictions"]
        runs[tag] = dict(host=preds,
                         fit={k: fits[tag][k] for k in ("seconds", "peak_allocated", "peak_reserved", "elapsed")},
                         inference={k: report[k] for k in ("batch_seconds", "peak_allocated", "peak_reserved")})
    check(len(geometry) == len(version) == 1, "Different pixel buffers or image libraries")
    return dict(lock=pin, runs=runs, fitted=geometry.pop(), pillow=version.pop(),
                counts=metrics.score_pinned(lab/"hand50-dev", files, hashes))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=("seal", "score"))
    p.add_argument("lab", type=Path)
    p.add_argument("--pin")
    args = p.parse_args()
    if args.action == "seal":
        path = args.lab/"hand50/models.lock"
        spec = lock(args.lab)[0]
        with path.open("x") as dst:
            print(json.dumps(spec, sort_keys=True, allow_nan=False), file=dst)
        print(digest(path))
    else:
        print(json.dumps(score(args.lab, args.pin), sort_keys=True, indent=2, allow_nan=False))
