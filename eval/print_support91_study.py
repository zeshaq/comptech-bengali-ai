"""Authenticate, calibrate and seal study 91 before reading any development references."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import print_panel91 as panel, print_support91_features as risk, print_support91_metrics as metrics
else:
    import print_panel91 as panel
    import print_support91_features as risk
    import print_support91_metrics as metrics

data, ink = risk.data, panel.ink
check, digest = data.require, data.digest
SRC = Path(data.__file__).resolve().parent
HISTORY = "faef16a1cbd917ee3fa3a939a206499f357bbd499b77bef8ec2baf8199dfb487"
PANELS = {
    "train": ("9c20e79170f7a17b74b62ad148e998ece28661e1e13eb7277057690508faf330",
              "c7df5b8a4e09ad63e806cdaac9f5c9626466febc923fe6b87b8f18430e0070ee"),
    "fit": ("ee2e6b2a6c70485631834eb9a528aac474cbca6628fb774f651a36844a25d743",
            "7eebd98eced8205781de5b7c490dd461e54f0466b046adb48187589be9f8431c"),
    "dev": ("692a8c90ed674fbdff3d85b7076535b1db041f6808096b3a4f2b4497a15d47c9",
            "1e6af448863ed774410005c83b8dc73ae289bab1c5da937faeb333cac6c25016"),
}
FITS = {9101: "b58052c41258ae774f8b8bdad4127131b46d64fffca40c2af7391d38aab2ff90",
        9102: "386d8b27942ad251a05e61d858a555425ffe68ea092dc21f844e8c17f60495cc"}
SCRIPTS = ("support91.py", "read_support91.py", "train_support91.py")


def sources():
    files = [Path(__file__), *(Path(m.__file__) for m in (risk, risk.line, risk.line.ev, metrics)),
             *(SRC/name for name in (*SCRIPTS, "emit_support91.py"))]
    for module, pin in metrics.PINS.items():
        path = Path(module.__file__)
        check(digest(path) == pin, "Changed historical metric")
        files.append(path)
    return {**data.sources(), **panel.scripts(), **{p.name: digest(p) for p in files}}


def program():
    check(metrics.REFER == risk.BUDGET == 1075 and metrics.GROUPS == 512
          and metrics.DRAWS == 5000 and metrics.SEED == 9101, "Changed protocol constants")
    return sha256(data.encoded(sources())).hexdigest()


def env(metadata):
    expected = dict(threads=4, interop_threads=1, deterministic=True, dtype="float32",
                    device="cpu", tf32=False, conv_tf32=False, mkl=True, mkldnn=True)
    check(all(metadata[k] == v for k, v in expected.items()), "Changed processing environment")


def models(run, args):
    train = data.read(run/"arrays-train"/"summary.json", args.train)
    check((train["panel"], train["inputs"]) == PANELS["train"] and train["split"] == "train"
          and train["n"] == 21504 and train["sources"] == data.sources(), "Wrong train split")
    scripts = {**data.sources(), **{name: digest(SRC/name) for name in SCRIPTS}}
    result = []
    for (seed, initial), pin in zip(FITS.items(), args.models, strict=True):
        folder = run/f"train-{seed}"
        data.private(folder)
        info = data.read(folder/"summary.json", pin)
        path = folder/"detector.safetensors"
        data.private(path, False)
        env(info["environment"])
        check(info["seed"] == seed and info["sources"] == scripts and info["train"] == args.train
              and info["weights"] == digest(path) and info["initial"] == initial != info["final"]
              and info["parameters"] == 37403 and info["steps"] == 5376 and info["batch"] == 64
              and [e["steps"] for e in info["epochs"]] == list(range(336, 5377, 336)),
              "Changed detector state or protocol")
        result.append(info)
    check(result[0]["environment"] == result[1]["environment"] and result[0]["final"] != result[1]["final"],
          "Different runtimes or duplicate fit")
    return result, {**scripts, "emit_support91.py": digest(SRC/"emit_support91.py")}


def evidence(run, args, split, pins):
    archive, sources = models(run, args)
    root = run/("maps-"+split)
    data.private(root)
    meta = data.read(root/"summary.json", pins["maps"])
    prepared = data.read(run/("arrays-"+split)/"summary.json", pins["arrays"])
    path = root/"maps.f32"
    data.private(path, False)
    check(meta["split"] == prepared["split"] == split and meta["arrays"] == pins["arrays"]
          and prepared["sources"] == data.sources() and prepared["files"].keys() == {"bands.u8"}
          and meta["n"] == prepared["n"] == 10752 and meta["batch"] == 64 and meta["sources"] == sources
          and meta["inputs"] == prepared["inputs"] == PANELS[split][1] and meta["train"] == args.train
          and meta["pins"] == args.models and meta["states"] == [fit["final"] for fit in archive]
          and meta["environment"] == archive[0]["environment"] and meta["maps"] == digest(path)
          and {p.name for p in root.iterdir()} == {"summary.json", "maps.f32"},
          "Invalid anonymous map archive")
    maps = np.fromfile(path, dtype="<f4").reshape((10752, 3, 512))
    check(np.isfinite(maps).all() and 0 <= maps.min() <= maps.max() <= 1, "Nonfinite detector evidence")
    return maps, meta


def observer(row, ascii_only=False):
    return (json.dumps(row, ensure_ascii=ascii_only, allow_nan=False, sort_keys=True)+"\n").encode()


def history(lab, info):
    path = lab/"spacing59.lock"
    data.private(path, False)
    check(info["lock"] == digest(path) == HISTORY, "Wrong archived reader")
    lock = json.loads(path.read_bytes())
    mixed = lock["models"]["1217"]
    states = dict(parent_reader="0d82cd008c23f7f1b89fa72ef5fb5df00ac5c79caf9831a4b50fd1ad80f55dc0",
                  narrow=lock["narrow"]["state"], frozen=lock["frozen"], reader=mixed["reader"],
                  cuts=lock["cuts"], varied=lock["heads"]["varied"]["state"])
    scripts = {**lock["sources"], **mixed["training_scripts"],
               "read_captures83.py": "451c8fd2d6dfd4911025a4712d4e80ff8386841bdf539488327eaffd63d33c91",
               "read_support91.py": digest(SRC/"read_support91.py")}
    check(info["states"] == states and info["scripts"] == scripts
          and all(digest(SRC/name) == pin for name, pin in scripts.items()), "Changed observation state")
    folders = dict(parent=("printed-scratch01/syllable-27", "printed"),
                   weights=("results/cut36-narrow", "cuts"), model=("numbers42/mixed-1217", "printed"),
                   varied=("results/spacing59-varied", "context"))
    for key, (name, model) in folders.items():
        files = ("config.json", "training.json", model+".safetensors")
        data.private(lab/name)
        for file in files:
            data.private(lab/name/file, False)
        check(info["artifacts"][key] == {f: digest(lab/name/f) for f in files}, "Changed OCR artifact")


def projections(rows):
    prediction, geometry = sha256(), sha256()
    for row in rows:
        prediction.update(observer({k: row[k] for k in (*ink.KEYS, "words")}))
        geometry.update(observer(dict(id=row["id"], extent=row["extent"], gaps=row["gaps"],
                                      boxes=[w["box"] for w in row["words"]]), True))
    return prediction.hexdigest(), geometry.hexdigest()


def readings(lab, split, receipt, environment):
    root = lab/"support91"/("reader-"+split)
    data.private(root)
    file, path = root/"summary.json", root/"observations.jsonl"
    for p in (file, path):
        data.private(p, False)
    raw = file.read_bytes()
    check(sha256(raw).hexdigest() == receipt, "Wrong observation receipt")
    info = json.loads(raw)
    history(lab, info)
    check(observer(info) == raw and info["inputs"] == PANELS[split][1]
          and info["observations_sha256"] == digest(path)
          and info["n"] == 10752 and info["tag"] == "support91-varied-mixed-1217"
          and info["seed"] == 1217 and info["mask"] == "robust" and info["score_kind"] == "ctc"
          and all(info[k] == v for k, v in environment.items())
          and (info["batch"], info["word_batch"], info["gap_batch"], info["cut_threshold"]) == (32,192,1024,0)
          and len(info["batch_seconds"]) == 336 and info["seconds"] == math.fsum(info["batch_seconds"])
          and {p.name for p in root.iterdir()} == {path.name, file.name}, "Unexpected observer or inputs")
    inputs = lab/"panel91"/split/"inputs"
    items = ink.manifest(inputs, info["inputs"])
    rows = []
    with path.open("rb") as stream:
        for raw, item in zip(stream, items, strict=True):
            row = json.loads(raw)
            check(observer(row) == raw and {k: row[k] for k in ink.KEYS} == item, "Changed observation")
            rows.append(row)
    check(len(rows) == info["n"] and sum(len(r["gaps"]) for r in rows) == info["gaps"]
          and sum(len(r["words"]) for r in rows) == info["regions"]
          and projections(rows) == (info["predictions_sha256"], info["geometry_sha256"]),
          "Changed word or gap projection")
    return rows, info


def collect(args, split, pins):
    maps, meta = evidence(args.lab/"support91", args, split, pins)
    rows, info = readings(args.lab, split, pins["reader"], meta["environment"])
    profile = dict(observer_seconds=info["seconds"], detector_seconds=meta["seconds"],
                   detector_rss_kib=meta["max_rss_kib"], words=info["regions"], gaps=info["gaps"],
                   projections=info["predictions_sha256"], observations=info["observations_sha256"],
                   maps=meta["maps"], states=meta["states"], reader=info["states"])
    return rows, maps, profile


def inputs(args):
    return {k: getattr(args, k) for k in ("maps", "reader", "arrays")}


def protocol(args):
    check(args.source == program(), "Changed risk protocol")
    return dict(program=args.source, train=args.train, models=args.models,
                panels={k: list(v) for k, v in PANELS.items()}, history=HISTORY)


def calibrated(args, write):
    """The only labeled material passed to the risk models comes from the fit stage."""
    run = args.lab/"support91"
    root = args.lab/"panel91"/"fit"
    if write:
        check(not any(os.path.lexists(run/p) for p in ("maps-dev", "reader-dev", "arrays-dev")),
              "Freeze calibration before development observation")
        pins = inputs(args)
    else:
        frozen = data.read(run/"heads.json", args.heads)
        check(frozen["protocol"] == protocol(args), "Wrong risk models")
        pins = frozen["fit"]
    rows, maps, profile = collect(args, "fit", pins)
    targets = metrics.labeled(root, *panel.load(root, PANELS["fit"][0]), rows)
    heads = risk.fit(rows, maps, targets)
    record = dict(protocol=protocol(args), fit=pins, profile=profile, numpy=np.__version__,
                  heads=heads, targets=sha256(bytes(targets)).hexdigest())
    path = run/"targets.u8"
    if write:
        with path.open("xb") as stream:
            stream.write(bytes(targets))
        return data.write(run/"heads.json", record)
    data.private(path, False)
    check(path.read_bytes() == bytes(targets) and data.encoded(frozen) == data.encoded(record),
          "Different calibration targets or regression")
    return record


def anonymous(args, write):
    """Regenerate every ordered decision before opening the development references."""
    run = args.lab/"support91"
    frozen = data.read(run/"heads.json", args.heads)
    check(frozen["protocol"] == protocol(args) and frozen["numpy"] == np.__version__,
          "Wrong calibration protocol")
    if write:
        pins = inputs(args)
    else:
        seal = data.read(run/"decisions.lock", args.decisions)
        check(seal["heads"] == args.heads and seal["protocol"] == protocol(args), "Wrong decisions")
        pins = seal["dev"]
    rows, maps, profile = collect(args, "dev", pins)
    check(profile["states"] == frozen["profile"]["states"] and profile["reader"] == frozen["profile"]["reader"],
          "Model state changed after calibration")
    decisions = risk.rank(rows, maps, frozen["heads"])
    ranking = metrics.validate(rows, decisions)
    path = run/"decisions.jsonl"
    raw = b"".join(map(data.encoded, decisions))
    record = dict(protocol=protocol(args), dev=pins, profile=profile, heads=args.heads, ranking=ranking,
                  decisions=sha256(raw).hexdigest())
    if write:
        with path.open("xb") as f:
            f.write(raw)
        return data.write(run/"decisions.lock", record)
    data.private(path, False)
    check(path.read_bytes() == raw and data.encoded(record) == data.encoded(seal),
          "Changed referral order, risk or decision")
    return rows, decisions, record


def score(args):
    heads = calibrated(args, False)
    rows, decisions, seal = anonymous(args, False)
    root = args.lab/"panel91"/"dev"
    result = metrics.score(root, *panel.load(root, PANELS["dev"][0]), rows, decisions)
    check(result["ranking"] == seal["ranking"], "Changed rankings after opening labels")
    report = dict(protocol=protocol(args), calibration_sha256=args.heads, decision_sha256=args.decisions,
                  fit=heads["fit"], fit_profile=heads["profile"], dev=seal["dev"], dev_profile=seal["profile"],
                  decisions=seal["decisions"], targets=heads["targets"],
                  heads={k: dict(issues=v["issues"], terms=len(v["names"]), iterations=v["steps"])
                         for k, v in heads["heads"].items()}, **result)
    data.private(args.lab/"scores")
    return data.write(args.lab/"scores"/"support91.json", report)


def main(args):
    data.private(args.lab)
    data.private(args.lab/"support91")
    protocol(args)
    if args.stage == "fit":
        return calibrated(args, True)
    if args.stage == "refer":
        return anonymous(args, True)
    return score(args)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("fit", "refer", "score"):
        sub = stages.add_parser(stage, allow_abbrev=False)
        sub.add_argument("lab", type=Path)
        sub.add_argument("--source", required=True)
        sub.add_argument("--train", required=True)
        sub.add_argument("--models", nargs=2, required=True)
        if stage != "fit":
            sub.add_argument("--heads", required=True)
        if stage == "score":
            sub.add_argument("--decisions", required=True)
        else:
            for key in ("reader", "maps", "arrays"):
                sub.add_argument("--"+key, required=True)
    print(main(parser.parse_args()))
