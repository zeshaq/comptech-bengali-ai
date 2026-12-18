"""Bind the 12 final #61 states to the archived logical fits before blind observation.

Run python3 -B eval/line_variation_seal.py LAB --observer PATH/emit_variation.py --out NEW_LOCK.
Only metadata and checksums are needed. This does not import a model or load the line arrays.
"""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re

CODE = Path(__file__).resolve().parents[1] / "finetune/hand_lines"
TAGS = ("original-1217", "shape-1217", "both-1217", "stroke-1217",
        "shape-1218", "stroke-1218", "original-1218", "both-1218",
        "stroke-1219", "both-1219", "shape-1219", "original-1219")
CONTROLS = ("logical-1217", "logical-1218", "logical-1219")
FILES = dict(weights="lines.safetensors", config="config.json", training="training.json")
VERSION = "bn-lines-crnn-v1"
FIT = "39eaf35f1c265c90ba6b6dfc8b808a1e6ead33b4c2ef5337dca51f35c0823810"
BLIND = "89d866af697ed8c7fab4355cee201bc3d50b1c4d8191fe2b086049f9790233d0"
LOADER = "564226ce906947cc02086ea7382d298ad6fe833dad2c16f51d0fba13946b0da6"
EMITTER = "d32091d42249e06167dc7352afc01e960a1cbba566a6e0095cf55cbd278c93b2"
OBSERVER = "2222471ab143f1b7c42c1408673f443187a1c4c20372d334ccdd894dc31f54bf"
GPU = "0dace1dc878e2bea292c42edba33fdae45591d930f995aa53f1b139b2c4d88fb"
# SHA-256 of the three original host receipts concatenated in CONTROLS order.
ARCHIVE = "1bb2965674360a4b832a1d2fee652688a3a638df47b5f31a5a9a5938a28087d2"
BUNDLE = "d4ea7dc9b6e7bc14d0b3c052d8be3f15f20126dda332bdd513fb617446043460"
# Identical 130-tensor layout in all three archived models, including offsets.
SIZE, HEADER_SIZE = 27096052, 11856
HEADER = "420bed3c5f790c43c46cefe37564dcc4fa232e0e0dc2915d934f2d3264489bda"
# Independent CPU replay of 64 epochs of fit_line.batches and six affine draws.
# Hash each batch length as uint32 LE followed by the eight float32 LE draws
# per line from the separate generator seeded with seed + 61000.
EXTRA = {
    1217: "12773d90e0c2fa5478388942551d973c642f67b9a16c9baa7d350979988b87d6",
    1218: "4ea55ada52f4654824c90d98c3bee429e6acf47c0bef76f28820fa008e9aaa65",
    1219: "274b74b6c94469e5f632764d38505cf6a45a43c06b0e9a473bfc3e8125ec4929",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def regular(path):
    check(not path.is_symlink() and path.is_file(), "Missing or indirect evidence")
    return path


def digest(path):
    with regular(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def encode(item):
    return (json.dumps(item, allow_nan=False, sort_keys=True)+"\n").encode()


def document(path, pin):
    raw = regular(path).read_bytes()
    check(sha256(raw).hexdigest() == pin, "Training metadata changed")
    row = json.loads(raw)
    check(type(row) is dict and raw == encode(row), "Noncanonical training record")
    return row


def sources(root):
    stage = root/"srcfb99864"
    names = ("fit_line.py", "fit_variation.py", "line_crnn.py", "order.py",
             "test_writer_variation.py", "writer_variation.py")
    check(not stage.is_symlink(), "Indirect training source")
    bundle = regular(stage/"hashes").read_bytes()
    check(sha256(bundle).hexdigest() == BUNDLE, "Unrecognized source bundle")
    files = {k: digest(stage/k) for k in names}
    check(bundle == "".join(f"{v}  {k}\n" for k,v in files.items()).encode(),
          "Changed archived training source")
    # The later optional-dependency wrapper affects tests only.
    del files["test_writer_variation.py"]
    check(all(digest(CODE/k) == v for k,v in files.items())
          and digest(CODE/"read_line.py") == LOADER and digest(CODE/"emit_line.py") == EMITTER,
          "Changed local training or observation code")
    return files


def receipt(root, tag):
    folder = root/tag
    check(folder.is_dir() and not folder.is_symlink()
          and {p.name for p in folder.iterdir()} == set(FILES.values()), "Incomplete checkpoint roster")
    weight = regular(folder/FILES["weights"])
    with weight.open("rb") as f:
        check(os.fstat(f.fileno()).st_size == SIZE and int.from_bytes(f.read(8), "little") == HEADER_SIZE
              and sha256(f.read(HEADER_SIZE)).hexdigest() == HEADER, "Unexpected tensor layout")
        f.seek(0)
        pins = dict(weights=file_digest(f, "sha256").hexdigest())
    pins.update({k: digest(folder/FILES[k]) for k in ("config", "training")})
    record = regular(root/(tag+".hashes")).read_bytes()
    check(record == "".join(f"{pins[k]}  {f}\n" for k,f in FILES.items()).encode(), "Host digest mismatch")
    return pins, record


def positive(x):
    return type(x) is float and math.isfinite(x) and x > 0


def fingerprint(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}", x) and len(set(x)) > 1


def validate(tag, config, report, scripts, weights):
    check(tag in CONTROLS or tag in TAGS, "Unplanned fit")
    arm, n = tag.split("-")
    seed = int(n)
    archived = arm == "logical"
    gpu = config["env"]["gpu"]
    check(type(gpu) is str and sha256(gpu.encode()).hexdigest() == GPU, "Unexpected training device")
    env = dict(torch="2.8.0+cu128", cuda="12.8", cudnn=91002, device="NVIDIA L40S", gpu=gpu,
               source=scripts["line_crnn.py"], order=scripts["order.py"])
    expected = dict(arm="logical", inputs=FIT, seed=seed, env=env, batch=64, n=11234, params=6766725,
                    peak_lr=.0012, warmup_steps=537, version=VERSION, start=config["start"],
                    prepared_seconds=config["prepared_seconds"], init=config["init"])
    extra = set()
    if archived:
        expected["trainer"] = scripts["fit_line.py"]
    else:
        expected.update(condition=arm, extra_seed=seed+61000, dtype="bfloat16", tf32=False, scripts=scripts)
        extra.update(("device_rng", "variations"))
        check(report["variations"] == EXTRA[seed] and fingerprint(report["device_rng"]),
              "Changed extra draws or invalid device RNG")
    fields = {"steps", "epochs", "seconds", "lines_per_second", "peak_allocated", "peak_reserved",
              "elapsed", "weights", "plan"}
    check(encode(config) == encode(expected) and report.keys() == config.keys() | fields | extra
          and encode({k:report[k] for k in config}) == encode(config) and report["weights"] == weights
          and fingerprint(config["init"]) and fingerprint(report["plan"]), "Invalid training metadata")
    start = datetime.fromisoformat(config["start"])
    check(start.tzinfo == timezone.utc and start.isoformat() == config["start"], "Expected canonical UTC")
    check(type(report["steps"]) is int and report["steps"] == 11456
          and type(report["epochs"]) is list and len(report["epochs"]) == 64, "Incomplete fit")
    for i, e in enumerate(report["epochs"], 1):
        check(type(e) is dict and e.keys() == {"epoch", "steps", "seconds", "loss"}
              and type(e["epoch"]) is type(e["steps"]) is int and (e["epoch"],e["steps"]) == (i,179*i)
              and positive(e["seconds"]) and positive(e["loss"]), "Unexpected epoch")
    check(type(report["peak_allocated"]) is type(report["peak_reserved"]) is int
          and 0 < report["peak_allocated"] <= report["peak_reserved"] <= 48*1024**3, "Invalid peak bytes")
    elapsed, prep, wall, rate = (report[k] for k in ("elapsed","prepared_seconds","seconds","lines_per_second"))
    check(all(map(positive, (elapsed,prep,wall,rate))) and elapsed > prep+wall
          and wall >= math.fsum(e["seconds"] for e in report["epochs"])
          and math.isclose(wall*rate, 11234*64, rel_tol=1e-12), "Invalid training time")
    # start was captured after preparation, before writing the configuration.
    begin = start-timedelta(seconds=prep)
    return begin, begin+timedelta(seconds=elapsed)


def lock(lab, observer):
    old, new = lab/"lines47", lab/"variation61"
    check(all(p.resolve() == Path(os.path.abspath(p)) for p in (old, new, observer))
          and observer.name == "emit_variation.py", "Indirect path or wrong observer")
    seen = digest(observer)
    check(seen == OBSERVER, "Changed observation entrypoint")
    scripts = sources(new)
    archive, models, states = {}, {}, {}
    receipts = sha256()
    end = None
    for tag in (*CONTROLS, *TAGS):
        root = old if tag in CONTROLS else new
        pins, raw = receipt(root, tag)
        if root == old:
            receipts.update(raw)
            archive[tag] = pins
        else:
            models[tag] = pins
        config = document(root/tag/FILES["config"], pins["config"])
        report = document(root/tag/FILES["training"], pins["training"])
        start, finished = validate(tag, config, report, scripts, pins["weights"])
        check(end is None or end < start, "Overlapping or out-of-order training")
        end = finished
        states[tag] = report
    check(receipts.hexdigest() == ARCHIVE, "Changed logical control receipts")
    for key in ("init","plan","variations","device_rng"):
        groups = {s:{r[key] for r in states.values() if r["seed"] == s and key in r} for s in EXTRA}
        check(all(len(v) == 1 for v in groups.values()) and len(set.union(*groups.values())) == 3,
              "Unpaired training digest: "+key)
    check(len({p["weights"] for p in models.values()}) == len(TAGS), "Repeated final state")
    for key, control in archive.items():
        check(all(k == key.replace("logical", "original") or p["weights"] != control["weights"]
                  for k,p in models.items()), "Reused unrelated archived state")
    return dict(version=VERSION, env=states[TAGS[0]]["env"], inputs=BLIND, loader=LOADER,
                emitter=EMITTER, observer=seen, schedule=list(TAGS), models=models,
                archived=archive, scripts=scripts)


def seal(lab, observer, out):
    data = encode(lock(lab, observer))
    with open(out, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        f.write(data)
    return sha256(data).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("--observer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(seal(args.lab, args.observer, args.out))
