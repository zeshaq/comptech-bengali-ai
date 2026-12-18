"""Study 91. Observe the archived Varied + mixed-1217 reader on blind lines, CPU only."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import monotonic


def isolate():
    """Apply before loading Torch or the numerical libraries in the standalone process."""
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MKL_NUM_THREADS="4", OMP_NUM_THREADS="4",
                      MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1",
                      ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT",
                      TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")


if __name__ == "__main__":
    os.umask(0o077)
    isolate()
    if __package__:
        # The archived standalone scripts import their siblings by basename.
        sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import PIL
import safetensors
import torch

TOTAL, BATCH, SEED = 10752, 32, 1217
HISTORY = "faef16a1cbd917ee3fa3a939a206499f357bbd499b77bef8ec2baf8199dfb487"
OBSERVER = "451c8fd2d6dfd4911025a4712d4e80ff8386841bdf539488327eaffd63d33c91"
WEIGHTS = dict(parent="printed", weights="cuts", model="printed", varied="context")


def require(test, message):
    if not test:
        raise ValueError(message)


def configure():
    require(os.getenv("CUDA_VISIBLE_DEVICES") == "" and os.getenv("HF_HUB_OFFLINE") == "1"
            and not torch.cuda.is_initialized(), "Require an offline CPU process")
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = True
    torch.backends.mkldnn.deterministic = True
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return settings()


def settings():
    info = dict(device="cpu", threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled() and torch.backends.mkldnn.deterministic,
                mkl=torch.backends.mkl.is_available(),
                mkldnn=torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled,
                tf32=torch.backends.cuda.matmul.allow_tf32, conv_tf32=torch.backends.cudnn.allow_tf32,
                dtype=str(torch.get_default_dtype()).removeprefix("torch."))
    require(info == dict(device="cpu", threads=4, interop_threads=1, deterministic=True, mkl=True,
                         mkldnn=True, tf32=False, conv_tf32=False, dtype="float32")
            and not torch.cuda.is_initialized() and not torch.is_autocast_enabled("cpu")
            and torch.get_float32_matmul_precision() == "highest", "Unexpected CPU settings")
    return dict(info, torch=str(torch.__version__), numpy=np.__version__, pillow=PIL.__version__,
                safetensors=safetensors.__version__, python=platform.python_version())


def private(folder):
    require(folder.is_dir() and folder.absolute() == folder.resolve() and folder.stat().st_uid == os.getuid()
            and not folder.stat().st_mode & 0o077
            and not any(os.path.lexists(p/".git") for p in (folder, *folder.absolute().parents)),
            "Use direct private directories outside repositories")


def regular(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1, "Missing or indirect file")


def paths(args):
    private(args.out.parent)
    private(args.data)
    private(args.history.parent)
    regular(args.history)
    roots = [args.data, *(getattr(args, key) for key in WEIGHTS)]
    for folder in roots[1:]:
        private(folder)
    require(not os.path.lexists(args.out) and all(p.absolute() not in args.out.absolute().parents for p in roots),
            "Require a fresh output separate from the evidence")


def verify(args):
    """Authenticate the historical source bundle before importing it, then verify every fit."""
    paths(args)
    raw = args.history.read_bytes()
    require(sha256(raw).hexdigest() == HISTORY, "Changed spacing lock")
    seal = json.loads(raw)
    mixed = seal["models"][str(SEED)]
    scripts = dict(seal["sources"], **mixed["training_scripts"], **{"read_captures83.py": OBSERVER})
    here = Path(__file__).absolute()
    for name, pin in scripts.items():
        source = here.with_name(name)
        require(source.is_file() and not source.is_symlink() and sha256(source.read_bytes()).hexdigest() == pin,
                "Changed archived source")
    import read_captures83 as original
    # Include the lazy foreground module in the import-origin check.
    original.trial.factory("robust")
    for name in scripts:
        module = sys.modules.get(Path(name).stem)
        if module is not None:
            require(Path(module.__file__).absolute() == here.with_name(name), "Mixed source directories")
    scripts[here.name] = original.digest(here)
    artifacts = {}
    for key, net in WEIGHTS.items():
        folder = getattr(args, key)
        names = ("config.json", "training.json", net+".safetensors")
        require({p.name for p in folder.iterdir()} == set(names), "Incomplete or unexpected model files")
        for name in names:
            regular(folder/name)
        artifacts[key] = {name:original.digest(folder/name) for name in names}
    archive = original.verify(args)
    trial = original.trial
    require(original.ARCHIVE == HISTORY and archive["sources"] == seal["sources"] | {"read_captures83.py": OBSERVER}
            and all(scripts[k] == v for k,v in archive["sources"].items())
            and (archive["batch"], archive["gap_batch"], archive["word_batch"], archive["threshold"])
            == (BATCH, 1024, 192, 0), "Changed observer contract")
    require(artifacts["parent"] == {"config.json":trial.adaptive.CONFIG, "training.json":trial.adaptive.TRAINING,
                                    "printed.safetensors":trial.observer.MODEL}
            and artifacts["weights"]["training.json"] == archive["narrow"]["report"]
            and artifacts["weights"]["cuts.safetensors"] == archive["narrow"]["weights"]
            and artifacts["model"] == {"config.json":mixed["config_sha256"], "training.json":mixed["training_sha256"],
                                       "printed.safetensors":mixed["model_sha256"]}
            and mixed["model_sha256"] == original.fields.MODELS[f"numbers42-mixed-{SEED}"], "Changed checkpoint")
    return original, archive, dict(scripts=scripts, artifacts=artifacts)


def states(runtime, archive, trial):
    model, narrow, heads, _, device = runtime
    require(device == torch.device("cpu") and all(not net.training and all(t.device == device and
            (not t.is_floating_point() or t.dtype == torch.float32) for t in net.state_dict().values())
            for net in (model, narrow, heads["varied"])), "Expected frozen FP32 CPU models")
    fingerprint = trial.fingerprint
    ids = dict(parent_reader=fingerprint(narrow.reader), narrow=fingerprint(narrow.cuts), frozen=fingerprint(narrow),
               reader=fingerprint(model.reader), cuts=fingerprint(model.cuts), varied=fingerprint(heads["varied"]))
    require(ids == dict(parent_reader=trial.READER, narrow=archive["narrow"]["state"], frozen=archive["frozen"],
                        reader=archive["models"][str(SEED)]["reader"], cuts=archive["cuts"],
                        varied=archive["heads"]["varied"]["state"]) and ids["cuts"] == trial.INITIAL,
            "Unverified model state")
    return ids


def setup(args, original, archive):
    """Use the original strict safetensors readers without the historical CUDA initializer."""
    device = torch.device("cpu")
    trial = original.trial
    narrow, _ = original.obs.read.load(args.parent, trial.observer.MODEL, device)
    require(trial.attach(narrow, "narrow", args.weights) == archive["narrow"], "Wrong feature extractor")
    mixed = archive["models"][str(SEED)]
    model, cfg = original.obs.read.load(args.model, mixed["model_sha256"], device)
    require(cfg["scripts"] == mixed["training_scripts"] and cfg["stage"] == mixed["stage"]
            and cfg["seed"] == SEED and cfg["arm"] == "mixed", "Unverified reader provenance")
    head = original.prior.context(args.varied, archive["heads"]["varied"]["state"], device)
    runtime = (model, narrow, {"varied":head}, trial.factory("robust"), device)
    return runtime, states(runtime, archive, trial)


def roster(args, original):
    # The historical field validator checks duplicate JSON keys, exact identity fields,
    # dimensions, digests, manifest pin and the closed directory listing, without reading labels.
    gate = argparse.Namespace(input=args.data, input_sha256=args.pin, out=args.out, batch=BATCH,
                              tag=f"numbers42-mixed-{SEED}", mode="standard",
                              model_sha256=original.fields.MODELS[f"numbers42-mixed-{SEED}"])
    regular(args.data/"manifest.jsonl")
    items = original.fields.validate(gate)
    require(len(items) == TOTAL and [r["id"] for r in items] == sorted({r["id"] for r in items}),
            "Require the complete digest-ordered anonymous roster")
    for item in items:
        regular(args.data/item["img"])
    return items


@torch.inference_mode()
def collect(folder, items, runtime, original):
    times, rows, geometry = [], [], sha256()
    for start in range(0, len(items), BATCH):
        tick = monotonic()
        group = items[start:start+BATCH]
        lines = []
        for item in group:
            pixels, converted = original.fields.load_image(folder, item)
            require(not converted, "Require opaque single-frame L PNG")
            lines.append(runtime[3](pixels))
        replies = original.observe(runtime, "line", lines)
        for item, line, info in zip(group, lines, replies, strict=True):
            projection = original.prior.project(line, info)
            geometry.update(original.lock.dump(dict(id=item["id"], **projection)))
            rows.append(dict(item, **info))
        times.append(monotonic()-tick)
    return rows, geometry.hexdigest(), times


def run(args):
    timestamp = datetime.now(timezone.utc).isoformat()
    start = monotonic()
    environment = configure()
    original, archive, receipt = verify(args)
    items = roster(args, original)
    runtime, before = setup(args, original, archive)
    setup_seconds = monotonic()-start
    rows, geometry, times = collect(args.data, items, runtime, original)
    seconds = math.fsum(times)

    # Recheck source bytes, state and original images before publishing any evidence.
    import robust_ink
    require(verify(args)[1:] == (archive, receipt) and states(runtime, archive, original.trial) == before
            and settings() == environment and roster(args, original) == items, "Observer or input drift")
    for item, row in zip(items, rows, strict=True):
        robust_ink.measured((args.data/item["img"]).read_bytes(), item, row)
    args.out.mkdir(mode=0o700)
    path = args.out/"observations.jsonl"
    projection = original.trial.observer.write_observations(path, rows)
    result = dict(tag="support91-varied-mixed-1217", seed=SEED, lock=HISTORY, inputs=args.pin,
                  states=before, **receipt, **environment, batch=BATCH, gap_batch=archive["gap_batch"],
                  word_batch=archive["word_batch"], cut_threshold=archive["threshold"], mask="robust",
                  score_kind="ctc", n=len(rows), gaps=sum(len(r["gaps"]) for r in rows),
                  regions=sum(len(r["words"]) for r in rows), observations_sha256=original.digest(path),
                  predictions_sha256=projection, geometry_sha256=geometry, timestamp=timestamp,
                  setup_seconds=setup_seconds, batch_seconds=times, seconds=seconds, lines_s=len(rows)/seconds)
    with (args.out/"summary.json").open("xb") as f:
        f.write(original.trial.observer.encode(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in (*WEIGHTS, "history", "data", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    run(parser.parse_args())
