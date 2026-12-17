"""Freeze the number data once, then fit only the word recognizer in a fresh process per arm."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from ink import HEIGHT, WIDTH, digest, require
import numeral_batches as panels
import read_scratch
from scratch_net import ARCH
from supplement import COLUMNS
from train_cuts import PARENT, fingerprint
from train_scratch import train_reader

SEEDS = (1217, 1218, 1219)
BATCH = 192
EPOCHS = 6
LR = .00015
FILES = ("ink.py", "scratch_net.py", "read_scratch.py", "scratch_data.py", "train_scratch.py",
         "supplement.py", "cut_training_data.py", "train_cuts.py", "numeral_batches.py", "train_numerals.py")


def sources():
    return {f: digest(Path(__file__).with_name(f)) for f in FILES}


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, report):
    with path.open("x") as f:
        print(json.dumps(report, sort_keys=True, allow_nan=False), file=f)


def prepare(args):
    require(not torch.cuda.is_available(), "Prepare with CPU only")
    start = time.monotonic()
    tensors, info = panels.prepare(args.full, args.syllables, args.numerals, args.pin)
    info.update(scripts=sources(), torch=str(torch.__version__))
    save_json(args.out / "dataset.json", info)
    path = args.out / "panels.safetensors"
    save_file(tensors, path, metadata={"dataset_sha256": digest(args.out / "dataset.json")})
    summary = dict(dataset=digest(args.out / "dataset.json"), tensors=file_hash(path),
                   seconds=time.monotonic() - start, bytes=path.stat().st_size)
    save_json(args.out / "receipt.json", summary)
    print("CPU stage", digest(args.out / "receipt.json"), summary, flush=True)


def load(root, pin, arm, alphabet, device):
    """Read only one supplemental panel. Development metrics cannot enter training batches."""
    manifest = root / "receipt.json"
    path = root / "panels.safetensors"
    meta = root / "dataset.json"
    require(arm in panels.ARMS and all(f.is_file() and not f.is_symlink() for f in (manifest, path, meta))
            and digest(manifest) == pin, "Unexpected panel receipt")
    receipt = json.loads(manifest.read_bytes())
    require(digest(meta) == receipt["dataset"] and file_hash(path) == receipt["tensors"],
            "Changed staged data")
    recipe = json.loads(meta.read_bytes())
    require(recipe["scripts"] == sources() and recipe["alphabet"] == alphabet and
            recipe["version"] == panels.VERSION and recipe["count"] == panels.COUNT and
            recipe["prior"] == panels.PRIOR and recipe["torch"] == str(torch.__version__),
            "Unexpected panel configuration")
    expected = {f"{a}.{k}" for a in (*panels.ARMS, "lexical", "syllables", "dev") for k in COLUMNS}
    schema = {"word_images": (torch.uint8, (HEIGHT, WIDTH)), "frames": (torch.int64, ()),
              "targets": (torch.int32, (24,)), "sizes": (torch.int64, ())}
    with safe_open(path, framework="pt", device="cpu") as reader:
        require(set(reader.keys()) == expected and reader.metadata() == {"dataset_sha256": receipt["dataset"]},
                "Unexpected tensor set")

        def group(name):
            arrays = {}
            n = 4736 if name == "dev" else panels.COUNT
            for key in COLUMNS:
                x = reader.get_tensor(f"{name}.{key}")
                dtype, tail = schema[key]
                require(x.shape == (n, *tail) and x.dtype == dtype, "Unexpected panel tensor schema")
                arrays[key] = x.to(device)
            return arrays

        shared = [group(name) for name in ("lexical", "syllables", arm)]
        train = {k: torch.cat([d[k] for d in shared]) for k in COLUMNS}
        dev = group("dev")
    ids = dev.pop("targets").tolist()
    lengths = dev.pop("sizes").tolist()
    require(all(0 < n <= 24 and all(0 < i <= len(alphabet) for i in row[:n]) and not any(row[n:])
                for row, n in zip(ids, lengths, strict=True)), "Invalid monitoring target")
    dev["texts"] = ["".join(alphabet[j-1] for j in row[:n]) for row, n in zip(ids, lengths, strict=True)]
    return train, dev, recipe


def run(args):
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S" and
            torch.__version__ == "2.8.0+cu128", "Use one reserved lab card")
    start = time.monotonic()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    model, parent = read_scratch.load(args.parent, PARENT, "cuda")
    model.cuts.eval().requires_grad_(False)
    frozen = fingerprint(model.cuts)
    model.reader.stem.to(memory_format=torch.channels_last)
    data, dev, recipe = load(args.panel, args.pin, args.arm, model.alphabet, "cuda")
    require(parent["stage"] == recipe["parent_data"] and parent["extension"]["stage"] == recipe["syllables"]
            and all(parent["scripts"][k] == recipe["scripts"][k] for k in parent["scripts"]),
            "Parent and rehearsal mismatch")
    torch.cuda.synchronize()
    count = len(data["frames"])
    cfg = dict(architecture=ARCH, parent=PARENT, panel=args.pin, arm=args.arm, alphabet=model.alphabet,
               seed=args.seed, batch=BATCH, epochs=EPOCHS, boundary_epochs=0, frozen_cuts=frozen,
               stage=recipe["stage"], scripts=recipe["scripts"], peak_lr=LR, rows=count,
               steps=count // BATCH * EPOCHS, gpu=str(torch.cuda.get_device_properties(0).uuid),
               torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               timestamp=datetime.now(timezone.utc).isoformat(), staging_seconds=time.monotonic()-start)
    config_path = args.out / "config.json"
    save_json(config_path, cfg)
    fit = time.monotonic()
    history = train_reader(model, data, dev, EPOCHS, BATCH, LR)
    torch.cuda.synchronize()
    duration = time.monotonic() - fit
    require(fingerprint(model.cuts) == frozen and all(math.isfinite(r["loss"]) for r in history),
            "Boundary parameters changed or non-finite training loss")
    state = {k: value.detach().contiguous().cpu() for k, value in model.state_dict().items()}
    require(all(torch.isfinite(x).all() for x in state.values()), "Invalid final weights")
    path = args.out / "printed.safetensors"
    save_file(state, path, metadata=dict(architecture=ARCH, alphabet=model.alphabet,
                                         training=recipe["stage"], config_sha256=digest(config_path)))
    result = dict(cfg, recognition=history, boundaries=[], model_sha256=digest(path),
                  reader_sha256=fingerprint(model.reader), fit_seconds=duration,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  total_seconds=time.monotonic()-start)
    save_json(args.out / "training.json", result)
    print("finished", args.arm, args.seed, result["model_sha256"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, paths in (("prepare", ("full", "syllables", "numerals")), ("fit", ("parent", "panel"))):
        cmd = modes.add_parser(mode)
        for key in (*paths, "out"):
            cmd.add_argument("--" + key, type=Path, required=True)
        cmd.add_argument("--pin", required=True)
        if mode == "fit":
            cmd.add_argument("--arm", choices=panels.ARMS, required=True)
            cmd.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, exist_ok=False)
    (prepare if args.mode == "prepare" else run)(args)
