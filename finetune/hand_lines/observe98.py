"""Offline FP32 CPU emissions for Guard 98. Run one sealed Both checkpoint per process.

--lock points to the study 61 models.lock. --inputs is the digest of the blind
hashes.json. The caller seals the three summaries in seed order before decoding.
copy_seconds measures a CPU copy into an independent C-order float32 array.
max_rss_kib is peak resident process size on Linux, including file verification.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter


def isolate():
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MKL_NUM_THREADS="4", OMP_NUM_THREADS="4",
                      MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1",
                      ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT",
                      TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")


if __name__ == "__main__":
    os.umask(0o077)
    isolate()

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__" or __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np
import safetensors
from safetensors.torch import load as load_state
import torch

import emit_rows74 as old

net, trained, reader, check = old.net, old.trained, old.reader, old.check
LOCK = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
PROTOCOL = "d5f8c7d5e9827f8880c6b75b21bb7c051109c22b2bb926566cc220d70c5e3a13"
OBSERVER = "20875168bed2c83f2121e11224987a1983a4d3fb7c15f90b9a94f4fbd67e5dd9"
SEEDS = (1217, 1218, 1219)
BATCH = 32
LIMIT = 1410
WEIGHTS = "lines.safetensors"


def sources():
    modules = (old, trained, old.archive, reader, net, trained.order)
    paths = [Path(m.__file__) for m in modules]
    check(all(p.absolute() == ROOT/(m.__name__+".py") and p.resolve() == p.absolute()
              for m, p in zip(modules, paths, strict=True)) and old.LOCK == LOCK
          and reader.BATCH == BATCH and trained.order.CLASSES == 165, "Changed line reader dependencies")
    pins = (OBSERVER, old.PREVIOUS, trained.EMITTER, trained.LOADER,
            trained.TRAINING["line_crnn.py"], trained.TRAINING["order.py"])
    files = {p.name: net.digest(p) for p in (*paths, ROOT/"GUARD98.md", Path(__file__))}
    check(all(files[p.name] == h for p, h in zip(paths, pins, strict=True))
          and files["GUARD98.md"] == PROTOCOL, "Changed reader source or method")
    return files


def settings():
    info = dict(device="cpu", threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled() and torch.backends.mkldnn.deterministic,
                mkl=torch.backends.mkl.is_available(),
                mkldnn=torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled,
                tf32=torch.backends.cuda.matmul.allow_tf32, conv_tf32=torch.backends.cudnn.allow_tf32,
                dtype=str(torch.get_default_dtype()).removeprefix("torch."))
    check(info == dict(device="cpu", threads=4, interop_threads=1, deterministic=True, mkl=True,
                       mkldnn=True, tf32=False, conv_tf32=False, dtype="float32")
          and torch.get_float32_matmul_precision() == "highest" and not torch.is_autocast_enabled("cpu")
          and not torch.cuda.is_initialized() and os.getenv("CUDA_VISIBLE_DEVICES") == ""
          and os.getenv("HF_HUB_OFFLINE") == "1", "Unexpected CPU settings")
    return dict(info, python=platform.python_version(), numpy=np.__version__,
                torch=str(torch.__version__), safetensors=safetensors.__version__)


def configure():
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized(), "Require CPU isolation")
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(1217)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = True
    torch.backends.mkldnn.deterministic = True
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return settings()


def private(path, directory=False):
    check(path.absolute() == path.resolve()
          and (path.is_dir() if directory else path.is_file() and path.stat().st_nlink == 1)
          and path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077
          and not any(os.path.lexists(p/".git") for p in (path, *path.parents)),
          "Use direct private storage outside repositories")


def checkpoint(folder, lock, seed):
    """Bind the original training receipts without invoking the historical GPU runtime."""
    tag = f"both-{seed}"
    check(type(seed) is int and seed in SEEDS and lock.name == "models.lock" and folder == lock.parent/tag,
          "Expected the selected Both checkpoint beside the lock")
    private(lock.parent, True)
    private(lock)
    private(folder, True)
    names = ("config.json", "training.json", WEIGHTS)
    check({p.name for p in folder.iterdir()} == set(names), "Changed checkpoint inventory")
    for name in names:
        private(folder/name)
    doc = trained._document(lock, LOCK)
    check(doc["schedule"] == list(trained.TAGS) and doc["models"].keys() == set(trained.TAGS)
          and doc["observer"] == old.PREVIOUS and doc["emitter"] == trained.EMITTER
          and doc["loader"] == trained.LOADER and doc["scripts"] == trained.TRAINING
          and doc["version"] == net.NAME and doc["inputs"] == net.BLIND_PIN, "Changed training lock")
    pins = doc["models"][tag]
    config, fit = (trained._document(folder/name, pins[key])
                   for name, key in zip(names[:2], ("config", "training"), strict=True))
    expected = dict(env=doc["env"], version=net.NAME, inputs=net.TRAIN_PIN, scripts=trained.TRAINING,
                    condition="both", seed=seed, extra_seed=seed+61000, arm="logical", dtype="bfloat16",
                    tf32=False, n=11234, params=6766725, batch=64, warmup_steps=537, peak_lr=.0012)
    check(all(config[k] == v for k, v in expected.items()) and all(fit[k] == v for k, v in config.items())
          and fit["steps"] == 11456 and len(fit["epochs"]) == 64
          and all(e["epoch"] == i and e["steps"] == i*179 for i, e in enumerate(fit["epochs"], 1))
          and fit["weights"] == pins["weights"] == net.digest(folder/WEIGHTS), "Unverified final state")
    return dict(lock=LOCK, tag=tag, pins=pins, seed=seed, condition="both", arm="logical",
                previous_observer=doc["observer"], previous_inputs=doc["inputs"],
                emitter=doc["emitter"], loader=doc["loader"])


def restore(folder, pin):
    raw = (folder/WEIGHTS).read_bytes()
    check(sha256(raw).hexdigest() == pin, "Weight digest changed")
    state = load_state(raw)
    model = net.LineReader()
    template = model.state_dict()
    check(state.keys() == template.keys() and sum(p.numel() for p in model.parameters()) == 6766725
          and all(t.shape == template[k].shape and t.dtype == template[k].dtype
                  and t.device.type == "cpu" and torch.isfinite(t).all()
                  and (not k.endswith(".running_var") or t.min() >= 0)
                  and (not k.endswith(".num_batches_tracked") or t.item() == 11456)
                  for k, t in state.items()), "Incompatible final tensors")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def fingerprint(model):
    digest = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode()+b"\0")
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def arrays(root, pin):
    """Reuse the reviewed canonical NPY, margins, uniqueness and raster order checks."""
    private(root, True)
    path = root/"hashes.json"
    private(path)
    check(old._sha(pin) and path.stat().st_size <= 2048, "Invalid inventory digest or size")
    doc = trained._document(path, pin)
    buckets = old._buckets(doc)
    check(doc["n"] <= LIMIT, "More observations than source proposals")
    for row in buckets:
        private(root/f"images_{row['width']}.npy")
    return old.arrays(root, pin)


def forward(model, pixels):
    y = model(net.transform(pixels))
    check(y.device.type == "cpu" and y.dtype == torch.float32
          and y.shape == (len(pixels), pixels.shape[-1]//4, 165) and torch.isfinite(y).all(),
          "Invalid reader output")
    return y


@torch.inference_mode()
def probe(model):
    """Two deterministic invented forwards. No warmup on the private observation set."""
    x = torch.arange(BATCH*48*512, dtype=torch.int32).reshape(BATCH, 48, 512)
    x = ((x*37+x//127) % 256).to(torch.uint8)
    x[:, :, :8] = x[:, :, -8:] = 255
    first = forward(model, x).contiguous().numpy().tobytes()
    check(first == forward(model, x).contiguous().numpy().tobytes(), "Non-reproducible CPU reader")
    return sha256(first).hexdigest()


@torch.inference_mode()
def observe(model, data, out):
    check(not model.training and not any(p.requires_grad for p in model.parameters())
          and tuple(data) == tuple(w for w in old.WIDTHS if w in data)
          and all(x.ndim == 3 and x.shape[1:] == (48, w) and len(x) and x.is_contiguous()
                  and x.device.type == "cpu" and x.dtype == torch.uint8 for w, x in data.items())
          and 1 <= sum(map(len, data.values())) <= LIMIT, "Changed observation schedule")
    tick = perf_counter()
    repeat = probe(model)
    warm = perf_counter()-tick
    start = datetime.now(timezone.utc).isoformat()
    records, batches, files = [], [], {}
    for width, x in data.items():
        table = np.empty((len(x), width//4, 165), dtype="<f4")
        for lo in range(0, len(x), BATCH):
            tick = perf_counter()
            y = forward(model, x[lo:lo+BATCH])
            paths = y.argmax(-1).tolist()
            records.extend(reader.rows(width, lo, paths, "logical"))
            copied = perf_counter()
            dest = table[lo:lo+len(y)]
            np.copyto(dest, y.numpy(), casting="no")
            elapsed = perf_counter()-copied
            check(elapsed > 0 and copied > tick and dest.argmax(-1).tolist() == paths, "CPU path mismatch")
            batches.append(dict(width=width, n=len(y), seconds=copied-tick, copy_seconds=elapsed))
        old.archive.verify(table, width, len(x))
        path = out/f"logits_{width}.npy"
        with path.open("xb") as stream:
            np.save(stream, table, allow_pickle=False)
        files[path.name] = net.digest(path)
    check(len(records) == sum(map(len, data.values())), "Incomplete observation")
    for index, name in enumerate(("predictions.jsonl", "paths.jsonl")):
        with (out/name).open("x", encoding="utf8") as stream:
            for pair in records:
                print(json.dumps(pair[index], sort_keys=True, allow_nan=False), file=stream)
        files[name] = net.digest(out/name)
    return dict(start=start, batch=BATCH, files=files, batches=batches, n=len(records),
                malformed=sum(raw["malformed"] for _, raw in records), warmup_seconds=warm,
                probe_sha256=repeat, dtype="float32", tf32=False)


def run(checkpoint_dir, lock, blind, inputs, seed, out):
    env = configure()
    private(out.parent, True)
    check(not os.path.lexists(out) and out.absolute() == out.resolve()
          and not any(out.resolve().is_relative_to(p.resolve()) for p in (blind, lock.parent))
          and not blind.resolve().is_relative_to(lock.parent.resolve()), "Use a fresh separate output")
    tick = perf_counter()
    code = sources()
    meta = checkpoint(checkpoint_dir, lock, seed)
    model = restore(checkpoint_dir, meta["pins"]["weights"])
    initial = fingerprint(model)
    prepared = perf_counter()
    data = arrays(blind, inputs)
    prep = perf_counter()-prepared
    out.mkdir(mode=0o700)
    stats = observe(model, data, out)
    reloaded = arrays(blind, inputs)
    check(fingerprint(model) == initial and meta == checkpoint(checkpoint_dir, lock, seed)
          and code == sources() and env == settings() and data.keys() == reloaded.keys()
          and all(torch.equal(data[w], x) for w, x in reloaded.items())
          and {p.name for p in out.iterdir()} == set(stats["files"])
          and all(net.digest(out/k) == pin for k, pin in stats["files"].items()), "Observation drift")
    info = dict(**meta, **stats, env=env, source=code["observe98.py"], sources=code, inputs=inputs,
                load_seconds=prepared-tick, prep_seconds=prep, elapsed_seconds=perf_counter()-tick,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    net.write(out/"summary.json", info)
    return net.digest(out/"summary.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--checkpoint", type=Path, dest="checkpoint_dir", required=True)
    for name in ("lock", "blind", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--inputs", required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    print(run(**vars(cli.parse_args())))
