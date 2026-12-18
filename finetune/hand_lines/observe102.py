"""Read the four slot-preserving study 102 buckets on CPU with one frozen study 61 Both fit.

Run with Python -IB. Pass the exact new hashes.json SHA-256 as --inputs.
Repeated masked rasters keep their study 98 positions, including batch tails.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent
OBSERVER = "6f60b9bc04616e3ca02fd52ad73f9cac3e67d2c62012c4ed4ac9fbced13abb3a"
PROTOCOL = "8fee86ed13b233d15194e5940c43c5ba64e0ae0212468b1e57b692f135703ea5"
VERSION = "hand-common102-blind-v1"
BUCKETS = ((512, 407), (768, 836), (1024, 162), (1280, 4))
COUNT = 1409


def isolate():
    # Set these before importing observe98, which imports the numerical libraries.
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MKL_NUM_THREADS="4", OMP_NUM_THREADS="4",
                      MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1",
                      ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT",
                      TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")


if __name__ == "__main__":
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError("Run the observer with python -IB")
    os.umask(0o077)
    isolate()

if (ROOT/"observe98.py").is_symlink() or sha256((ROOT/"observe98.py").read_bytes()).hexdigest() != OBSERVER:
    raise ValueError("Changed study 98 observer")
if __name__ == "__main__" or __package__:
    sys.path.insert(0, str(ROOT))

import observe98 as prior

check, private, net = prior.check, prior.private, prior.net
np, torch = prior.np, prior.torch
SEEDS, BATCH, LOCK = prior.SEEDS, prior.BATCH, prior.LOCK


def sources():
    check(Path(prior.__file__).absolute() == ROOT/"observe98.py", "Unexpected observer import")
    files = prior.sources()
    files.update({path.name: net.digest(path) for path in (ROOT/"COMMON102.md", Path(__file__))})
    check(files["observe98.py"] == OBSERVER and files["COMMON102.md"] == PROTOCOL,
          "Changed observer or study protocol")
    return files


def images(path, width, n, pin):
    """Hash the bounded bytes actually passed to torch. Never sort or deduplicate."""
    private(path)
    shape = (n, 48, width)
    header = BytesIO()
    np.lib.format.write_array_header_1_0(header, dict(descr="|u1", fortran_order=False, shape=shape))
    expected = header.getvalue()
    check(path.stat().st_size == len(expected)+n*48*width, "Wrong image file size")
    with path.open("rb") as f:
        check(f.read(len(expected)) == expected, "Expected canonical C-order uint8 NPY v1")
        pixels = np.empty(shape, dtype=np.uint8)
        check(f.readinto(pixels) == pixels.nbytes and not f.read(1), "Truncated or extended image array")
    digest = sha256(expected)
    digest.update(pixels)
    check(digest.hexdigest() == pin, "Image digest mismatch")
    check((pixels[:, :, :8] == 255).all() and (pixels[:, :, -8:] == 255).all(), "Invalid raster margins")
    return torch.from_numpy(pixels)


def arrays(root, pin):
    """Authenticate the exact width schedule and the caller's external inventory digest."""
    private(root, True)
    manifest = root/"hashes.json"
    private(manifest)
    check(prior.old._sha(pin) and manifest.stat().st_size <= 2048, "Invalid inventory digest or size")
    doc = prior.trained._document(manifest, pin)
    check(doc.keys() == {"version", "n", "buckets"} and doc["version"] == VERSION
          and type(doc["n"]) is int and doc["n"] == COUNT and type(doc["buckets"]) is list
          and len(doc["buckets"]) == len(BUCKETS), "Changed common-crop inventory")
    for row, (width, n) in zip(doc["buckets"], BUCKETS, strict=True):
        check(type(row) is dict and row.keys() == {"width", "n", "sha256"}
              and type(row["width"]) is type(row["n"]) is int and (row["width"], row["n"]) == (width, n)
              and prior.old._sha(row["sha256"]), "Wrong width, count, digest or slot order")
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n"
    check(sha256(canonical.encode()).hexdigest() == pin, "Expected compact sorted JSON and final LF")
    check({p.name for p in root.iterdir()} == {"hashes.json", *(f"images_{w}.npy" for w, _ in BUCKETS)},
          "Unexpected blind inventory")
    return {w: images(root/f"images_{w}.npy", w, n, row["sha256"])
            for (w, n), row in zip(BUCKETS, doc["buckets"], strict=True)}


def verify_outputs(out, stats):
    private(out, True)
    files = stats["files"]
    expected = {"paths.jsonl", "predictions.jsonl", *(f"logits_{w}.npy" for w, _ in BUCKETS)}
    check(files.keys() == expected == {p.name for p in out.iterdir()}, "Changed output inventory")
    for name in expected:
        private(out/name)
        check(net.digest(out/name) == files[name], "Changed observation file")
    schedule = [(w, min(BATCH, n-i)) for w, n in BUCKETS for i in range(0, n, BATCH)]
    check(stats["batch"] == BATCH and stats["n"] == COUNT
          and [(b["width"], b["n"]) for b in stats["batches"]] == schedule, "Changed batch schedule")


def run(checkpoint_dir, lock, blind, inputs, seed, out):
    env = prior.configure()
    private(out.parent, True)
    check(not os.path.lexists(out) and out.absolute() == out.resolve()
          and not any(out.resolve().is_relative_to(p.resolve()) for p in (blind, lock.parent, checkpoint_dir))
          and not blind.resolve().is_relative_to(lock.parent.resolve()), "Use a fresh separate output")
    tick = perf_counter()
    code = sources()
    meta = prior.checkpoint(checkpoint_dir, lock, seed)
    model = prior.restore(checkpoint_dir, meta["pins"]["weights"])
    initial = prior.fingerprint(model)
    prepared = perf_counter()
    data = arrays(blind, inputs)
    prep = perf_counter()-prepared
    out.mkdir(mode=0o700)
    stats = prior.observe(model, data, out)
    reloaded = arrays(blind, inputs)
    check(initial == prior.fingerprint(model) and meta == prior.checkpoint(checkpoint_dir, lock, seed)
          and code == sources() and env == prior.settings() and tuple(data) == tuple(reloaded)
          and all(torch.equal(data[w], x) for w, x in reloaded.items()), "Observation drift")
    verify_outputs(out, stats)
    info = dict(**meta, **stats, env=env, source=code["observe102.py"], sources=code, inputs=inputs,
                load_seconds=prepared-tick, prep_seconds=prep, elapsed_seconds=perf_counter()-tick,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    net.write(out/"summary.json", info)
    private(out/"summary.json")
    return net.digest(out/"summary.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--checkpoint", type=Path, dest="checkpoint_dir", required=True)
    for name in ("lock", "blind", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--inputs", required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    print(run(**vars(cli.parse_args())))
