"""Offline FP32 observation of blind detector crops with the three frozen Both fits.

One tag per isolated process. The caller checks process order and pins this
observer separately. Supply --inputs-sha256 for the exact hashes.json bytes.
The directory must contain only this compact, sorted JSON file (one final
newline) and images_{width}.npy for each present width. The object has
version="hand-rows74-blind-v1", n=total, buckets=[{width, n, sha256}, ...].
sha256 covers the whole canonical NPY file. Each raw raster is a unique
position in ascending SHA-256 order within its width.

The output uses the page observer's files and summary keys. All margin
frames are retained. Never include labels, source names, routes or boxes.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

import emit_variation as trained
from emit_variation import archive, check, net, reader

LOCK = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
PREVIOUS = "2222471ab143f1b7c42c1408673f443187a1c4c20372d334ccdd894dc31f54bf"
TAGS = ("both-1217", "both-1218", "both-1219")
WIDTHS = (512, 768, 1024, 1280, 1536)
MAX_ROWS = 2500
VERSION = "hand-rows74-blind-v1"


def _sha(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}", s) is not None


def _buckets(doc):
    check(type(doc) is dict and doc.keys() == {"version", "n", "buckets"} and doc["version"] == VERSION
          and type(doc["n"]) is int and 1 <= doc["n"] <= MAX_ROWS and type(doc["buckets"]) is list
          and 1 <= len(doc["buckets"]) <= len(WIDTHS), "Invalid blind receipt")
    previous, total = 0, 0
    for row in doc["buckets"]:
        check(type(row) is dict and row.keys() == {"width", "n", "sha256"}
              and type(row["width"]) is int and row["width"] in WIDTHS and row["width"] > previous
              and type(row["n"]) is int and 1 <= row["n"] <= MAX_ROWS and _sha(row["sha256"]),
              "Invalid or unordered blind bucket")
        previous = row["width"]
        total += row["n"]
    check(total == doc["n"], "Blind total mismatch")
    return doc["buckets"]


def _images(path, width, n, pin):
    # Check *expected* header bytes before allocating, then hash the very
    # buffer given to torch. Never trust a supplied dtype or allocation size.
    shape = (n, 48, width)
    stream = BytesIO()
    np.lib.format.write_array_header_1_0(stream, dict(descr="|u1", fortran_order=False, shape=shape))
    header = stream.getvalue()
    check(path.is_file() and not path.is_symlink() and path.stat().st_size == len(header)+n*48*width,
          "Invalid NPY inventory or byte count")
    with path.open("rb") as f:
        check(f.read(len(header)) == header, "Expected canonical C-order uint8 NPY header")
        a = np.empty(shape, dtype=np.uint8)
        check(f.readinto(a) == a.nbytes and not f.read(1), "Invalid NPY payload")
    digest = sha256(header)
    digest.update(a)
    check(digest.hexdigest() == pin, "Image digest mismatch")
    check((a[:, :, :8] == 255).all() and (a[:, :, -8:] == 255).all(), "Invalid raster margins")
    keys = [sha256(image).digest() for image in a]
    check(sorted(set(keys)) == keys, "Unordered or duplicate image rows")
    return torch.from_numpy(a)


def arrays(root, pin):
    check(_sha(pin) and root.is_dir() and not root.is_symlink(), "Expected pinned blind input")
    path = root/"hashes.json"
    check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2048, "Invalid blind receipt")
    doc = trained._document(path, pin)
    rows = _buckets(doc)
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n"
    check(sha256(canonical.encode()).hexdigest() == pin, "Expected compact sorted blind JSON")
    expected = {f"images_{r['width']}.npy" for r in rows}
    check({p.name for p in root.iterdir()} == expected | {"hashes.json"}, "Unexpected blind inventory")
    return {r["width"]: _images(root/f"images_{r['width']}.npy", r["width"], r["n"], r["sha256"])
            for r in rows}


@torch.inference_mode()
def observe(model, data, out):
    """One warm batch per width. Measure original shapes and unpadded tails."""
    check(not model.training and reader.BATCH == 32 and tuple(data) == tuple(w for w in WIDTHS if w in data)
          and all(x.ndim == 3 and x.shape[1:] == (48, w) and len(x) > 0 and x.is_contiguous()
                  and x.device.type == "cpu" and x.dtype == torch.uint8 for w, x in data.items())
          and 1 <= sum(map(len, data.values())) <= MAX_ROWS, "Changed observation schedule")

    def forward(x):
        y = model(net.transform(x.cuda()))
        check(y.dtype == torch.float32 and y.shape == (len(x), x.shape[-1]//4, 165)
              and torch.isfinite(y).all().item(), "Invalid model output")
        return y, y.argmax(-1).tolist()

    tick = perf_counter()
    for x in data.values():
        forward(x[:reader.BATCH])
    torch.cuda.synchronize()
    warm = perf_counter()-tick
    torch.cuda.reset_peak_memory_stats()
    start = datetime.now(timezone.utc).isoformat()
    records, batches, files = [], [], {}
    for width, x in data.items():
        parts = []
        for offset in range(0, len(x), reader.BATCH):
            t0 = perf_counter()
            y, paths = forward(x[offset:offset+reader.BATCH])
            records.extend(reader.rows(width, offset, paths, "logical"))
            torch.cuda.synchronize()
            t1 = perf_counter()
            parts.append(y.cpu().numpy())
            elapsed = perf_counter()-t1
            check(parts[-1].argmax(-1).tolist() == paths, "Device path mismatch")
            batches.append(dict(width=width, n=len(paths), seconds=t1-t0, copy_seconds=elapsed))
            del y
        full = np.ascontiguousarray(np.concatenate(parts))
        archive.verify(full, width, len(x))
        path = out/f"logits_{width}.npy"
        with path.open("xb") as f:
            np.save(f, full, allow_pickle=False)
        files[path.name] = net.digest(path)
        del parts, full
    check(len(records) == sum(map(len, data.values())), "Incomplete observation")
    for k, name in enumerate(("predictions.jsonl", "paths.jsonl")):
        with (out/name).open("x", encoding="utf8") as f:
            for pair in records:
                print(json.dumps(pair[k], sort_keys=True), file=f)
        files[name] = net.digest(out/name)
    return dict(start=start, batch=reader.BATCH, files=files, batches=batches, n=len(records),
                malformed=sum(raw["malformed"] for _, raw in records), warmup_seconds=warm,
                dtype="float32", tf32=False, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


@torch.inference_mode()
def run(args):
    check(args.pin == LOCK and args.tag in TAGS and _sha(args.inputs_sha256)
          and os.environ.get("HF_HUB_OFFLINE") == "1"
          and not args.out.exists() and not args.out.is_symlink()
          and not any((p/".git").exists() for p in args.out.resolve().parents)
          and all(not args.out.resolve().is_relative_to(p.resolve()) for p in (args.blind, args.checkpoint)),
          "Use reviewed states and a fresh private offline output")
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    tick = perf_counter()
    check(net.digest(Path(trained.__file__)) == PREVIOUS, "Changed verification code")
    meta = trained.verify(args)
    check(meta["source"] == PREVIOUS and meta["condition"] == "both" and meta["arm"] == "logical",
          "Unexpected reader identity")
    meta.update(previous_observer=meta["source"], previous_inputs=meta["inputs"],
                source=net.digest(Path(__file__)), inputs=args.inputs_sha256)
    t0 = perf_counter()
    data = arrays(args.blind, args.inputs_sha256)
    prep = perf_counter()-t0
    model = trained.restore(args.checkpoint, meta["pins"]["weights"])
    torch.cuda.synchronize()
    load = perf_counter()-tick-prep
    args.out.mkdir(mode=0o700)
    stats = observe(model, data, args.out)
    net.write(args.out/"summary.json", dict(**meta, **stats, prep_seconds=prep, load_seconds=load))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("checkpoint", "out", "blind", "lock"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--pin", choices=(LOCK,), required=True)
    cli.add_argument("--inputs-sha256", required=True)
    cli.add_argument("--tag", choices=TAGS, required=True)
    run(cli.parse_args())
