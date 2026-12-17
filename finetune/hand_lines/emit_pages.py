"""FP32 handwritten line observations for the frozen page-layout study (no page metadata)."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import emit_variation as trained
from emit_variation import archive, reader, net, check

LOCK = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
INPUTS = "029f6363c6e2982943ac67d9d581fa8a2a104d3d1f527c90849dbbf7f70919c6"
TAGS = tuple(t for t in trained.TAGS if t.startswith(("original-", "both-")))
BUCKETS = {512: 562, 768: 849, 1024: 82, 1280: 5, 1536: 1}


def arrays(root):
    check(root.is_dir() and not root.is_symlink(), "Missing blind directory")
    hashes = trained._document(root/"hashes.json", INPUTS)
    check(set(hashes) == {f"images_{w}.npy" for w in BUCKETS}
          and {p.name for p in root.iterdir()} == {"hashes.json", *hashes}, "Unexpected inputs")
    result = {}
    for w, n in BUCKETS.items():
        path = root/f"images_{w}.npy"
        check(net.digest(path) == hashes[path.name], "Image digest mismatch")
        with path.open("rb") as source:
            a = np.load(source, allow_pickle=False)
            check(not source.read(1), "Trailing data")
        check(a.shape == (n, 48, w) and a.flags.c_contiguous and a.dtype == np.uint8
              and (a[:, :, :8] == 255).all() and (a[:, :, -8:] == 255).all(), "Invalid raster")
        keys = [sha256(x).digest() for x in a]
        check(sorted(set(keys)) == keys, "Changed input order or duplicates")
        result[w] = torch.from_numpy(a)
    return result


def observe(model, data, out):
    """Retain every margin frame, in the same evaluation mode as study 61."""
    check(not model.training and tuple(data) == tuple(BUCKETS), "Invalid observer mode")

    def forward(x):
        y = model(net.transform(x.cuda()))
        check(y.dtype == torch.float32 and y.shape == (len(x), x.shape[-1]//4, 165)
              and torch.isfinite(y).all().item(), "Bad model output")
        return y, y.argmax(-1).tolist()

    t0 = perf_counter()
    for x in data.values():
        forward(x[:reader.BATCH])
    torch.cuda.synchronize()
    warm = perf_counter()-t0
    torch.cuda.reset_peak_memory_stats()
    start = datetime.now(timezone.utc).isoformat()
    records, batches, files = [], [], {}
    for w, x in data.items():
        parts = []
        for i in range(0, len(x), reader.BATCH):
            t0 = perf_counter()
            y, paths = forward(x[i:i+reader.BATCH])
            records.extend(reader.rows(w, i, paths, "logical"))
            torch.cuda.synchronize()
            t1 = perf_counter()
            parts.append(y.cpu().numpy())
            elapsed = perf_counter()-t1
            check(parts[-1].argmax(-1).tolist() == paths, "Device path mismatch")
            batches.append(dict(width=w, n=len(paths), seconds=t1-t0, copy_seconds=elapsed))
            del y
        full = np.ascontiguousarray(np.concatenate(parts))
        archive.verify(full, w, BUCKETS[w])
        path = out/f"logits_{w}.npy"
        with path.open("xb") as f:
            np.save(f, full, allow_pickle=False)
        files[path.name] = net.digest(path)
    check(len(records) == sum(BUCKETS.values()), "Incomplete observation")
    for index, name in enumerate(("predictions.jsonl", "paths.jsonl")):
        with (out/name).open("x", encoding="utf8") as f:
            for pair in records:
                print(json.dumps(pair[index], sort_keys=True), file=f)
        files[name] = net.digest(out/name)
    return dict(start=start, batch=reader.BATCH, files=files, batches=batches, n=len(records),
                malformed=sum(raw["malformed"] for _, raw in records), warmup_seconds=warm,
                dtype="float32", tf32=False, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


@torch.inference_mode()
def run(args):
    check(args.pin == LOCK and args.tag in TAGS and os.environ.get("HF_HUB_OFFLINE") == "1"
          and not args.out.exists() and not args.out.is_symlink()
          and not any((p/".git").exists() for p in args.out.resolve().parents)
          and all(not args.out.resolve().is_relative_to(p.resolve()) for p in (args.blind, args.checkpoint)),
          "Use only reviewed models and fresh private offline output")
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    tick = perf_counter()
    meta = trained.verify(args)
    meta.update(previous_observer=meta["source"], previous_inputs=meta["inputs"],
                source=net.digest(Path(__file__)), inputs=INPUTS)
    prep = perf_counter()
    data = arrays(args.blind)
    prep = perf_counter()-prep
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
    cli.add_argument("--tag", choices=TAGS, required=True)
    run(cli.parse_args())
