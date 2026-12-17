"""Build or replay two separate private array directories for the training-only line pilot."""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import PIL
from PIL import Image

import inventory as inv

check = inv.check
COUNTS = {"fit": {512: 4395, 768: 5801, 1024: 968, 1280: 67, 1536: 3},
          "blind": {512: 242, 768: 394, 1024: 66}}
MAX_TARGET = 128


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write(path, payload, verify):
    if verify:
        check(path.is_file() and not path.is_symlink() and path.read_bytes() == payload, "Changed stage file")
    else:
        with path.open("xb") as f:
            f.write(payload)


def raster(gray):
    natural, bucket = inv.width(*gray.size)
    pixels = gray.resize((natural, inv.HEIGHT), Image.Resampling.LANCZOS)
    canvas = np.full((inv.HEIGHT, bucket), 255, dtype=np.uint8)
    canvas[:, inv.MARGIN:inv.MARGIN+natural] = np.asarray(pixels)
    return canvas


def target(text, ids, bucket):
    check(0 < len(text) <= MAX_TARGET and inv.minimum(text) <= bucket//inv.STRIDE,
          "Target exceeds array width or CTC frames")
    check(all(c in ids for c in text), "Unexpected character in fit data")
    y = np.zeros(MAX_TARGET, dtype="<i4")
    y[:len(text)] = [ids[c] for c in text]
    return y


def array(path, shape, dtype, verify):
    if verify:
        check(path.is_file() and not path.is_symlink(), "Invalid array path")
        data = np.load(path, allow_pickle=False, mmap_mode="r")
        check(data.shape == shape and data.dtype.str == dtype and data.flags.c_contiguous, "Wrong array layout")
        return data
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape, version=(1, 0))


def process(training, root, verify):
    rows, split, vocab = inv.source(training)
    members, strict = set(split["fit"]), set(split["strict"])
    check(set(split["blind"]) == set(range(len(rows)))-members and strict <= set(split["blind"]),
          "Overlapping or incomplete membership")
    ids = {c: i for i, c in enumerate(vocab["characters"], 1)}
    data, slots = {}, {}
    for name, buckets in COUNTS.items():
        directory = root / name
        if verify:
            check(directory.is_dir() and not directory.is_symlink(), "Bad array directory")
        else:
            directory.mkdir(mode=0o700)
        for bucket, n in buckets.items():
            order = list(range(n))
            random.Random(f"hand-lines-v1/{name}/{bucket}").shuffle(order)
            slots[name, bucket] = order
            group = {"images": array(directory / f"images_{bucket}.npy", (n, inv.HEIGHT, bucket), "|u1", verify)}
            if name == "fit":
                group["targets"] = array(directory / f"targets_{bucket}.npy", (n, MAX_TARGET), "<i4", verify)
                group["lengths"] = array(directory / f"lengths_{bucket}.npy", (n,), "<i4", verify)
            data[name, bucket] = group

    local_index = bytearray()
    for i, (gray, _) in enumerate(inv.images(training, rows)):
        name = "fit" if i in members else "blind"
        pixels = raster(gray)
        bucket = pixels.shape[1]
        check(slots.get((name, bucket)), "Unexpected bin count")
        slot = slots[name, bucket].pop()
        local_index.extend(inv.packed(dict(index=i, split=name, bucket=bucket, slot=slot, strict=i in strict)))
        values = {"images": pixels}
        if name == "fit":
            text = rows[i]["ref"]
            values.update(targets=target(text, ids, bucket), lengths=len(text))
        for key, value in values.items():
            dest = data[name, bucket][key]
            if verify:
                check(np.array_equal(dest[slot], value), "Changed training array on replay")
            else:
                dest[slot] = value
    check(not any(slots.values()), "Unfilled array entries")
    write(root / "index.jsonl", local_index, verify)
    write(root / "vocabulary.json", inv.packed(vocab), verify)

    summary = dict(training_sha256=inv.SOURCE, split_sha256=inv.SPLIT, vocabulary_sha256=inv.VOCAB,
                   inventory_sha256=digest(Path(inv.__file__)), stage_sha256=digest(Path(__file__)),
                   index_sha256=inv.digest(local_index), python=sys.version.split()[0],
                   numpy=np.__version__, pillow=PIL.__version__)
    for name, buckets in COUNTS.items():
        directory = root / name
        hashes = {}
        for bucket in buckets:
            for key, dest in data[name, bucket].items():
                if not verify:
                    dest.flush()
                path = directory / f"{key}_{bucket}.npy"
                hashes[path.name] = digest(path)
        payload = inv.packed(dict(version=f"hand-lines-{name}-v1", n=sum(buckets.values()), sha256=hashes))
        write(directory / "hashes.json", payload, verify)
        check({p.name for p in directory.iterdir()} == {"hashes.json", *hashes}, "Unexpected exported file")
        summary[name + "_sha256"] = inv.digest(payload)
    write(root / "summary.json", inv.packed(summary), verify)
    return summary


def prepare(training, destination, verify=False):
    parent = destination.parent
    check(parent.is_dir() and parent.stat().st_uid == os.getuid() and not parent.stat().st_mode & 0o077
          and not destination.is_symlink() and destination.exists() == verify
          and not any((p / ".git").exists() for p in (destination.resolve(), *destination.resolve().parents)),
          "Use a new private directory outside Git or verify an existing one")
    if verify:
        check(destination.is_dir() and destination.stat().st_uid == os.getuid()
              and not destination.stat().st_mode & 0o077, "Expected private stage")
        return process(training, destination, True)
    with TemporaryDirectory(dir=parent) as scratch:
        root = Path(scratch) / "stage"
        root.mkdir(mode=0o700)
        result = process(training, root, False)
        check(not destination.exists() and not destination.is_symlink(), "Destination appeared during processing")
        root.rename(destination)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--verify", action="store_true")
    print(inv.packed(prepare(**vars(parser.parse_args()))).decode().strip())
