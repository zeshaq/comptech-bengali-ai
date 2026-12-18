"""Prepare 8-bit full bands for study 91. Train alone accepts a reference receipt."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import time

import numpy as np
import PIL

SRC = Path(__file__).resolve().parents[1]/"finetune"/"printed_words"
sys.path.insert(0, str(SRC))
import ink
import support91_data as data
from ink import require


def train_labels(inputs, panel, items):
    if __package__:
        from . import print_panel91 as source
    else:
        import print_panel91 as source
    require(inputs.parent.name == "train" and inputs.name == "inputs" and data.pin(panel),
            "Only the training split supplies targets")
    groups, _ = source.load(inputs.parent, panel)
    refs = sorted(record for entries in groups.values() for record in entries)
    require(len(groups) == 1024 and len(refs) == len(items)
            and all(i == j and item == items[j] and item == {k: ref[k] for k in ink.KEYS}
                    for j, (i, ref, item) in enumerate(refs)), "Misaligned training references")
    return [r["words"] for _, r, _ in refs]


def prepare(split, inputs, pin, out, panel=None):
    started = time.monotonic()
    data.private(inputs)
    data.private(out.parent)
    require(inputs.parent.name == split and inputs.name == "inputs" and data.pin(pin)
            and (panel is not None) == (split == "train") and inputs.absolute() not in out.absolute().parents,
            "Use the appropriate split, location and label access")
    sources = data.sources()
    items = ink.manifest(inputs, pin)
    require(len(items) == data.COUNT[split] and [r["id"] for r in items] == sorted({r["id"] for r in items}),
            "Wrong input sequence")
    labels = train_labels(inputs, panel, items) if panel is not None else None
    out.mkdir(mode=0o700)
    totals, fields, empty = np.zeros(3, dtype=np.int64), 0, 0
    with ExitStack() as stack:
        images = stack.enter_context((out/"bands.u8").open("xb"))
        if labels is not None:
            targets = stack.enter_context((out/"targets.u8").open("xb"))
        for i, item in enumerate(items):
            pixels = ink.load_image(inputs, item)
            images.write(data.normalize(pixels).tobytes())
            if labels is not None:
                maps, n = data.targets(labels[i], item["width"])
                fields += n
                empty += n == 0
                totals += maps.sum(axis=1, dtype=np.int64)
                targets.write(maps.tobytes())
    require(ink.manifest(inputs, pin) == items and data.sources() == sources, "Changed inputs or code")
    meta = dict(split=split, n=len(items), inputs=pin, sources=sources, numpy=np.__version__,
                pillow=PIL.__version__, files={p.name: data.digest(p) for p in out.iterdir()})
    if labels is not None:
        meta["panel"] = panel
        meta["targets"] = dict(positive=totals.tolist(), fields=fields, no_numeric=empty,
                               collisions=(fields - totals[1:]).tolist())
    meta["seconds"] = time.monotonic() - started
    receipt = data.write(out/"summary.json", meta)
    data.arrays(out, receipt, split)
    return receipt


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("split", choices=data.COUNT)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("pin")
    parser.add_argument("out", type=Path)
    parser.add_argument("--panel")
    print(prepare(**vars(parser.parse_args())))
