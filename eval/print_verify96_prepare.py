"""Prepare complete number fields. Only the training stage can receive a reference receipt."""
import argparse
from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import PIL

ROOT = Path(__file__).resolve().parents[1]/"finetune"/"printed_words"
sys.path.insert(0, str(ROOT))
import ink
import verify96_data as data
from ink import require


def labels(folder, receipt, items):
    if __package__:
        from . import print_panel96 as panel
    else:
        import print_panel96 as panel
    require(data.pin(receipt) and folder.name == "train", "Expected the sealed training split")
    refs = panel.load(folder, receipt)
    require(len(refs) == len(items) and all({k: row[k] for k in ink.KEYS} == item
            for row, item in zip(refs, items, strict=True)) and Counter(r["view"] for r in refs) == data.LABEL_COUNTS,
            "Changed training targets or source order")
    return refs


def prepare(split, folder, inputs, out, panel=None):
    started = monotonic()
    data.private(folder)
    data.private(out.parent)
    require(split in data.COUNT and folder.name == "inputs" and folder.parent.name == split
            and not out.resolve().is_relative_to(folder.parent.resolve()) and (panel is not None) == (split == "train"),
            "Incorrect split, label access or output location")
    code = data.sources()
    data.private(folder/"manifest.jsonl", False)
    items = ink.manifest(folder, inputs)
    require(len(items) == data.COUNT[split] and [r["id"] for r in items] == sorted({r["id"] for r in items})
            and all(r.keys() == ink.KEYS and data.pin(r["id"]) and r["id"] == r["image_sha256"]
                    and r["img"] == r["id"]+".png" and type(r["width"]) is type(r["height"]) is int
                    and (r["width"], r["height"]) == (512, 80) for r in items), "Unexpected anonymous inputs")
    refs = labels(folder.parent, panel, items) if panel is not None else None
    out.mkdir(mode=0o700)
    with ExitStack() as stack:
        bands = stack.enter_context((out/"bands.u8").open("xb"))
        if refs is not None:
            targets = stack.enter_context((out/"targets.u8").open("xb"))
            sizes = stack.enter_context((out/"lengths.u8").open("xb"))
        for j, image in enumerate(items):
            file = folder/image["img"]
            data.private(file, False)
            bands.write(data.normalize(ink.load_image(folder, image)).tobytes())
            if refs is not None:
                target, length = data.target(refs[j])
                targets.write(target.tobytes())
                sizes.write(bytes([length]))
    require(ink.manifest(folder, inputs) == items and data.sources() == code,
            "Changed inventory or image preparation")
    info = dict(split=split, n=len(items), sources=code, inputs=inputs, numpy=np.__version__,
                pillow=PIL.__version__, files={p.name: data.digest(p) for p in out.iterdir()})
    if refs is not None:
        require(data.digest(folder.parent/"summary.json") == panel, "Training reference changed")
        info.update(panel=panel, counts=data.LABEL_COUNTS, symbols=data.ALPHABET)
    info["seconds"] = monotonic()-started
    signature = data.write(out/"summary.json", info)
    data.arrays(out, signature, split)
    return signature


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("split", choices=data.COUNT)
    cli.add_argument("folder", type=Path)
    cli.add_argument("inputs")
    cli.add_argument("out", type=Path)
    cli.add_argument("--panel")
    print(prepare(**vars(cli.parse_args())))
