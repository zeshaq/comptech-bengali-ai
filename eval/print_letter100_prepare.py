"""Normalize whole blind fields. Only train can supply an externally pinned reference manifest."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"finetune"/"printed_words"
sys.path.insert(0, str(ROOT))
import ink
import letter100_storage as store

data, require = store.data, ink.require


def target(row):
    center = row.get("center_x")
    require(row["view"] in ("letter", "amount", "digits") and row["kind"] == "single"
            and len(row["words"]) == 1, "Invalid training view")
    token = row["words"][0]
    text = token["text"]
    if row["view"] != "letter":
        require("center_x" not in row and text and set(text) <= set(data.ALPHABET)
                and ((row["view"] == "digits") == text.isdecimal()), "Changed number label")
        return -1
    x, _, stop, _ = token["box"]
    require(type(center) is float and math.isfinite(center) and x <= center < stop
            and 4 <= center < 508 and len(text) == row["length"] and len(text) in (8,10,12)
            and sum(c.isascii() and c.isalpha() for c in text) == 1
            and sum(c in data.ALPHABET[:20] for c in text) == len(text)-1, "Missing or wrong letter center")
    return math.floor(center / 4)


def labels(folder, receipt, items):
    require(folder.name == "train" and data.pin(receipt), "Wrong reference split")
    if __package__:
        from . import print_panel100 as panel
    else:
        import print_panel100 as panel
    refs = panel.load(folder, receipt)
    require(Counter(r["view"] for r in refs) == dict(letter=12288, digits=12288, amount=12288)
            and len(refs) == len(items) and all({k:r[k] for k in ink.KEYS} == item
            for r,item in zip(refs,items,strict=True)), "Unexpected order or training coverage")
    return np.asarray([target(row) for row in refs], dtype="<i2")


def roster(folder, pin, stage):
    data.private(folder)
    require(folder.name == "inputs" and folder.parent.name == stage and stage in store.COUNT,
            "Unexpected image split")
    data.private(folder/"manifest.jsonl", False)
    items = ink.manifest(folder, pin)
    require(len(items) == store.COUNT[stage] and [r["id"] for r in items] == sorted({r["id"] for r in items})
            and all(r.keys() == ink.KEYS and data.pin(r["id"]) and r["id"] == r["image_sha256"]
                    and r["img"] == r["id"]+".png" and type(r["width"]) is type(r["height"]) is int
                    and (r["width"], r["height"]) == (512,80) for r in items), "Wrong image set")
    return items


def prepare(stage, folder, pin, out, panel=None):
    data.private(out.parent)
    require(not os.path.lexists(out) and out.absolute() == out.resolve()
            and not out.resolve().is_relative_to(folder.parent.resolve())
            and (stage == "train") == (panel is not None), "Unexpected reference or output")
    src = store.sources()
    items = roster(folder, pin, stage)
    targets = labels(folder.parent, panel, items) if panel is not None else None
    out.mkdir(mode=0o700)
    with (out/"bands.u8").open("xb") as fd:
        for item in items:
            data.private(folder/item["img"], False)
            fd.write(data.normalize(ink.load_image(folder, item)).tobytes())
    if targets is not None:
        require(data.digest(folder.parent/"summary.json") == panel, "Training split changed")
        with (out/"targets.i16").open("xb") as fd:
            fd.write(targets.tobytes())
    require(roster(folder, pin, stage) == items and store.sources() == src, "Changed input receipt")
    doc = dict(split=stage, n=len(items), inputs=pin, files={p.name:data.digest(p) for p in out.iterdir()})
    receipt = data.write(out/"summary.json", doc)
    store.read(out, receipt, stage)
    return receipt


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("stage", choices=store.COUNT)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    cli.add_argument("--panel")
    print(prepare(**vars(cli.parse_args())))
