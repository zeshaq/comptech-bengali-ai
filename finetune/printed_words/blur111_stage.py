"""Copy a frozen printed training stage with a fixed half of its training lines blurred.

Labels never change. A chosen line whose blurred ink the unchanged loaders would reject keeps its original pixels.
Development lines are copied unchanged. See results/BLUR111-PROTOCOL.md.
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
from random import Random

import numpy as np
import PIL
from PIL import Image, ImageFilter

from ink import KEYS, Line, digest, load_image, manifest, require

SOURCES = {"words": ("3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a", "printed-words-1"),
           "syllables": ("9c469a6d82cf938019f365e9f7ef7cce5ae8a3b2a300af9c642180b0455438c8", "printed-syllables-1")}
LOW, HIGH, SHARE = 0.5, 1.2, 0.5
SHRINK = 1.12


def treatment(identity):
    """The fixed choice for one source line: a Gaussian blur radius in pixels, or None to leave it sharp."""
    draw = Random("blur111/" + identity)
    chosen = draw.random() < SHARE
    radius = round(draw.uniform(LOW, HIGH), 2)
    return radius if chosen else None


def fits(pixels, words, lookup):
    """Whether the unchanged training loaders would accept these pixels under these labels."""
    try:
        sample = Line.observe(pixels)
        boxes = sample.regions(sample.targets(words))
    except ValueError:
        return False
    if len(boxes) != len(words):
        return False
    for box, word in zip(boxes, words):
        ids = [lookup[c] for c in word["text"]]
        if math.ceil(sample.word(box)[1] / SHRINK) < len(ids) + sum(a == b for a, b in zip(ids, ids[1:])):
            return False
    return True


def encode(row):
    return (json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def blur(pixels, radius):
    soft = Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(radius))
    out = BytesIO()
    soft.save(out, "PNG")
    return np.asarray(soft), out.getvalue()


def build(source, dest, kind):
    expected, version = SOURCES[kind]
    require(not source.is_symlink() and digest(source / "summary.json") == expected, "Use the frozen source stage")
    require(not os.path.lexists(dest) and not any((d / ".git").exists() for d in dest.resolve().parents),
            "Use a fresh private destination outside Git")
    config = json.loads((source / "summary.json").read_bytes())
    require(config["version"] == version and config["smoke"] is False and "train" in config["splits"],
            "Unexpected source stage")
    lookup = {c: i + 1 for i, c in enumerate(config["alphabet"].replace(" ", ""))}
    dest.mkdir(mode=0o700)
    counts, record = Counter(), []
    for split, part in config["splits"].items():
        folder = dest / split / "inputs"
        folder.mkdir(mode=0o700, parents=True)
        items = manifest(source / split / "inputs", part["inputs_sha256"])
        require(digest(source / split / "manifest.jsonl") == part["manifest_sha256"], "Changed source labels")
        blind, labels = [], []
        with (source / split / "manifest.jsonl").open("rb") as records:
            for row, raw in zip(items, records, strict=True):
                label = json.loads(raw)
                require({k: label[k] for k in KEYS} == row, "Unpaired source line")
                pixels = load_image(source / split / "inputs", row)
                radius = treatment(row["id"]) if split == "train" else None
                data = None
                if radius is not None:
                    soft, candidate = blur(pixels, radius)
                    if fits(soft, label["words"], lookup):
                        data = candidate
                state = "sharp" if radius is None else "blurred" if data else "kept"
                if data is None:
                    data = (source / split / "inputs" / row["img"]).read_bytes()
                name = sha256(data).hexdigest()
                identity = dict(row, id=name, image_sha256=name, img=name + ".png")
                with (folder / identity["img"]).open("xb") as out:
                    out.write(data)
                if split == "train":
                    counts.update({state + "_lines": 1, state + "_words": len(label["words"])})
                    record.append(dict(source=row["id"], id=name, radius=radius, blurred=state == "blurred"))
                blind.append(identity)
                labels.append(dict(label, **identity))
        for path, rows in ((folder / "manifest.jsonl", blind), (dest / split / "manifest.jsonl", labels)):
            with path.open("xb") as out:
                out.write(b"".join(map(encode, rows)))
        part.update(inputs_sha256=digest(folder / "manifest.jsonl"),
                    manifest_sha256=digest(dest / split / "manifest.jsonl"))
        if split != "train":
            require(part == json.loads((source / "summary.json").read_bytes())["splits"][split],
                    "Changed a split that must stay as it was")
    treatments = b"".join(map(encode, record))
    with (dest / "treatment.jsonl").open("xb") as out:
        out.write(treatments)
    config["blur111"] = dict(source=expected, low=LOW, high=HIGH, share=SHARE, shrink=SHRINK, counts=counts,
                             treatment_sha256=sha256(treatments).hexdigest(), pillow=PIL.__version__,
                             numpy=np.__version__, script_sha256=digest(Path(__file__)),
                             ink_sha256=digest(Path(__file__).with_name("ink.py")))
    with (dest / "summary.json").open("xb") as out:
        out.write(encode(config))
    return dict(config["blur111"], summary_sha256=digest(dest / "summary.json"),
                splits={k: dict(inputs_sha256=v["inputs_sha256"], manifest_sha256=v["manifest_sha256"])
                        for k, v in config["splits"].items()})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("kind", choices=sorted(SOURCES))
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.dest, args.kind), sort_keys=True, allow_nan=False))
