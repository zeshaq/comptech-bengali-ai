"""Invent paper backgrounds without writing for training and development only."""
import argparse
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw

from prepare import digest


def render(rng, kind):
    w, h = rng.randrange(392, 1250), rng.randrange(68, 169)
    background = rng.randint(206, 255)
    image = Image.new("L", (w, h), background)
    pen = ImageDraw.Draw(image)
    if kind == "rule":
        left = rng.randint(0, 20)
        y = rng.randint(8, h - 8)
        pen.line((left, y, w - left, y + rng.randint(-4, 4)), fill=rng.randint(20, 185),
                 width=rng.randint(1, 4))
    elif kind == "shadow":
        x = rng.randint(5, 32)
        pen.polygon([(0, 0), (x, 0), (rng.randint(4, 24), h), (0, h)], fill=rng.randint(5, 114))
        if rng.choice([True, False]):
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif kind == "specks":
        for _ in range(rng.randint(10, 70)):
            pen.point((rng.randrange(w), rng.randrange(h)), fill=rng.randint(30, 176))
    elif kind != "empty":
        raise ValueError("unknown paper control")
    return image


def prepare(out):
    out.mkdir(mode=0o700)
    seen = set()
    for split, n, seed in (("train", 512, 241217), ("dev", 96, 241218)):
        folder = out / split
        folder.mkdir()
        rng = random.Random(seed)
        with (folder / "manifest.jsonl").open("x") as f:
            for i in range(n):
                kind = ("empty", "rule", "shadow", "specks")[i % 4]
                key = f"paper_{split}_{i}"
                target = folder / (key + ".png")
                render(rng, kind).save(target)
                sha = digest(target)
                if sha in seen:
                    raise ValueError("duplicate control")
                seen.add(sha)
                item = dict(id=key, img=target.name, image_sha256=sha, writer="paper_" + split,
                            ref="", split="negative", language="none", condition=kind)
                print(json.dumps(item), file=f)
        print(split, digest(folder / "manifest.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
