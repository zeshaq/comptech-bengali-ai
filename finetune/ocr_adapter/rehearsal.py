"""Prepare a deterministic rehearsal mix and separate BN-HTRd development inputs."""
import argparse
import json
from pathlib import Path
import random
import shutil

from prepare import ROOT, digest, image, records

# Existing v1 training and validation files. Never draw from the historical test manifest.
SOURCES = {
    "train": "4de7c95fcf484af52d8d7d57245d418f66d31d31f781b9cccd61fce81fafa5c8",
    "val": "9b38bb671db056a19cdf6d3844dcdb5d4d4868c8834d0134cdd266f4d0f6e8a4",
}


def select(data):
    test = set((ROOT / "eval/test_split_page_ids.txt").read_text().split())
    groups = {}
    for part, expected in SOURCES.items():
        path = data / f"sft_{part}.ernie.jsonl"
        if digest(path) != expected:
            raise ValueError("unexpected v1 data revision")
        rows = list(records(path))
        if part == "train":
            rows = random.Random(1217).sample(rows, 1549)
        subset = []
        for row in rows:
            page = row["meta"]["page"]
            url = row["image_info"][0]["image_url"]
            name = Path(url).name
            if page in test or url != "images/lines/" + name or not name.startswith(page + "_"):
                raise ValueError("BN-HTRd split violation")
            src = image(data / "images/lines", name)
            item = dict(id="bn_" + src.stem, img=name, image_sha256=digest(src),
                        writer="bn_" + page.split("_")[0], ref=row["text_info"][1]["text"])
            subset.append(item)
        groups[part] = subset
    for field in ("id", "writer", "image_sha256"):
        if {r[field] for r in groups["train"]} & {r[field] for r in groups["val"]}:
            raise ValueError("BN-HTRd development leakage")
    return groups


def prepare(data, out):
    groups = select(data)
    out.mkdir(mode=0o700)
    for part, rows in groups.items():
        directory = out / part
        directory.mkdir()
        with (directory / "manifest.jsonl").open("x", encoding="utf-8") as f:
            for row in rows:
                shutil.copyfile(data / "images/lines" / row["img"], directory / row["img"])
                print(json.dumps(row, ensure_ascii=False), file=f)
        print(part, len(rows), digest(directory / "manifest.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finetune", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.finetune, args.out)
