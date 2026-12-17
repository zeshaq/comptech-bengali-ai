"""Prepare a deterministic rehearsal mix and separate BN-HTRd development inputs."""
import argparse
import json
from pathlib import Path
import random
import shutil
import sys

from prepare import ROOT, digest, image
sys.path.insert(0, str(ROOT / "finetune"))
from bn_integrity import eligible_rows, verify

# Published v1 files and a fresh integrity-filtered rebuild. The eligible rows
# must be identical in both. Never draw from a historical test manifest.
SOURCES = {
    "train": {"4de7c95fcf484af52d8d7d57245d418f66d31d31f781b9cccd61fce81fafa5c8",
              "3514a14085e119e7e218bbd26ab98069b6039fbf189422a33956b8fade0818b8"},
    "val": {"9b38bb671db056a19cdf6d3844dcdb5d4d4868c8834d0134cdd266f4d0f6e8a4",
            "90c0ff88da90462b02ad22731ac5eb860e36fc2aa1de4ffe0c43043c91f1f4da"},
}


def select(data, full):
    groups = {}
    entries = []
    for part, expected in SOURCES.items():
        path = data / f"sft_{part}.ernie.jsonl"
        if digest(path) not in expected:
            raise ValueError("unexpected v1 data revision")
        rows = list(eligible_rows(path))
        if part == "train" and not full:
            rows = random.Random(1217).sample(rows, 1549)
        subset = []
        for row in rows:
            page = row["meta"]["page"]
            url = row["image_info"][0]["image_url"]
            name = Path(url).name
            src = image(data / "images/lines", name)
            entries.append((page, src, part))
            item = dict(id="bn_" + src.stem, img=name, image_sha256=digest(src),
                        writer="bn_" + page.split("_")[0], ref=row["text_info"][1]["text"])
            subset.append(item)
        groups[part] = subset
    for field in ("id", "writer", "image_sha256"):
        if {r[field] for r in groups["train"]} & {r[field] for r in groups["val"]}:
            raise ValueError("BN-HTRd development leakage")
    verify(data.parent / "BN-HTRd/Dataset", entries)
    return groups


def prepare(data, out, full):
    groups = select(data, full)
    out.mkdir(mode=0o700)
    for part, rows in groups.items():
        directory = out / part
        directory.mkdir()
        with (directory / "manifest.jsonl").open("x", encoding="utf-8") as f:
            for row in rows:
                target = directory / row["img"]
                shutil.copyfile(data / "images/lines" / row["img"], target)
                if digest(target) != row["image_sha256"]:
                    raise ValueError("changed source during staging")
                print(json.dumps(row, ensure_ascii=False), file=f)
        print(part, len(rows), digest(directory / "manifest.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finetune", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--full", action="store_true", help="stage every verified training line")
    args = parser.parse_args()
    prepare(args.finetune, args.out, args.full)
