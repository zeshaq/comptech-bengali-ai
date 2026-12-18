"""Prepare a deterministic rehearsal mix and separate BN-HTRd development inputs."""
import argparse
import json
from pathlib import Path
import random
import shutil
import sys

from prepare import ROOT, digest, image, inventory_size
sys.path.insert(0, str(ROOT / "finetune"))
from bn_integrity import eligible_rows, verify

def select(data, full):
    groups = {}
    entries = []
    inventory_size(data)
    for part in ("train", "val"):
        path = data / f"sft_{part}.ernie.jsonl"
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
