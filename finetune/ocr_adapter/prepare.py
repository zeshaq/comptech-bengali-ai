"""Stage published handwriting benchmarks without sharing reference labels with inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "finetune"))
from bps_integrity import exclusions, load_rendered


# The inference inputs intentionally omit labels. Pin the private scoring
# references separately to detect edits to labels, slices or cluster IDs.
REFERENCE_SHA = {
    "hwtestset": "406f045bb93b9f3e0794a982d157039410a02e897fa88791b64cc92933ce148f",
    "testsets/bps_lines": "a2f724782c32ea8c303f401217978a3aa1777d0acc67e4a2d9a2b52040d2efdd",
}


def records(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def image(directory, name):
    if not re.fullmatch(r"[a-z0-9_]+\.jpg", name):
        raise ValueError("invalid crop name")
    path = (directory / name).resolve(strict=True)
    if path.parent != directory.resolve():
        raise ValueError("crop escaped directory")
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_bps(row, test):
    writer = int(row["writer"])
    if row["page"] != f"bps_{writer}" or (writer % 5 == 0) != test:
        raise ValueError("BPS2025 writer split violated")
    if row["bucket"] not in ("digits", "mixed"):
        raise ValueError("unknown BPS2025 bucket")
    if test:
        return "bps"
    return "dev" if writer % 10 == 1 else "train"


# Historical and verified SFT train/validation pairs are separate immutable inventories.
# A mixture of revisions is not a valid source for either study.
SFT_PAIRS = {
    ("4de7c95fcf484af52d8d7d57245d418f66d31d31f781b9cccd61fce81fafa5c8",
     "9b38bb671db056a19cdf6d3844dcdb5d4d4868c8834d0134cdd266f4d0f6e8a4"): 689,
    ("3514a14085e119e7e218bbd26ab98069b6039fbf189422a33956b8fade0818b8",
     "90c0ff88da90462b02ad22731ac5eb860e36fc2aa1de4ffe0c43043c91f1f4da"): 681,
}


def inventory_size(directory):
    pair = tuple(digest(directory / f"sft_{part}.ernie.jsonl") for part in ("train", "val"))
    if pair not in SFT_PAIRS:
        raise ValueError("unexpected BN-HTRd manifest pair")
    return SFT_PAIRS[pair]


def check_bn(root):
    expected = inventory_size(root / "finetune")
    held = set((ROOT / "eval/test_split_page_ids.txt").read_text().split())
    pages = set()
    hashes = set()
    for part in ("train", "val"):
        for row in records(root / f"finetune/sft_{part}.ernie.jsonl"):
            page = row["meta"]["page"]
            name = row["image_info"][0]["image_url"]
            if page in held or not name.startswith(f"images/lines/{page}_"):
                raise ValueError("BN-HTRd training page mismatch or leakage")
            pages.add(page)
            hashes.add(digest(image(root / "finetune/images/lines", Path(name).name)))
    if len(pages) != expected:
        raise ValueError("unexpected BN-HTRd training/validation inventory")
    return held, hashes, {p.split("_")[0] for p in pages}


def stage(root, out):
    held, known, writers = check_bn(root)
    out.mkdir(mode=0o700)
    groups = {key: [] for key in ("train", "dev", "bps", "bn")}
    seen = set()
    sources = [("train/bps_lines", False), ("testsets/bps_lines", True), ("hwtestset", True)]
    for source, test in sources:
        directory = root / source
        if test and digest(directory / "manifest.jsonl") != REFERENCE_SHA[source]:
            raise ValueError("unexpected reference revision")
        read = records if test else load_rendered
        for row in read(directory / "manifest.jsonl"):
            if row["kind"] != "line":
                continue
            key = row["id"]
            if key in seen or row["img"] != f"lines/{key}.jpg" or not row["ref"].strip():
                raise ValueError("duplicate ID or invalid line")
            seen.add(key)
            if source == "hwtestset":
                group = "bn"
                if row["page"] not in held or not key.startswith(f'l_{row["page"]}_'):
                    raise ValueError("invalid BN-HTRd test page")
            else:
                group = split_bps(row, test)
            src = image(directory / "lines", key + ".jpg")
            sha = digest(src)
            if sha in known:
                raise ValueError("duplicate image or train/test overlap")
            known.add(sha)
            groups[group].append((row, src, sha))

    if [len(groups[k]) for k in groups] != [3097, 401, 500, 955]:
        raise ValueError("unexpected split sizes")
    blocked = exclusions(row for row, _, _ in groups["train"])
    groups["train"] = [item for item in groups["train"] if item[0]["id"] not in blocked]
    for group, data in groups.items():
        folder = out / group
        folder.mkdir()
        with (folder / "manifest.jsonl").open("x", encoding="utf-8") as f:
            for row, src, sha in data:
                shutil.copyfile(src, folder / src.name)
                item = dict(id=row["id"], img=src.name, image_sha256=sha)
                if group in ("train", "dev"):
                    item.update(ref=row["ref"], writer=row["writer"])
                print(json.dumps(item, ensure_ascii=False), file=f)
        print(group, len(data), digest(folder / "manifest.jsonl"))
    test_writers = {r["page"].split("_")[0] for r, _, _ in groups["bn"]}
    print("BN line writer folders, total / seen in train or val", len(test_writers),
          len(test_writers & writers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stage(args.data, args.out)
