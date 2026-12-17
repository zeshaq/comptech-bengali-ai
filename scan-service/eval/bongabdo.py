"""Bongabdo page benchmark. Only anonymous image crops leave the scoring machine."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scan-service"))
sys.path.insert(0, str(ROOT / "eval"))
import gcer
from score_ocr_lines import load_run, read_rows

# All 223 assets compared by name and SHA-256 against UCI 894. No archive extraction.
CORPUS = "7cc4a4ecc4220fd37aa088857676e0b2293f6b21828cbf85facf2e294b76d912"
MIXED = "c648c5525084582c645699b1a35b480d207bc95581308049bc17aee355071ab1"
METHODS = ("v3", "v5")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pages(source):
    expected = [source / "Bongabdo_Metadata.csv"]
    for directory, suffix in (("Images", ".jpg"), ("Annotations", ".txt")):
        folder = source / directory
        if folder.is_symlink():
            raise ValueError("unexpected input directory")
        expected.extend(sorted(folder.glob("*" + suffix)))
    if any(p.is_symlink() or not p.is_file() for p in expected):
        raise ValueError("expected regular input files")
    files = {p.name: digest(p) for p in expected}
    if len(expected) != 223 or sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != CORPUS:
        raise ValueError("Bongabdo image, label or metadata mismatch")
    with expected[0].open(encoding="utf-8") as stream:
        by_id = {r["Filename"]: r for r in csv.DictReader(stream)}
    entries = []
    for stem, meta in sorted(by_id.items()):
        text = (source / "Annotations" / (stem + ".txt")).read_text(encoding="utf-8-sig")
        entry = (source / "Images" / (stem + ".jpg"), meta["Username"].strip(), gcer.norm(text))
        if not entry[1] or not entry[2] or not entry[0].is_file():
            raise ValueError("invalid page")
        entries.append(entry)
    if len(entries) != 111 or len({w for _, w, _ in entries}) != 49:
        raise ValueError("unexpected set of writers or pages")
    return entries


def segment_page(path):
    import cv2
    from app import segment, segment_v5
    cv2.setNumThreads(1)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("unreadable page")
    result = {}
    for tag, detect, cut in [
        ("v3", segment.segment_lines, segment.crops),
        ("v5", segment_v5.segment_lines_v5, segment_v5.crops_v5),
    ]:
        regions = detect(image)
        result[tag] = []
        for _, crop in zip(regions["lines"], cut(image, regions), strict=True):
            ok, png = cv2.imencode(".png", crop)
            if not ok:
                raise ValueError("crop encoding failed")
            result[tag].append(png.tobytes())
    return result


def stage(source, out, workers):
    items = pages(source)
    out.mkdir(mode=0o700)
    crops = out / "crops"
    crops.mkdir()
    order, unique = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool, (crops / "manifest.jsonl").open("x") as stream:
        for page in pool.map(segment_page, (path for path, _, _ in items)):
            # Reuse the exact same prediction for identical crop bytes, including
            # across methods. Repeated detections still count in the transcription.
            order.append({tag: [] for tag in METHODS})
            for tag in METHODS:
                for png in page[tag]:
                    sha = sha256(png).hexdigest()
                    if sha not in unique:
                        key = f"crop-{len(unique):05d}"
                        unique[sha] = key
                        name = key + ".png"
                        (crops / name).write_bytes(png)
                        print(json.dumps(dict(id=key, img=name, image_sha256=sha)), file=stream)
                    order[-1][tag].append(unique[sha])
    (out / "order.json").write_text(json.dumps(order))
    for tag in METHODS:
        counts = [len(page[tag]) for page in order]
        print(tag, len(counts), sum(counts), min(counts), max(counts), counts.count(0))
    print("unique", len(unique), digest(crops / "manifest.jsonl"))
    print("order", digest(out / "order.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    stage(args.source, args.stage, args.workers)
