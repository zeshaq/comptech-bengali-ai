"""Check BanglaFinDoc source order offline. Never assign a verified label."""
import argparse
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
import re

from PIL import Image

if __package__:
    from .lab_job import digest, publish
else:
    from lab_job import digest, publish


def valid_box(box):
    value = box["value"]
    if box["type"] != "rectanglelabels" or value.get("rotation") or box.get("image_rotation"):
        return False
    for origin, length in (("x", "width"), ("y", "height")):
        start, extent = value[origin], value[length]
        if not (math.isfinite(start) and math.isfinite(extent)
                and start >= 0 and extent > 0 and start + extent <= 100.000001):
            return False
    return True


def overlay(path, boxes):
    parts = ['<section>', f'<img alt="Private review" src="{html.escape(path.as_uri())}">']
    for box in boxes:
        value = box["value"]
        label = html.escape(", ".join(value["rectanglelabels"]))
        parts.append(f'<div style="left:{value["x"]}%;top:{value["y"]}%;'
                     f'width:{value["width"]}%;height:{value["height"]}%">{label}</div>')
    return "".join(parts) + "</section>"


def audit(root, out, sample_ids=(), prior=None):
    if sample_ids and prior is None:
        raise ValueError("Review requires the prior-use ledger")
    root = root.resolve(strict=True)
    out = out.parent.resolve(strict=True) / out.name
    if out.is_relative_to(root) or any((p / ".git").exists() for p in out.parents):
        raise ValueError("Choose private output outside Git and input")
    annotations = (root / "BanglaFinDoc.json").read_bytes()
    records = json.loads(annotations)
    files = sorted((root / "images/OCR_Data").glob("*.jpg"))
    if not files or not records:
        raise ValueError("Missing images or annotations")
    sizes = {}
    hashes = {}
    for index, path in enumerate(files, 1):
        if path.name != f"FinDoc{index:03}.jpg":
            raise ValueError("Image sequence has gaps")
        hashes[index] = digest(path)
        with Image.open(path) as source:
            sizes[index] = source.size
    archive = prior.read_bytes() if prior else b""
    prior_names = {json.loads(line)["image"] for line in archive.splitlines()}
    if prior and not prior_names:
        raise ValueError("No prior use entries")
    by_name = {path.name: hashes[i] for i, path in enumerate(files, 1)}
    if not prior_names <= by_name.keys():
        raise ValueError("Unresolved previous source")
    prior_hashes = {by_name[name] for name in prior_names}
    size_counts = Counter(sizes.values())
    hash_counts = Counter(hashes.values())
    # The export reordered all filenames, including images with no labels.
    names = sorted(f"FinDoc_ ({i}).jpg" for i in sizes)
    rank = {name: i for i, name in enumerate(names, 1)}
    used = set()
    counts = Counter()
    rows = []
    views = {}
    for record in records:
        name = record["file_upload"]
        if name not in rank or rank[name] in used:
            raise ValueError("Unrecognized or repeated annotation")
        index = rank[name]
        used.add(index)
        direct = int(re.search(r"\((\d+)\)", name)[1])
        boxes = [box for a in record["annotations"] for box in a["result"]]
        dimensions = {(b["original_width"], b["original_height"]) for b in boxes}
        matched = dimensions == {sizes[index]}
        shared = size_counts[sizes[index]] > 1
        duplicate = hash_counts[hashes[index]] > 1
        invalid = sum(not valid_box(b) for b in boxes)
        previously_used = hashes[index] in prior_hashes
        state = "quarantine" if previously_used or shared or duplicate or invalid or not matched else "review"
        counts.update(prior_records=int(previously_used),
                      direct_matches=int(dimensions == {sizes[direct]}), rank_matches=int(matched),
                      shared_dimensions=int(shared), duplicate_records=int(duplicate),
                      rectangles=len(boxes), invalid_boxes=invalid)
        counts[state] += 1
        key = hashlib.sha256(name.encode()).hexdigest()
        rows.append(dict(id=key, image_sha256=hashes[index], boxes=len(boxes),
                         prior_use=previously_used, shared=shared, duplicate=duplicate, matched=matched,
                         invalid_boxes=invalid, disposition=state))
        if key in sample_ids:
            if state != "review":
                raise ValueError("Cannot overlay quarantined record")
            views[key] = overlay(files[index - 1], boxes)
    if set(views) != set(sample_ids):
        raise ValueError("Unknown review sample")
    out.mkdir(mode=0o700)
    with (out / "mapping.jsonl").open("x") as ledger:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=ledger)
    if views:
        (out / "review.html").write_text(
            '<!doctype html><meta charset="utf-8"><title>Private review</title>'
            '<style>section{position:relative;width:100%;margin-bottom:2em}'
            'img{display:block;width:100%}div{position:absolute;outline:2px solid teal;'
            'color:navy;font:12px sans-serif;background:#09f1}</style>' + "".join(views.values()))
    receipt = dict(schema=1, images=len(files), records=len(rows), unassigned=len(files)-len(used),
                   verified=0, review=counts["review"], quarantine=counts["quarantine"],
                   prior_sha256=hashlib.sha256(archive).hexdigest(),
                   annotation_sha256=hashlib.sha256(annotations).hexdigest(),
                   mapping_sha256=digest(out / "mapping.jsonl"))
    receipt.update(counts)
    publish(out, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prior", required=True, type=Path, help="Prior private field ledger")
    parser.add_argument("--review-ids", type=Path, help="Private file of approved candidate IDs")
    args = parser.parse_args()
    selection = args.review_ids.read_text().split() if args.review_ids else []
    result = audit(args.root, args.out, selection, args.prior)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("sha256")}))
