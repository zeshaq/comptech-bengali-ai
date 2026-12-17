"""Post hoc BN-HTRd writer 9 sensitivity. Keep all labels on the scoring machine."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bongabdo import check_pair, digest, load_run, measure, read_rows
from hw_score import hn

PAGES = ("9_1.jpeg", "9_2.jpg", "9_3.jpg", "9_4.jpg", "9_5.jpg")
COUNTS = (22, 22, 22, 22, 21)
SOURCE = "7738269dfcbc5ba2e8b0663219f82c827e97ca702e39b9aa8f388345053c41b5"
VALIDATION = "a12a6fd40d01300e1cb82ca790d03e6f2186f73fab2da4f4308fc5d5cfacad6c"
ORIGINAL = ("c8a6a4ac01281d455edb0233138de84beb1cdca10ea7f769dc268d28b7571cd1",
            "a37301e162d66f1450e0263656ebfc24cc056f8eca316b7c0294bc142e62fa06")
MANIFEST = "025d7df3bd3f6f50ae2708f56ef4712d53c93cd00c927eeda0e8f2548f32af4d"
ORDER = "ee47634c73bb9afadb2ac7e77185bbc359877b4854af197fddc302dc655f224a"


def references(val):
    manifest = val / "manifest.jsonl"
    if digest(manifest) != VALIDATION:
        raise ValueError("unexpected validation references")
    rows = read_rows(manifest)
    labels = [row for row in rows if row["writer"] == "bn_9"]
    ids = [f"bn_9_{i}_{j}" for i, n in enumerate(COUNTS, 1) for j in range(1, n + 1)]
    if [r["id"] for r in labels] != ids or rows[:len(ids)] != labels:
        raise ValueError("unexpected reference page or line order")
    for row in labels:
        expected = row["id"].removeprefix("bn_") + ".jpg"
        if row["img"] != expected or not hn(row["ref"]) or digest(val / expected) != row["image_sha256"]:
            raise ValueError("changed validation row")
    return rows


def sources(root):
    files = {}
    for name in PAGES:
        for key in (name, f"Lines/{Path(name).stem}.txt"):
            path = root / key
            if path.is_symlink() or not path.is_file() or path.resolve().parent != path.parent.absolute():
                raise ValueError("invalid source asset")
            files[key] = digest(path)
    if sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != SOURCE:
        raise ValueError("source page or box annotation changed")
    import cv2
    pages = []
    for name in PAGES:
        image = cv2.imread(str(root / name))
        annotation = (root / "Lines" / (Path(name).stem + ".txt")).read_text().splitlines()
        if image is None:
            raise ValueError("cannot read page")
        pages.append((image, annotation))
    return pages


def boxes(lines, shape):
    """Preserve annotation order and floor both edges, including for the historical replay."""
    h, w = shape[:2]
    regions = []
    for line in lines:
        _, x, y, width, height = map(float, line.split())
        x0, x1 = math.floor((x - width / 2) * w), math.floor((x + width / 2) * w)
        y0, y1 = math.floor((y - height / 2) * h), math.floor((y + height / 2) * h)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("out-of-frame or empty box")
        regions.append((x0, y0, x1, y1))
    return regions


def ordered(page, regions):
    indexed = list(enumerate(regions, 1))
    # 9_3 annotation 9 has nominal width 1.999758 px on its own page.
    # Flooring its left and right edges gives x in [11, 12).
    if page == 3:
        if len(indexed) != 23 or indexed[8][1] != (11, 292, 12, 305):
            raise ValueError("unexpected 9_3 sliver")
        del indexed[8]
    if len(indexed) != COUNTS[page - 1]:
        raise ValueError("unexpected number of lines")
    indexed.sort(key=lambda item: item[1][1] + item[1][3])
    for (a, first), (b, second) in zip(indexed, indexed[1:]):
        if a >= b or first[1] >= second[1] or first[1] + first[3] >= second[1] + second[3]:
            raise ValueError("ambiguous line order")
    return indexed


def jpeg(image, region=None):
    import cv2
    if region is not None:
        x0, y0, x1, y1 = region
        image = image[y0:y1, x0:x1]
    ok, data = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


def stage(root, val, output):
    import cv2
    from layout_trial import coverage, segment, segment_v5
    cv2.setNumThreads(1)
    refs = references(val)
    pages = sources(root)
    output.mkdir(mode=0o700)
    crops = output / "crops"
    crops.mkdir()
    unique, manifest, routing = {}, [], []

    def record(data):
        sha = sha256(data).hexdigest()
        if sha not in unique:
            key = f"c{len(unique):04d}"
            name = key + ".jpg"
            (crops / name).write_bytes(data)
            manifest.append(dict(id=key, img=name, image_sha256=sha))
            unique[sha] = key
        return unique[sha]

    # Keep all 109 reconstructed lines first, in validation page and ordinal order.
    shifted = start = 0
    for i, (image, lines) in enumerate(pages):
        n = COUNTS[i]
        old = refs[start:start+n]
        start += n
        original = boxes(lines, image.shape)
        if any(sha256(jpeg(image, box)).hexdigest() == row["image_sha256"]
               for row, box in zip(old, original[:n], strict=True)):
            raise ValueError("historical crop matched the same page")
        if i + 1 < len(pages):
            following = pages[i + 1][0]
            # Original ordinals included the sliver and omitted the last box on 9_3.
            for row, box in zip(old, boxes(lines, following.shape)[:n], strict=True):
                if sha256(jpeg(following, box)).hexdigest() != row["image_sha256"]:
                    raise ValueError("historical crop did not match the following page")
                shifted += 1
        regions = ordered(i + 1, original)
        ids = [record(jpeg(image, box)) for _, box in regions]
        routing.append(dict(same_page=ids, boxes=regions))
    if len(manifest) != 109 or shifted != 88:
        raise ValueError("unexpected reconstruction inventory")

    for tag, detect, cut in (("v3", segment.segment_lines, segment.crops),
                             ("v5", segment_v5.segment_lines_v5, segment_v5.crops_v5)):
        total = Counter()
        for (image, _), page in zip(pages, routing, strict=True):
            result = detect(image)
            stats = coverage(result["lines"], [{"box": box} for _, box in page["boxes"]])
            total.update(stats)
            page[tag] = [record(jpeg(crop)) for _, crop in zip(result["lines"], cut(image, result), strict=True)]
        print(tag, json.dumps(total))
    print("v3/v5 shared per page", [len(set(p["v3"]) & set(p["v5"])) for p in routing])
    print("v3/v5 identical sequence per page", [p["v3"] == p["v5"] for p in routing])
    path = crops / "manifest.jsonl"
    order = output / "order.json"
    path.write_text("".join(json.dumps(r) + "\n" for r in manifest))
    order.write_text(json.dumps(routing))
    print("matched following page", shifted, "unique", len(manifest), "manifest", digest(path), "order", digest(order))
    if (digest(path), digest(order)) != (MANIFEST, ORDER):
        raise ValueError("different reconstruction or segmentation")


def pair(folders, manifest, original=False):
    if original and tuple(digest(run / "predictions.jsonl") for run in folders) != ORIGINAL:
        raise ValueError("historical predictions changed")
    control, mixed = [load_run(run, manifest, allow_adapter=True) for run in folders]
    check_pair(control[0], mixed[0])
    return [control[1], mixed[1]]


def page_score(labels, readings):
    reference = hn(" ".join(row["ref"] for row in labels))
    response = hn(" ".join(row["hyp"] for row in readings))
    counts = measure((reference, response))
    counts.update(crops=len(readings), empty=sum(not row["hyp"] for row in readings),
                  truncated=sum(row["truncated"] for row in readings))
    return counts


def evaluate(val, stage_dir, history, reconstructed):
    refs = references(val)
    path, order = stage_dir / "crops/manifest.jsonl", stage_dir / "order.json"
    if (digest(path), digest(order)) != (MANIFEST, ORDER):
        raise ValueError("invalid reconstruction or route inventory")
    pages = json.loads(order.read_text())
    old = pair(history, refs, original=True)
    new = pair(reconstructed, read_rows(path))
    for model, previous, current in zip(("v1", "mixed"), old, new, strict=True):
        by_id = {r["id"]: r for r in current}
        for method in ("original", "same_page", "v3", "v5"):
            totals, edits, blanks = Counter(), [], []
            start = 0
            for page, n in zip(pages, COUNTS, strict=True):
                readings = (previous[start:start+n] if method == "original"
                            else [by_id[key] for key in page[method]])
                item = page_score(refs[start:start+n], readings)
                totals.update(item)
                edits.append([item["g_err"], item["g_ref"]])
                blanks.append(item["empty"])
                start += n
            print(model, method, json.dumps(dict(totals, ger=round(100 * totals["g_err"] / totals["g_ref"], 3),
                                                 by_page=edits, blanks_by_page=blanks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("val", type=Path)
    parser.add_argument("stage", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, help="approved writer directory")
    action.add_argument("--compare", type=Path, nargs=4, metavar=("OLD_V1", "OLD_MIXED", "NEW_V1", "NEW_MIXED"))
    args = parser.parse_args()
    if args.prepare:
        stage(args.prepare, args.val, args.stage)
    else:
        evaluate(args.val, args.stage, args.compare[:2], args.compare[2:])
