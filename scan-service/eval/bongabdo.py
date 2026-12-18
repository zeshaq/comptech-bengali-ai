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
sys.path.insert(0, str(ROOT / "finetune/ocr_adapter"))
import gcer
from score import paired_interval
from score_ocr_lines import bench, comparison_settings, load_run, read_rows

# All 223 assets compared by name and SHA-256 against UCI 894. No archive extraction.
CORPUS = "7cc4a4ecc4220fd37aa088857676e0b2293f6b21828cbf85facf2e294b76d912"
MIXED = "c648c5525084582c645699b1a35b480d207bc95581308049bc17aee355071ab1"
MANIFEST = "e3e514db5b21bf97abca132289d33dd5903b1570696dc3701ca58e12f4288394"
ORDER = "3516ece345aa75bdfabd471800394ee4dc551a244c2e4d968970d2fd6dada1d3"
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


def read_stage(folder):
    path, order = folder / "crops/manifest.jsonl", folder / "order.json"
    if digest(path) != MANIFEST or digest(order) != ORDER:
        raise ValueError("changed crops or page order")
    return read_rows(path), json.loads(order.read_text())


def check_pair(control, candidate):
    for summary, adapter in ((control, None), (candidate, MIXED)):
        pins = dict(batch_size=8, repo=bench.MODELS["v1"].repo, torch="2.8.0+cu128",
                    cuda="12.8", transformers="5.14.1", text_attention="sdpa",
                    vision_attention="sdpa", mrope_section=[16, 24, 24], gpu="NVIDIA L40S",
                    adapter_sha256=adapter)
        if any(summary.get(k) != v for k, v in pins.items()):
            raise ValueError("unexpected runtime, model or adapter")
    if comparison_settings(control, True) != comparison_settings(candidate, True):
        raise ValueError("different GPU, inputs or generation settings")


def measure(pair):
    ref, hyp = pair
    counts = Counter(pages=1, exact_pages=int(ref == hyp), empty_pages=int(not hyp))
    for unit, split in (("cp", list), ("g", gcer.seg), ("w", str.split)):
        a, b = split(ref), split(hyp)
        counts[unit + "_ref"] = len(a)
        counts[unit + "_err"] = gcer.levenshtein_ops(a, b)[0]
    return counts


def combine(ids, readings):
    # Do not collapse a repeated detection or discard a partial answer.
    rows = [readings[key] for key in ids]
    text = gcer.norm(" ".join(row["hyp"] for row in rows))
    stats = Counter(crops=len(rows), empty_crops=sum(not row["hyp"] for row in rows),
                    truncated=sum(row["truncated"] for row in rows))
    stats["pages_with_truncation"] = int(stats["truncated"] > 0)
    return text, stats


def changes(left, right):
    """Keep the pooled interval, count page outcomes and expose sensitivity to capped pages."""
    interval = paired_interval(left, right)
    counts = Counter(better=0, tied=0, worse=0, pages_with_cap=0, cap_page_delta=0)
    for (_, old), (_, new) in zip(left, right, strict=True):
        delta = new["g_err"] - old["g_err"]
        counts["better" if delta < 0 else "worse" if delta else "tied"] += 1
        if old["truncated"] or new["truncated"]:
            counts.update(pages_with_cap=1, cap_page_delta=delta)
    return dict(paired_ger_delta_95=interval, **counts)


def evaluate(source, folder, runs, workers):
    entries = pages(source)
    manifest, order = read_stage(folder)
    control, candidate = (load_run(run, manifest, allow_adapter=True) for run in runs)
    check_pair(control[0], candidate[0])
    readings = [{r["id"]: r for r in rows} for _, rows in (control, candidate)]
    # One computation per distinct pair of strings. Count every page below.
    tasks, pairs = {}, {}
    for model, lookup in zip(("v1", "mixed"), readings, strict=True):
        for tag in METHODS:
            items = tasks[model, tag] = []
            for (_, writer, ref), routing in zip(entries, order, strict=True):
                hyp, metadata = combine(routing[tag], lookup)
                pairs[ref, hyp] = None
                items.append((writer, (ref, hyp), metadata))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(pairs, pool.map(measure, pairs), strict=True))
    groups = {}
    for key, items in tasks.items():
        total = Counter()
        group = groups[key] = []
        for writer, pair, meta in items:
            value = results[pair]
            total.update(value)
            total.update(meta)
            group.append((writer, value))
        rates = {s + "er": round(100 * total[k + "_err"] / total[k + "_ref"], 3)
                 for s, k in [("c", "cp"), ("g", "g"), ("w", "w")]}
        print(*key, json.dumps(dict(total, **rates)))
    for tag in METHODS:
        print(tag, "mixed minus v1", json.dumps(changes(groups["v1", tag], groups["mixed", tag])))
    for model in ("v1", "mixed"):
        print(model, "v5 minus v3", json.dumps(changes(groups[model, "v3"], groups[model, "v5"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--score", type=Path, nargs=2, metavar=("V1", "MIXED"))
    args = parser.parse_args()
    if args.score:
        evaluate(args.source, args.stage, args.score, args.workers)
    else:
        stage(args.source, args.stage, args.workers)
