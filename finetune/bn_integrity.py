"""Verify which page supplied each BN-HTRd line. No model, text or network needed."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re

# The supplied exporter used these pages' annotations with the following scan.
# Exclude their derivatives too. Repaired crops need a separately verified version.
SHIFTED = {"9_1": "9_2", "9_2": "9_3", "9_3": "9_4", "9_4": "9_5", "9_5": "9_6",
           "65_1": "65_2", "65_2": "65_3", "121_1": "121_2"}
TEST_IDS = Path(__file__).resolve().parents[1] / "eval/test_split_page_ids.txt"


def held_out():
    data = TEST_IDS.read_bytes()
    if sha256(data).hexdigest() != "47d539afa84ad7b3aa1bf673361dd2a00cdf09dd1a2d31d160b21ab80524a04c":
        raise ValueError("review the changed BN-HTRd split before reuse")
    return set(data.decode().split())


def line_id(page, name):
    match = re.fullmatch(r"([0-9]+_[0-9]+)_([1-9][0-9]*)\.(?:jpg|png)", name, re.I)
    if not match or match[1] != page:
        raise ValueError("line filename and page disagree")
    return int(match[2])


def eligible_rows(path, *, faint=False):
    """Filter the supplied SFT and derived faint-ink manifests before assembling any mix."""
    held = held_out()
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if faint:
                page = row["page"]
                if not re.fullmatch(r"[0-9]+_[0-9]+", page):
                    raise ValueError("invalid faint source")
            else:
                page = row["meta"]["page"]
                url = row["image_info"][0]["image_url"]
                if url != "images/lines/" + Path(url).name:
                    raise ValueError("unexpected line path")
                line_id(page, Path(url).name)
            if page in held:
                raise ValueError("a test page is in the BN-HTRd input")
            if page not in SHIFTED:
                yield row


def boxes(folder, page):
    values = []
    for line in (folder / "Lines" / (page + ".txt")).read_text().splitlines():
        if line.strip():
            _, x, y, w, h = map(float, line.split())
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("invalid normalized line rectangle")
            values.append((x, y, w, h))
    return values


def projected(image, box):
    x, y, w, h = box
    height, width = image.shape[:2]
    return image[int((y-h/2)*height):int((y+h/2)*height),
                 int((x-w/2)*width):int((x+w/2)*width)]


def verify_writer(task):
    """Check the actual supplied JPEG bytes. Alternate scans are read only by the audit."""
    import cv2

    cv2.setNumThreads(1)
    folder, lines, trace = task
    pages = {p for p, _, _ in lines}
    annotations = {p: boxes(folder, p) for p in pages}
    scans = {}
    for path in folder.iterdir():
        if (path.suffix.lower() in (".jpg", ".jpeg", ".png")
                and re.fullmatch(folder.name + r"_[0-9]+", path.stem)
                and (trace or path.stem in pages)):
            if path.stem in scans or path.is_symlink():
                raise ValueError("ambiguous page scan")
            scans[path.stem] = path
    if not pages.issubset(scans):
        raise ValueError("missing page scan")
    candidates = []
    for page, path, part in lines:
        i = line_id(page, path.name)
        if path.is_symlink() or i > len(annotations[page]):
            raise ValueError("invalid line or missing annotation")
        gt = cv2.imread(str(path))
        if gt is None:
            raise ValueError("unreadable crop")
        candidates.append((page, part, annotations[page][i-1], gt.shape,
                           sha256(path.read_bytes()).digest(), []))
    for key, path in scans.items():
        source = cv2.imread(str(path))
        if source is None:
            raise ValueError("unreadable page")
        for nominal, _, box, shape, wanted, matches in candidates:
            if not trace and key != nominal:
                continue
            patch = projected(source, box)
            if patch.shape == shape:
                ok, jpg = cv2.imencode(".jpg", patch)
                if ok and sha256(jpg).digest() == wanted:
                    matches.append(key)
    counts = Counter()
    for page, part, _, _, _, matches in candidates:
        if len(matches) != 1 or (not trace and matches != [page]):
            raise ValueError(f"no unique byte match for a crop of page {page}")
        counts[part, page, matches[0]] += 1
    return counts


def verify(dataset, entries, *, trace=False, workers=4):
    by_writer = defaultdict(list)
    seen = set()
    held = held_out()
    for page, path, part in entries:
        line = line_id(page, path.name)
        if (page, line) in seen or ((page in held) != (trace and part == "test")):
            raise ValueError("duplicate line or invalid nominal test page assignment")
        seen.add((page, line))
        by_writer[page.split("_")[0]].append((page, path, part))
    if not seen:
        raise ValueError("no lines to verify")
    tasks = [(dataset / w, rows, trace) for w, rows in by_writer.items()]
    counts = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(verify_writer, tasks):
            counts.update(result)
    return counts


def scored_lines(data, words):
    """Read only for a post-run audit, never while assembling a training set."""
    from io import BytesIO
    from PIL import Image

    directory = data / "hwtestset"
    manifest = directory / "manifest.jsonl"
    if sha256(manifest.read_bytes()).hexdigest() != "406f045bb93b9f3e0794a982d157039410a02e897fa88791b64cc92933ce148f":
        raise ValueError("unexpected test inventory")
    with manifest.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            page = row["page"]
            if row["kind"] == "word":
                words[page] += 1
                continue
            path = data / "BN-HTRd/Dataset" / page.split("_")[0] / "Lines" / page / (row["id"][2:] + ".jpg")
            buf = BytesIO()
            with Image.open(path) as image:
                image.convert("RGB").save(buf, format="JPEG", quality=95)
            if buf.getvalue() != (directory / row["img"]).read_bytes():
                raise ValueError("scored JPEG does not match the supplied line")
            yield page, path, "test"


def audit(data, workers, include_test=False):
    words = Counter()

    def inputs():
        for part in ("train", "val"):
            with (data / f"finetune/sft_{part}.ernie.jsonl").open(encoding="utf-8") as f:
                for row in map(json.loads, f):
                    url = row["image_info"][0]["image_url"]
                    if url != "images/lines/" + Path(url).name:
                        raise ValueError("invalid SFT path")
                    yield row["meta"]["page"], data / "finetune" / url, part
        if include_test:
            yield from scored_lines(data, words)

    counts = verify(data / "BN-HTRd/Dataset", inputs(), trace=True, workers=workers)
    held, totals = held_out(), Counter()
    for (part, page, physical), n in sorted(counts.items()):
        totals[part, "same" if page == physical else "shifted"] += n
        if page != physical:
            print(part, page, "from", physical, n, "held" if physical in held else "")
            if SHIFTED.get(page) != physical:
                raise ValueError("previously unrecorded page shift")
    for key, n in sorted(totals.items()):
        print(*key, n)
    if include_test:
        physical = {s: {p for (part, _, p) in counts if part == s} for s in ("train", "val", "test")}
        for part, pages in physical.items():
            print(part, "physical pages", len(pages))
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            if physical[left] & physical[right]:
                raise ValueError("physical page overlap between line splits")
        print("words on train pages", sum(words[p] for p in physical["train"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--include-test", action="store_true", help="also verify scored line sources")
    args = parser.parse_args()
    audit(args.data, args.workers, args.include_test)
