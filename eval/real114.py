"""Real 114: blind line crops of real scanned book pages, staged and locked, scored as text only.

One locked set of crops is read once by every model. See results/REAL114-PROTOCOL.md.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zipfile

if __package__:
    from . import pages104 as base, real114_text as rt, sharp113
else:
    import pages104 as base
    import real114_text as rt
    import sharp113

checked, digest, require = base.checked, base.digest, base.require
confidence = base.confidence
SEGMENT_PIN = "5ee06b3d70979e39920384434f793078056d0799b6d761c4f5180dabe2e6e74b"
SEGMENT_DIR = Path(__file__).resolve().parent.parent / "scan-service" / "app"
SEEDS = (1217, 1218, 1219, 1220, 1221, 1222)
METRICS = ("words_read", "numbers_read", "chars_matched")
SUMS = ("words", "numbers", "marks", "words_read", "numbers_read", "marks_read",
        "extra_words", "extra_numbers", "extra_marks", "chars", "chars_matched",
        "pages_scored", "pages_sound")


def index(root):
    """One row per usable page of the dataset root: id, book, split, image path and transcript lines."""
    root = Path(root)
    rows = []
    for doc in sorted((root / "Word Folder").glob("*/*.docx")):
        book, name = doc.parent.name, doc.stem
        image = root / "Image Folder" / book / (name + ".jpg")
        if not doc.stat().st_size or not image.exists():
            continue
        split = "dev" if hashlib.sha256(book.encode()).digest()[0] < 32 else "test"
        rows.append({"id": f"{book}/{name}", "book": book, "split": split,
                     "image": str(image), "lines": _docx_lines(doc)})
    return rows


def _docx_lines(path):
    """The transcript lines of one .docx: paragraphs, line breaks and tabs, whitespace collapsed."""
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    out = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        para = re.sub(r"<w:br[^>]*/>|<w:cr[^>]*/>", "<w:t>\n</w:t>", para)
        para = re.sub(r"<w:tab[^>]*/>", "<w:t> </w:t>", para)
        text = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", para))
        out += [" ".join(t.split()) for t in text.split("\n") if t.strip()]
    return out


def set_aside(page):
    """Why a page is set aside before scoring, or None: too many transcript lines for its bands, or too narrow."""
    too_many = page["transcript_lines"] > 1.3 * len(page["bands"])
    narrow = page["size"][0] < 1000
    if too_many and narrow:
        return "both"
    if too_many:
        return "lines"
    if narrow:
        return "width"
    return None


@lru_cache(maxsize=None)
def _tools():
    """OpenCV and the pinned segmenter, imported and checked once so tests need neither."""
    import cv2
    checked(SEGMENT_DIR / "segment.py", SEGMENT_PIN)
    if str(SEGMENT_DIR) not in sys.path:
        sys.path.insert(0, str(SEGMENT_DIR))
    from segment import segment_lines, deskew_full
    return cv2, segment_lines, deskew_full


def _segment_page(image):
    """The original and deskewed page images and the pinned segmentation of one page."""
    cv2, segment_lines, deskew_full = _tools()
    gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    require(gray is not None, "a page image could not be read")
    seg = segment_lines(gray)
    flat = deskew_full(gray, seg["angle"]) if seg["angle"] else gray
    return gray, flat, seg


def _crop_bands(flat, seg):
    """One page's kept line crops: ledger bands, skipped count and keyed PNG bytes."""
    cv2, _, _ = _tools()
    bands, skipped, crops = [], 0, {}
    for line in seg["lines"]:
        x0, y0, x1, y1 = line["box_r"]
        x1, y1 = min(x1, flat.shape[1]), min(y1, flat.shape[0])
        if not (4 <= x1 - x0 <= 2048 and 4 <= y1 - y0 <= 256):
            skipped += 1
            continue
        _, raw = cv2.imencode(".png", flat[y0:y1, x0:x1], [cv2.IMWRITE_PNG_COMPRESSION, 6])
        key = hashlib.sha256(raw.tobytes()).hexdigest()
        crops[key] = (raw.tobytes(), x1 - x0, y1 - y0)
        bands.append({"id": key, "box": [x0, y0, x1, y1]})
    return bands, skipped, crops


def _page_work(row):
    """Segment one page into its ledger entry and keyed crops, before any set-aside."""
    gray, flat, seg = _segment_page(row["image"])
    bands, skipped, crops = _crop_bands(flat, seg)
    page = {"id": row["id"], "book": row["book"], "size": list(gray.shape[::-1]),
            "angle": seg["angle"], "bands": bands, "skipped": skipped,
            "transcript_lines": len(row["lines"])}
    return page, crops


def _manifest_line(key, width, height):
    """One blind manifest line: the fields every model binds its readings by."""
    return json.dumps({"id": key, "image_sha256": key, "img": key + ".png",
                       "width": width, "height": height}, sort_keys=True, ensure_ascii=False) + "\n"


def _ledger_line(page):
    """One page ledger line, canonical JSON."""
    return json.dumps(page, sort_keys=True, ensure_ascii=False) + "\n"


def lock_digest(lock):
    """The sha256 of a lock's canonical JSON: the digest every stage and verify prints."""
    return digest(json.dumps(lock, sort_keys=True).encode())


def crops(rows, out):
    """Reproduce the development crops byte for byte: blind crops, a manifest and a page ledger."""
    out = Path(out)
    os.makedirs(out / "inputs", mode=0o700, exist_ok=False)
    all_crops, pages = {}, []
    for row in rows:
        page, page_crops = _page_work(row)
        all_crops.update(page_crops)
        pages.append(page)
    with open(out / "inputs" / "manifest.jsonl", "xb") as f:
        for key in sorted(all_crops):
            raw, width, height = all_crops[key]
            with open(out / "inputs" / (key + ".png"), "xb") as g:
                g.write(raw)
            f.write(_manifest_line(key, width, height).encode())
    with open(out / "pages.jsonl", "x") as f:
        for page in pages:
            f.write(_ledger_line(page))
    return {"pages": len(pages), "bands": sum(len(page["bands"]) for page in pages),
            "crops": len(all_crops), "skipped": sum(page["skipped"] for page in pages),
            "manifest_sha256": digest((out / "inputs" / "manifest.jsonl").read_bytes())}


def _stage_bytes(rows):
    """The manifest bytes, ledger bytes and scored crops a staged set writes, without writing."""
    scored, ledger = {}, []
    for row in rows:
        page, page_crops = _page_work(row)
        reason = set_aside(page)
        page["aside"] = reason is not None
        page["aside_reason"] = reason
        ledger.append(page)
        if reason is None:
            scored.update(page_crops)
    manifest = "".join(_manifest_line(key, *scored[key][1:]) for key in sorted(scored)).encode()
    ledger_bytes = "".join(_ledger_line(page) for page in ledger).encode()
    return manifest, ledger_bytes, scored


def stage(rows, out):
    """Write the locked input set: scored crops only, the page ledger and the lock."""
    out = Path(out)
    os.makedirs(out / "inputs", mode=0o700, exist_ok=False)
    splits = {row["split"] for row in rows}
    require(len(splits) == 1, "a staged set holds one split")
    manifest, ledger_bytes, scored = _stage_bytes(rows)
    lock = {"version": "real114-lock-1", "split": splits.pop(),
            "manifest_sha256": digest(manifest), "ledger_sha256": digest(ledger_bytes)}
    for key in sorted(scored):
        with open(out / "inputs" / (key + ".png"), "xb") as g:
            g.write(scored[key][0])
    with open(out / "inputs" / "manifest.jsonl", "xb") as f:
        f.write(manifest)
    with open(out / "ledger.jsonl", "x") as f:
        f.write(ledger_bytes.decode())
    with open(out / "lock.json", "x") as f:
        f.write(json.dumps(lock, sort_keys=True))
    print(lock_digest(lock))
    return lock


def _verified(root, out, lock_sha):
    """Rebuild the staged set from the dataset and check every byte against the lock."""
    out = Path(out)
    on_disk = (out / "lock.json").read_bytes()
    require(digest(on_disk) == lock_sha, "the lock file does not match the lock digest")
    lock = json.loads(on_disk)
    require(lock.get("version") == "real114-lock-1" and lock.get("split") in ("dev", "test")
            and set(lock) == {"version", "split", "manifest_sha256", "ledger_sha256"}
            and all(re.fullmatch("[0-9a-f]{64}", lock[k]) for k in ("manifest_sha256", "ledger_sha256")),
            "invalid lock")
    rows = [row for row in index(root) if row["split"] == lock["split"]]
    manifest, ledger_bytes, _ = _stage_bytes(rows)
    require(digest(manifest) == lock["manifest_sha256"], "the rebuilt manifest differs from the staged lock")
    require(digest(ledger_bytes) == lock["ledger_sha256"], "the rebuilt ledger differs from the staged lock")
    require((out / "inputs" / "manifest.jsonl").read_bytes() == manifest,
            "the staged manifest differs from the rebuild")
    require((out / "ledger.jsonl").read_bytes() == ledger_bytes,
            "the staged ledger differs from the rebuild")
    keys = {json.loads(line)["id"] for line in manifest.decode().splitlines()}
    require({p.stem for p in (out / "inputs").glob("*.png")} == keys, "crop files and manifest disagree")
    for key in sorted(keys):
        require(digest((out / "inputs" / (key + ".png")).read_bytes()) == key,
                "a crop does not hash to its name")
    ledger = [json.loads(line) for line in ledger_bytes.decode().splitlines()]
    return lock, rows, ledger


def verify(root, out, lock_sha):
    """Rebuild the staged set byte for byte and return its lock."""
    lock, _, _ = _verified(root, out, lock_sha)
    return lock


def _zero():
    return {key: 0 for key in SUMS}


def _add(acc, counts):
    for key in SUMS:
        if key in counts:
            acc[key] += counts[key]
    acc["pages_scored"] += 1
    acc["pages_sound"] += bool(counts["numbers_sound"])


def tally(ledger, transcripts, texts):
    """Each model's text-only counts over the scored pages, by book and in total."""
    readers = {}
    for tag, crop_texts in texts.items():
        books, total = {}, _zero()
        for page in ledger:
            if page["aside"]:
                continue
            counts = rt.page(transcripts[page["id"]], [crop_texts[band["id"]] for band in page["bands"]])
            _add(books.setdefault(page["book"], _zero()), counts)
            _add(total, counts)
        readers[tag] = {"books": books, "total": total}
    return readers


def aside_counts(ledger):
    """How many pages each set-aside rule removed, with the total kept."""
    out = Counter(page["aside_reason"] for page in ledger if page["aside"])
    out["kept"] = sum(not page["aside"] for page in ledger)
    return dict(out)


def pairs(sums):
    """Each blur fit against its control per seed, and the sum over the six seeds."""
    out, total = {}, {key: 0 for key in METRICS}
    for seed in SEEDS:
        delta = {key: sums[f"blur-{seed}"][key] - sums[f"control-{seed}"][key] for key in METRICS}
        out[str(seed)] = delta
        for key in METRICS:
            total[key] += delta[key]
    out["sum"] = total
    return out


def verdict(total):
    """The protocol's line: summed over six seeds the blur fits read no fewer of any metric."""
    return {"words_read": total["words_read"], "numbers_read": total["numbers_read"],
            "chars_matched": total["chars_matched"],
            "met": all(total[key] >= 0 for key in METRICS)}


def load_runs(runs, inputs, expected, models_lock, models_pin):
    """Bind every model's run to the staged manifest and return each model's text per crop."""
    models = sharp113.lock(models_lock, models_pin)
    require(set(runs) == {"syllable-27", *sharp113.FITS}, "the run set is not the thirteen of the protocol")
    texts = {}
    for tag in sorted(runs):
        if tag == "syllable-27":
            _, records = confidence.load_run(Path(runs[tag]), inputs, expected)
        else:
            _, records = sharp113.load_fit(Path(runs[tag]), inputs, expected, tag, models[tag])
        texts[tag] = {rec["id"]: " ".join(w["text"] for w in rec["words"]) for rec in records}
    return texts


def score(dataset_root, staged_root, lock_sha, runs, models_lock, models_pin):
    """The study's score file: every model's counts, the pairs and the verdict, verified before counting."""
    lock, rows, ledger = _verified(dataset_root, staged_root, lock_sha)
    transcripts = {row["id"]: row["lines"] for row in rows}
    texts = load_runs(runs, Path(staged_root) / "inputs", lock["manifest_sha256"],
                      models_lock, models_pin)
    readers = tally(ledger, transcripts, texts)
    pair_sum = pairs({tag: agg["total"] for tag, agg in readers.items()})
    return {"study": {"lock_sha256": lock_sha, "inputs_sha256": lock["manifest_sha256"],
                      "harness_sha256": digest(Path(__file__).read_bytes())},
            "aside": aside_counts(ledger), "readers": readers, "pairs": pair_sum,
            "verdict": verdict(pair_sum["sum"])}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("index", help="write the page index as JSON")
    p.add_argument("dataset_root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("crops", help="write blind line crops for one split")
    p.add_argument("dataset_root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", default="all", choices=("dev", "test", "all"))
    p = sub.add_parser("stage", help="write the locked input set for one split")
    p.add_argument("dataset_root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", required=True, choices=("dev", "test"))
    p = sub.add_parser("verify", help="rebuild the staged set and check the lock")
    p.add_argument("dataset_root", type=Path)
    p.add_argument("staged", type=Path)
    p.add_argument("--lock-sha", required=True)
    p = sub.add_parser("score", help="score every model's run as text only")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--staged", type=Path, required=True)
    p.add_argument("--lock-sha", required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--models-lock", type=Path, required=True)
    p.add_argument("--models-pin", required=True)
    p.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "index":
        rows = index(args.dataset_root)
        with open(args.out, "x") as f:
            json.dump(rows, f, ensure_ascii=False)
        print(len(rows), "pages")
    elif args.command == "crops":
        rows = [row for row in index(args.dataset_root)
                if args.split == "all" or row["split"] == args.split]
        print(json.dumps(crops(rows, args.out), sort_keys=True))
    elif args.command == "stage":
        rows = [row for row in index(args.dataset_root) if row["split"] == args.split]
        stage(rows, args.out)
    elif args.command == "verify":
        print(lock_digest(verify(args.dataset_root, args.staged, args.lock_sha)))
    elif args.command == "score":
        result = score(args.dataset, args.staged, args.lock_sha, json.loads(args.runs.read_text()),
                       args.models_lock, args.models_pin)
        text = json.dumps(result, sort_keys=True, allow_nan=False) + "\n"
        if args.out:
            with open(args.out, "x") as f:
                f.write(text)
            print(args.out, digest(text.encode()))
        else:
            print(text, end="")


if __name__ == "__main__":
    main()