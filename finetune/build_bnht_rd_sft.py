#!/usr/bin/env python3
"""Build ERNIEKit + Axolotl SFT jsonl from BN-HTRd, excluding the 75 held-out test pages.

Licence: BN-HTRd is CC-BY-4.0 (Mendeley doi:10.17632/743k6dm543). Do not include
any page id listed in test_split_page_ids.txt. The bake-off test images were
sampled only from those 75 pages.

Usage:
  python3 build_bnht_rd_sft.py \
    --root /data/BN-HTRd/Dataset \
    --test-ids /data/test_split_page_ids.txt \
    --out /eval/finetune/bnht_rd
"""
from __future__ import annotations
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import argparse, collections, json, os, re, shutil, unicodedata
sys.path.insert(0, str(_REPO / "finetune"))
from bn_integrity import SHIFTED, verify

try:
    import openpyxl
except ImportError:
    openpyxl = None

LATIN = re.compile(r"[A-Za-z0-9]")
BN = re.compile(r"[\u0980-\u09FF]")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:?!।)\]”’])", r"\1", s)
    s = re.sub(r"([(\[“‘])\s+", r"\1", s)
    return s


def page_id_from_stem(stem: str) -> str | None:
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{parts[0]}_{parts[1]}"
    return None


def find_line_image(folder: Path, page: str, line: int) -> Path | None:
    candidates = [
        folder / "Lines" / page / f"{page}_{line}.jpg",
        folder / "Lines" / page / f"{page}_{line}.JPG",
        folder / "Lines" / page / f"{page}_{line}.png",
        folder / "Lines" / f"{page}_{line}.jpg",
        folder / "Lines" / f"{page}_{line}.JPG",
        folder / "Lines" / f"{page}_{line}.png",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def find_word_image(folder: Path, page: str, line: int, word: int) -> Path | None:
    stem = f"{page}_{line}_{word}"
    for ext in (".JPG", ".jpg", ".png", ".PNG"):
        for parent in (folder / "Words" / page, folder / "Words"):
            p = parent / f"{stem}{ext}"
            if p.is_file():
                return p
    return None


def _rows_raw_xml(xlsx: Path):
    """Fallback reader for workbooks whose styles.xml openpyxl rejects (e.g. folder 34)."""
    import zipfile, xml.etree.ElementTree as ET
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx) as z:
        sst = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                sst.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        for row in sheet.iter("{%s}row" % ns["m"]):
            vals = {}
            for c in row.findall("m:c", ns):
                col = re.match(r"[A-Z]+", c.get("r")).group(0)
                v = c.find("m:v", ns)
                if v is None:
                    is_ = c.find("m:is", ns)
                    vals[col] = "".join(t.text or "" for t in is_.iter("{%s}t" % ns["m"])) if is_ is not None else None
                elif c.get("t") == "s":
                    vals[col] = sst[int(v.text)]
                else:
                    vals[col] = v.text
            yield (vals.get("A"), vals.get("B"))


def load_xlsx_words(xlsx: Path) -> dict[tuple[str, int], list[tuple[int, str]]]:
    byline: dict[tuple[str, int], list[tuple[int, str]]] = collections.defaultdict(list)
    if not xlsx.is_file():
        return byline
    if openpyxl is None:
        # Sheet 1 is not always the active one (e.g. writer 17).
        raise RuntimeError("Install openpyxl from requirements.txt before building BN-HTRd")
    try:
        workbook = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
        try:
            rows = list(workbook.active.iter_rows(values_only=True))[1:]
        finally:
            workbook.close()
    except Exception as e:
        print(f"openpyxl failed on {xlsx} ({type(e).__name__}); using raw-XML fallback")
        rows = list(_rows_raw_xml(xlsx))[1:]
    for r in rows:
        if not r or not r[0] or r[1] is None:
            continue
        p = str(r[0]).strip().split("_")
        if len(p) != 4:
            continue
        try:
            page, L, W = f"{p[0]}_{p[1]}", int(p[2]), int(p[3])
        except ValueError:
            continue
        byline[(page, L)].append((W, str(r[1])))
    for k in byline:
        byline[k].sort()
    return byline


def load_line_txt(folder: Path, page: str, line: int) -> str:
    for p in (
        folder / "Lines" / page / f"{page}_{line}.txt",
        folder / "Lines" / f"{page}_{line}.txt",
        folder / "Lines" / f"{page}.txt",
    ):
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    return ""


def ok_text(t: str, maxlen: int) -> bool:
    # ASCII digits/Latin are kept (real BN-HTRd GT, e.g. years); the held-out test lines contain them too.
    return bool(t) and len(BN.findall(t)) >= 1 and len(t) <= maxlen


def rec(kind: str, src: Path, text: str, page: str, image_rel: str) -> dict:
    return {
        "kind": kind,
        "page": page,
        "image_url": image_rel,
        "src": str(src),
        "text": text,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(_DATA / "BN-HTRd" / "Dataset"))
    ap.add_argument("--test-ids", default=str(_REPO / "eval" / "test_split_page_ids.txt"))
    ap.add_argument("--out", default=str(_DATA / "finetune"))
    ap.add_argument("--copy-images", action="store_true", help="Copy used images into out/images/")
    ap.add_argument("--include-words", action="store_true", help="Also emit word crops (stage 2)")
    ap.add_argument("--max-line-len", type=int, default=200)
    ap.add_argument("--max-word-len", type=int, default=25)
    args = ap.parse_args()

    root = Path(args.root)
    test_ids = {ln.strip() for ln in Path(args.test_ids).read_text().split() if ln.strip()}
    out = Path(args.out)
    img_root = out / "images"
    out.mkdir(parents=True, exist_ok=True)
    if args.copy_images:
        img_root.mkdir(parents=True, exist_ok=True)

    lines, words = [], []
    skipped_test = skipped_empty = 0
    folders = sorted([p for p in root.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))
    for folder in folders:
        xlsx = folder / f"{folder.name}.xlsx"
        if not xlsx.is_file():
            alt = sorted(folder.glob("*.xlsx"))
            xlsx = alt[0] if alt else xlsx
            print(f"folder {folder.name}: xlsx -> {xlsx.name}")
        byline = load_xlsx_words(xlsx)
        # lines from xlsx
        seen_line = set()
        for (page, L), ww in byline.items():
            if page in test_ids:
                skipped_test += 1
                continue
            src = find_line_image(folder, page, L)
            if not src:
                continue
            text = norm(" ".join(w for _, w in ww))
            if not ok_text(text, args.max_line_len):
                skipped_empty += 1
                continue
            rel = f"images/lines/{src.name}"
            lines.append(rec("line", src, text, page, rel))
            seen_line.add((page, L))
            if args.include_words:
                for wi, w in ww:
                    wsrc = find_word_image(folder, page, L, wi)
                    wt = norm(w)
                    if not wsrc or not ok_text(wt, args.max_word_len):
                        continue
                    wrel = f"images/words/{wsrc.name}"
                    words.append(rec("word", wsrc, wt, page, wrel))
        # do not scrape extra line files whose page is in test_ids
    # de-dup by source path
    def dedup(recs):
        seen, outl = set(), []
        for r in recs:
            if r["src"] in seen:
                continue
            seen.add(r["src"])
            outl.append(r)
        return outl

    lines, words = dedup(lines), dedup(words)
    print(f"folders={len(folders)} test_ids={len(test_ids)} lines={len(lines)} words={len(words)} skipped_test_rows={skipped_test} skipped_empty={skipped_empty}")
    # Freeze the original assignment before rejecting corrupt crops. Otherwise
    # the tail split would move historical train pages into validation.
    pages = sorted({r["page"] for r in lines})
    n_val = max(1, len(pages) // 20)
    val_pages = set(pages[-n_val:])
    rejected = sum(r["page"] in SHIFTED for r in lines)
    lines = [r for r in lines if r["page"] not in SHIFTED]
    words = [r for r in words if r["page"] not in SHIFTED]
    # A filename is insufficient: the supplied exporter skipped some images.
    verify(root, ((r["page"], Path(r["src"]), "sft") for r in lines))
    # safety: no test page leakage
    leak = [r for r in lines + words if r["page"] in test_ids]
    if leak:
        raise SystemExit(f"REFUSING: {len(leak)} records from held-out test pages")

    if args.copy_images:
        for r in lines:
            dst = img_root / "lines" / Path(r["src"]).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.read_bytes() != Path(r["src"]).read_bytes():
                raise ValueError("stale destination line, use a fresh output directory")
            if not dst.exists():
                shutil.copy2(r["src"], dst)
        if args.include_words:
            for r in words:
                dst = img_root / "words" / Path(r["src"]).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(r["src"], dst)

    def ernie_row(r):
        return {
            "image_info": [{"matched_text_index": 0, "image_url": r["image_url"]}],
            "text_info": [
                {"text": "OCR:", "tag": "mask"},
                {"text": r["text"], "tag": "no_mask"},
            ],
            "meta": {"kind": r["kind"], "page": r["page"]},
        }

    def axolotl_row(r):
        return {
            "images": [r["image_url"]],
            "messages": [
                {"role": "user", "content": [
                    {"type": "image", "image": r["image_url"]},
                    {"type": "text", "text": "OCR:"},
                ]},
                {"role": "assistant", "content": r["text"]},
            ],
            "meta": {"kind": r["kind"], "page": r["page"]},
        }

    def write_jsonl(path: Path, rows):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out / "train_lines.ernie.jsonl", [ernie_row(r) for r in lines])
    write_jsonl(out / "train_lines.axolotl.jsonl", [axolotl_row(r) for r in lines])
    if args.include_words:
        write_jsonl(out / "train_lines_words.ernie.jsonl", [ernie_row(r) for r in lines + words])
        write_jsonl(out / "train_words.ernie.jsonl", [ernie_row(r) for r in words])

    # tiny val split from train pages only (last 5% of lines by page), still excludes test pages
    train_l = [r for r in lines if r["page"] not in val_pages]
    val_l = [r for r in lines if r["page"] in val_pages]
    write_jsonl(out / "sft_train.ernie.jsonl", [ernie_row(r) for r in train_l])
    write_jsonl(out / "sft_val.ernie.jsonl", [ernie_row(r) for r in val_l])
    write_jsonl(out / "sft_train.axolotl.jsonl", [axolotl_row(r) for r in train_l])
    write_jsonl(out / "sft_val.axolotl.jsonl", [axolotl_row(r) for r in val_l])

    stats = {
        "license": "CC-BY-4.0",
        "source": "Mendeley BN-HTRd doi:10.17632/743k6dm543",
        "excluded_test_pages": len(test_ids),
        "excluded_shifted_lines": rejected,
        "line_records": len(lines),
        "word_records": len(words),
        "sft_train_lines": len(train_l),
        "sft_val_lines": len(val_l),
        "sft_val_pages": len({r["page"] for r in val_l}),
        "train_pages": len({r["page"] for r in train_l}),
        "writers_train": len({r["page"].split("_")[0] for r in train_l}),
    }
    json.dump(stats, (out / "stats.json").open("w"), indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
