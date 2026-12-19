"""Prep 115: the pinned Reader's page preparation on real scanned pages, as counts.

One run per page; it reads no text and no model output. See results/PREP115-PROTOCOL.md.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

if __package__:
    from . import pages104 as base, real114
else:
    import pages104 as base
    import real114

digest, require = base.digest, base.require
formats, pages = base.formats, base.pages
READER = Path.home() / "comptech-document-reader"
DEADLINE = 20.0
HEIGHT_CAP = 256
PROBE_COUNT = 24


def probe_rows(rows, count=PROBE_COUNT):
    """The development probe's selection: every k-th row of the split, capped at count."""
    return rows[:: max(1, len(rows) // count)][:count]


def prepare_page(engine, row):
    """One page through the pinned Reader's preparation stage: the record the protocol fixes."""
    data = Path(row["image"]).read_bytes()
    record = {"id": row["id"], "split": row["split"], "book": row["book"]}
    try:
        doc, = engine.documents.render_pages(data, "image/jpeg", first_page=1, last_page=1,
                                             max_pages=1, deadline=time.monotonic() + DEADLINE)
    except Exception as e:
        record["render_error"] = type(e).__name__ + ":" + str(getattr(e, "code", e))[:60]
        return record
    page, _prepared, crops = pages.prepare(engine, doc.image_base64, 0, "0" * 32)
    w, h, _ = engine.png.decode(doc.image_base64)
    hs = [b["bounds"][3] - b["bounds"][1] for b in page["bands"]]
    record.update(source=[doc.source_width, doc.source_height], rendered=[w, h],
                  orientation=doc.orientation, error=page["error"], bands=len(page["bands"]),
                  transcript_lines=len(row["lines"]),
                  heights=[min(hs), sorted(hs)[len(hs) // 2], max(hs)] if hs else None,
                  crops=len(crops))
    return record


def usable(record):
    """Whether a page's bands are usable under the definition the protocol fixes."""
    if "render_error" in record or record.get("error") is not None:
        return False
    if abs(record["bands"] - record["transcript_lines"]) > 1:
        return False
    return record["heights"] is not None and record["heights"][2] <= HEIGHT_CAP


def summary(records):
    """The counts the protocol fixes, from the per-page records."""
    return {"pages": len(records),
            "prepared": sum("render_error" not in r and r["error"] is None for r in records),
            "usable": sum(usable(r) for r in records),
            "errors": dict(Counter(r["error"] for r in records
                                   if "render_error" not in r and r["error"] is not None)),
            "render_errors": dict(Counter(r["render_error"] for r in records
                                          if "render_error" in r))}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe", help="reproduce the 24-page development probe")
    p.add_argument("dataset_root", type=Path)
    p.add_argument("--reader", type=Path, default=READER)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("run", help="run the preparation once per page of one split")
    p.add_argument("dataset_root", type=Path)
    p.add_argument("--split", required=True, choices=("dev", "test", "all"))
    p.add_argument("--reader", type=Path, default=READER)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = real114.index(args.dataset_root)
    if args.command == "probe":
        picked = probe_rows([row for row in rows if row["split"] == "dev"])
    else:
        picked = [row for row in rows if args.split == "all" or row["split"] == args.split]
    records = []
    with formats.pinned(args.reader) as engine:
        for row in picked:
            records.append(prepare_page(engine, row))
    result = {"summary": summary(records), "records": records}
    text = json.dumps(result, sort_keys=True, ensure_ascii=False) + "\n"
    if args.out:
        with open(args.out, "x") as f:
            f.write(text)
        print(args.out, digest(text.encode()))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()