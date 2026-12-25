"""DATA-01 private source inventory. No text extraction or model access."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

if __package__:
    from .lab_job import digest, publish
else:
    from lab_job import digest, publish


# Dataset-level restrictions follow the source guides. Never infer permission
# to train from a licence string or a successful metadata read.
SOURCES = {
    "BanglaTextDetectionRecognition": ("CC BY 4.0", "Real 114-119", "protected split"),
    "BengaliPrintDB": ("CC BY 4.0", "unknown", "needs references"),
    "BanglaFinDoc": ("CC BY 4.0", "unknown", "quarantine mapping"),
    "BangladeshGazette2026": ("private testing", "unknown", "review"),
    "BPS2025": ("CC BY 4.0", "glyph studies", "check exclusions"),
    "BanglaLekha-Isolated": ("CC BY 4.0", "numeral studies", "scoring only"),
    "Bongabdo": ("CC BY 4.0", "Bong 76", "protected split"),
    "BanglaWriting": ("CC BY-NC 3.0", "excluded", "noncommercial restriction"),
    "PromitoLipi": ("CC BY 4.0", "excluded", "check provenance"),
    "Dolil": ("unverified", "excluded", "sensitive"),
}
PENDING = ("unknown", "unknown", "pending")
GROUPS = {"scribd-handwritten": "handwriting", "scribd-printed-books": "books",
          "my-printed-scans": "personal"}


def record(family):
    rights, prior, disposition = SOURCES.get(family, PENDING)
    return dict(family=family, rights=rights, prior_use=prior, disposition=disposition)


def pages(path):
    result = subprocess.check_output(["pdfinfo", str(path)], timeout=15,
                                     stderr=subprocess.DEVNULL, env=dict(os.environ, LC_ALL="C"))
    match = re.search(rb"^Pages:\s+(\d+)", result, re.MULTILINE)
    if not match or int(match[1]) < 1:
        raise ValueError("Invalid page count")
    return int(match[1])


def fail(error):
    raise error


def build(root, out, reserved):
    root = root.resolve(strict=True)
    out = out.parent.resolve(strict=True) / out.name
    if not root.is_dir() or out.is_relative_to(root) or any((p / ".git").exists() for p in out.parents):
        raise ValueError("Use private output outside Git and input")
    out.mkdir(mode=0o700)
    collections = defaultdict(Counter)
    pdfs = []
    for folder, dirs, files in os.walk(root, onerror=fail):
        directory = Path(folder)
        dirs[:] = sorted(d for d in dirs if d != ".git" and not (directory / d).is_symlink())
        for name in sorted(files):
            path = directory / name
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root)
            parts = relative.parts
            suffix = path.suffix.lower()
            if parts[0] == "datasets" and len(parts) >= 3:
                family = parts[1]
                collections[family][suffix] += 1
                if family != "BangladeshGazette2026":
                    continue
            elif len(parts) == 1:
                family = "top-level"
            else:
                family = GROUPS.get(parts[0], "unclassified")
            if suffix == ".pdf":
                pdfs.append((path, family))
    groups = defaultdict(Counter)
    hashes = Counter()
    with (out / "pdfs.jsonl").open("x") as ledger:
        for path, family in pdfs:
            before = path.stat()
            sha = digest(path)
            hashes[sha] += 1
            row = record(family)
            row["id"] = hashlib.sha256(os.fsencode(path.relative_to(root))).hexdigest()
            row["sha256"] = sha
            group = groups[family]
            group["files"] += 1
            if sha in reserved:
                row["disposition"] = "held-out"
                group["held_out"] += 1
            else:
                try:
                    row["pages"] = pages(path)
                    group["pages"] += row["pages"]
                except (ValueError, subprocess.SubprocessError):
                    row["disposition"] = "unreadable"
                    group["failed"] += 1
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                    after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError("PDF changed during inventory")
            print(json.dumps(row, sort_keys=True), file=ledger)
    sources = [dict(record(k), id=f"source-{i}", files=v)
               for i, (k, v) in enumerate(sorted(collections.items()), 1)]
    (out / "sources.json").write_text(json.dumps(sources, sort_keys=True))
    receipt = dict(schema=1, reserved_pdf_count=len(reserved),
                   reservation_digest=hashlib.sha256("\n".join(sorted(reserved)).encode()).hexdigest(),
                   collections=len(sources), groups=groups, pdfs=len(pdfs),
                   pages=sum(g["pages"] for g in groups.values()),
                   distinct=len(hashes), extra_copies=len(pdfs) - len(hashes),
                   duplicate_groups=sum(n > 1 for n in hashes.values()),
                   sha256={n: digest(out / n) for n in ("pdfs.jsonl", "sources.json")})
    publish(out, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--reserved", type=Path, help="Private held-out PDF SHA-256 list")
    policy.add_argument("--no-reserved-pdfs", action="store_true",
                        help="Confirm prior-use audit found no reserved PDFs")
    args = parser.parse_args(argv)
    reserved = set(args.reserved.read_text().split()) if args.reserved else set()
    if args.reserved and not reserved:
        parser.error("Empty reservation list")
    if any(not re.fullmatch("[0-9a-f]{64}", value) for value in reserved):
        parser.error("Expected lowercase SHA-256 digests")
    result = build(args.root, args.out, reserved)
    print(json.dumps({k: v for k, v in result.items() if k != "sha256"}))


if __name__ == "__main__":
    main()
