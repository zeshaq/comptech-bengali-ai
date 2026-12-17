"""Read a complete frozen lab snapshot, or check a previously saved inventory.

Outputs are private benchmark evidence. This never loads a model or grants
permission to serve it. Use Python 3.11+ with -I to avoid snapshot imports.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

# Revision -> (repository, SHA-256 of sorted [name, byte count, SHA-256] triples).
# Include cards, templates and licence notices even if inference ignores them.
PINS = {
    "1429249a4aff1455812af052e58701cf2462684c": (
        "hasanmdsadadul/PaddleOCR-VL-1.6-Bangla",
        "10eee4e4e4f9c89059882bcfe25d394c37dca23ac7539740e96e2e2ff657261e"),
    "89dff80b34cb7c70e914d75deb67d3ab414a3c02": (
        "zeshaq/comptech-paddleocr-bangla",
        "bd308c850f69cfbab76f1dd896b6c1a6bfa64b24c4d583d7756485d6d9358c3b"),
    "842da3794eaa0b77d5f08bae87a17459d91ff475": (
        "google/gemma-4-31B-it",
        "b53b26a690f72c679114c6cae611ddc09b5dd2d014a5674d6530d541513fc907"),
    "85e877da0194d48041fcdf91292fa55c21cb1b30": (
        "zeshaq/comptech-gemma-bangla",
        "a79a8b32a71b89591caced7a08754fade2f5561373a4a34164573da356a109b9"),
}


def manifest(revision, entries):
    if revision not in PINS:
        raise ValueError("Unknown snapshot revision")
    repo, pin = PINS[revision]
    rows = sorted(entries)
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    if digest != pin:
        raise ValueError("Unexpected file list, size or SHA-256")
    return dict(scope="offline-benchmark", repository=repo, revision=revision,
                inventory_sha256=digest, bytes=sum(r[1] for r in rows),
                files=[dict(name=n, bytes=size, sha256=sha) for n, size, sha in rows])


def fingerprint(path):
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError("Expected single-link regular files")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise ValueError("File replaced during read")
    after = path.lstat()
    if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
        raise ValueError("File changed during read")
    return path.name, before.st_size, digest


def collect(folder):
    folder = folder.absolute()
    revision = folder.name
    if revision not in PINS or folder.parent.name != PINS[revision][0].split("/")[1]:
        raise ValueError("Expected a pinned repository basename and revision directory")
    if any(p.is_symlink() for p in (folder, *folder.parents)):
        raise ValueError("Unexpected link in snapshot path")
    entries = list(folder.iterdir())
    result = manifest(revision, map(fingerprint, entries))
    if set(folder.iterdir()) != set(entries):
        raise ValueError("Snapshot changed during read")
    return result


def encode(report):
    return (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()


def review(raw):
    """Check canonical archived evidence only. No snapshot files are opened."""
    try:
        saved = json.loads(raw)
        rows = [(item["name"], item["bytes"], item["sha256"]) for item in saved["files"]]
        expected = manifest(saved["revision"], rows)
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed archived inventory") from error
    if raw != encode(expected):
        raise ValueError("Archived inventory fields or encoding changed")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--snapshot", type=Path, help="hash every staged file and output private JSON")
    choice.add_argument("--review", type=Path, help="verify archived JSON only and print totals")
    args = parser.parse_args()
    if args.review:
        info = review(args.review.read_bytes())
        print(info["repository"], info["revision"], len(info["files"]), info["bytes"], info["inventory_sha256"])
    else:
        sys.stdout.buffer.write(encode(collect(args.snapshot)))
