"""Private DATA-02 layer audit of explicitly selected Gazette PDFs."""
import argparse
from collections import Counter
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import subprocess

from PIL import Image

if __package__:
    from .lab_job import digest, publish
else:
    from lab_job import digest, publish


def poppler(tool, path, *options):
    outputs = ["-"] if tool == "pdftotext" else []
    return subprocess.check_output([tool, *options, str(path.resolve()), *outputs], timeout=90,
                                   stderr=subprocess.DEVNULL, env=dict(os.environ, LC_ALL="C"))


def inspect(path, count):
    text = poppler("pdftotext", path, "-layout", "-enc", "UTF-8").decode()
    sections = text.split("\f")
    if len(sections) != count + 1 or sections[-1].strip():
        raise ValueError("Page count mismatch")
    images = Counter()
    for line in poppler("pdfimages", path, "-list").splitlines()[2:]:
        fields = line.split()
        if fields and fields[2] == b"image":
            images[int(fields[0])] += 1
    for page, section in enumerate(sections[:-1], 1):
        compact = "".join(section.split())
        if compact:
            kind = "mixed" if images[page] else "text"
        elif images[page]:
            kind = "image"
        else:
            data = poppler("pdftoppm", path, "-gray", "-scale-to", "900", "-singlefile",
                           "-f", str(page), "-l", str(page))
            with Image.open(BytesIO(data)) as view:
                kind = "blank" if view.getextrema()[0] == 255 else "vector"
        yield dict(page=page, kind=kind, characters=len(compact), images=images[page],
                   bengali=sum("\u0980" <= c <= "\u09ff" for c in compact),
                   replacements=compact.count("\ufffd"), columns_hint="        " in section.strip(),
                   text_verified=False, geometry_verified=False)


def audit(catalogue, directory, approved, out):
    ledger = catalogue / "pdfs.jsonl"
    receipt = json.loads((catalogue / "receipt.json").read_text())
    ledger_data = ledger.read_bytes()
    if (receipt["schema"] != 1 or
            hashlib.sha256(ledger_data).hexdigest() != receipt["sha256"]["pdfs.jsonl"]):
        raise ValueError("Unverified inventory")
    entries = [json.loads(line) for line in ledger_data.splitlines()]
    frequency = Counter(row["sha256"] for row in entries)
    eligible = {r["sha256"]: r for r in entries
                if r["family"] == "BangladeshGazette2026" and r["disposition"] == "review"
                and frequency[r["sha256"]] == 1}
    selection = approved.read_bytes()
    selected = set(selection.decode("ascii").split())
    if not selected or not selected <= eligible.keys():
        raise ValueError("Unknown, duplicate or restricted selection")
    out = out.parent.resolve(strict=True) / out.name
    if any((p / ".git").exists() for p in out.parents) or any(
            out.is_relative_to(p.resolve()) for p in (catalogue, directory)):
        raise ValueError("Use fresh private output outside Git and input")
    out.mkdir(mode=0o700)
    kinds = Counter()
    done = set()
    bengali_pages = 0
    with (out / "layers.jsonl").open("x") as result:
        for path in sorted(directory.glob("*.pdf")):
            sha = digest(path)
            if sha not in selected or sha in done:
                continue
            entry = eligible[sha]
            try:
                rows = list(inspect(path, entry["pages"]))
            except (subprocess.SubprocessError, ValueError, OSError):
                rows = [dict(page=i, kind="unreadable", text_verified=False,
                             geometry_verified=False) for i in range(1, entry["pages"] + 1)]
            if digest(path) != sha:
                raise ValueError("Source changed")
            for row in rows:
                kinds[row["kind"]] += 1
                bengali_pages += int(row.get("bengali", 0) > 0)
                print(json.dumps(dict(row, id=entry["id"])), file=result)
            done.add(sha)
    if done != selected or sum(kinds.values()) != sum(eligible[s]["pages"] for s in selected):
        raise ValueError("Incomplete selection")
    state = dict(schema=1, files=len(done), classes=kinds, bengali_pages=bengali_pages,
                 catalogue=receipt["sha256"]["pdfs.jsonl"], selection=hashlib.sha256(selection).hexdigest(),
                 layers=digest(out / "layers.jsonl"))
    publish(out, state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalogue", "directory", "approved", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    state = audit(**vars(args))
    print(json.dumps({k: state[k] for k in ("files", "classes", "bengali_pages")}))
