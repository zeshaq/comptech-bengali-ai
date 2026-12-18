"""Audit BPS2025 sheet/class collisions and exclude ambiguous rendered lines."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

# Zero-based directory labels from v2/build_bps_lines.py. Decomposed
# nukta-bearing classes are matched before their plain consonants.
CH = (list("অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ")
      + ["ড়", "ঢ়", "য়", "ৎ", "ং", "ঃ", "ঁ"] + list("১২৩৪৫৬৭৮৯০"))
ORDER = sorted(enumerate(CH), key=lambda item: -len(item[1]))
PAIRS = {(23, 3, 29), (23, 30, 35), (68, 51, 52), (109, 7, 51),
         (109, 8, 52), (109, 9, 53), (147, 54, 55)}
BLOCKED = {(sheet, cls) for sheet, *classes in PAIRS for cls in classes}
SHEETS = {w for w, _ in BLOCKED}
RENDER_SHA = "4dcd1d2f6a9504068747262d7b41a7d1cc3a339dc43776c01520b0fdb687a3a2"
TRAIN_SHA = "09ad1cfb2e410a363125c771d524f98ff05973b0e451896f860e3a85e19071e1"
SHEETS_SHA = "5d0de668071d59cd750655304f074e67664f2108340adef8c5e713ca8a256727"
CONFLICT_SHA = "1202097f09ea6093c93f223561bffbea9144418f50107ddbc310ba2b350f4d81"


def classes(text):
    text = unicodedata.normalize("NFC", text)
    offset = 0
    while offset < len(text):
        if text[offset] == " ":
            offset += 1
            continue
        for cls, glyph in ORDER:
            if text.startswith(glyph, offset):
                yield cls
                offset += len(glyph)
                break
        else:
            raise ValueError("unrecognized rendered BPS character")


def collisions(rows):
    """Require a single source image per key. Keep same-class copies distinct in counts."""
    images = defaultdict(set)
    keys = {}
    n = 0
    for writer, cls, digest in rows:
        n += 1
        key = writer, cls
        if keys.setdefault(key, digest) != digest:
            raise ValueError("ambiguous source key")
        images[digest].add(key)
    pairs = set()
    for group in images.values():
        if len({w for w, _ in group}) != 1:
            raise ValueError("same image occurs on different sheets")
        if len(group) == 2:
            (sheet, first), (_, second) = sorted(group)
            pairs.add((sheet, first, second))
        elif len(group) > 2:
            raise ValueError("unexpected multilateral label conflict")
    return pairs, dict(files=n, unique_keys=len(keys), unique_images=len(images),
                       repeated_keys=n - len(keys), conflicts=len(pairs))


def source_files(folder):
    for path in folder.glob("*/*/*"):
        match = re.match(r"img([0-9]+)", path.name)
        cls = int(path.parent.name)
        if (not match or not 0 <= cls < len(CH) or path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(folder.resolve())):
            raise ValueError("unexpected BPS source")
        yield int(match[1]), cls, hashlib.sha256(path.read_bytes()).digest()


def affected(row):
    sheet = int(row["writer"])
    if row.get("page", f"bps_{sheet}") != f"bps_{sheet}":
        raise ValueError("BPS sheet mismatch")
    return sum((sheet, cls) in BLOCKED for cls in classes(row["ref"]))


def check_ids(skipped, n, expected):
    digest = hashlib.sha256("".join(x + "\n" for x in skipped).encode()).hexdigest()
    if len(skipped) != n or len(set(skipped)) != n or digest != expected:
        raise ValueError("BPS exclusions changed, audit the renderer and source again")
    return set(skipped)


def exclusions(rows):
    """Verify the exact conflict subset and quarantine all four affected sheets."""
    rows = list(rows)
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("duplicate BPS row")
    check_ids([r["id"] for r in rows if affected(r)], 32, CONFLICT_SHA)
    return check_ids([r["id"] for r in rows if int(r["writer"]) in SHEETS], 53, SHEETS_SHA)


def eligible_bps(rows):
    rows = list(rows)
    blocked = exclusions(rows)
    if any(int(r["writer"]) % 5 == 0 for r in rows):
        raise ValueError("reserved BPS test sheet in training source")
    return [r for r in rows if r["id"] not in blocked and int(r["writer"]) % 10 != 1]


def load_rendered(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RENDER_SHA:
        raise ValueError("unexpected BPS rendered manifest")
    return [json.loads(line) for line in raw.splitlines()]


def training_rows(path):
    """Guard legacy assemblers with the same byte-level image and label pin as LoRA."""
    rows = eligible_bps(load_rendered(path))
    signature = hashlib.sha256()
    directory = (path.parent / "lines").resolve()
    for row in rows:
        name = row["id"] + ".jpg"
        image = directory / name
        if (not re.fullmatch(r"bps_tr_[0-9]{5}\.jpg", name) or row["img"] != "lines/" + name
                or image.is_symlink() or not image.is_file()):
            raise ValueError("unexpected BPS image path")
        item = dict(id=row["id"], img=name, image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                    ref=row["ref"], writer=row["writer"])
        signature.update((json.dumps(item, ensure_ascii=False) + "\n").encode())
    if signature.hexdigest() != TRAIN_SHA:
        raise ValueError("unexpected BPS training images")
    return rows


def audit(root):
    pairs, stats = collisions(source_files(root / "BPS2025/Raw data"))
    if (pairs != PAIRS or stats["files"] != 24398 or stats["unique_keys"] != 24388
            or stats["unique_images"] != 24381):
        raise ValueError("unexpected BPS inventory or conflicting classes")
    path = root / "train/bps_lines/manifest.jsonl"
    rows = load_rendered(path)
    retained = training_rows(path)
    blocked = exclusions(rows)
    train = [r for r in rows if int(r["writer"]) % 10 != 1]
    if (len(rows) != 3498 or len(train) != 3097 or any(int(r["writer"]) % 5 == 0 for r in rows)
            or not blocked <= {r["id"] for r in train}):
        raise ValueError("unexpected BPS rendering split")
    affected_rows = [r for r in train if r["id"] in blocked]
    return dict(stats, train_lines=len(train), glyphs=sum(len(list(classes(r["ref"]))) for r in train),
                skipped=len(blocked), kept=len(retained), retained_sheets=len({r["writer"] for r in retained}),
                conflicting_lines=sum(bool(affected(r)) for r in affected_rows),
                conflicting_glyphs=sum(affected(r) for r in affected_rows),
                skipped_by_sheet=Counter(r["writer"] for r in affected_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(json.dumps(audit(parser.parse_args().data), sort_keys=True))
