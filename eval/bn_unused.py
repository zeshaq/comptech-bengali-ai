"""Freeze unseen BN-HTRd writer folders. Local CPU only, with no model readings.

BN-HTRd v4, Md Ataur Rahman et al., doi:10.17632/743k6dm543.4, CC BY 4.0.
See results/BN-UNUSED-PAGES.md. Only inputs/ may be staged for offline inference.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata
from xml.etree import ElementTree

from hw_score import hn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))
import bn_integrity as integrity
import build_bnht_rd_sft as builder

# Commit to ordered CPU labels, blind image order and the aggregate source inventory.
SOURCE = "61bb46600725d33ada8cce99dfe5ef0ddf9b5364b053ea0739a94f743d78074a"
MANIFEST = "4c429e06d57cac176eeb4f5666319d496c358d50dbf3c5b3520efd23e5dccb09"
LABELS = "f40dcdae02abc3071def44980c088f67a35bff209b7a2bf1e071052083cb269b"
ALL = "debd288bdb3effab40e18350d1846753315b13acb67123ce1302b1af258dd73f"
STRICT = "45766681eafe3213438387a7e7807056c9b78065c73c02f4e9d3f72329c705df"
VERIFIED = ("3514a14085e119e7e218bbd26ab98069b6039fbf189422a33956b8fade0818b8",
            "90c0ff88da90462b02ad22731ac5eb860e36fc2aa1de4ffe0c43043c91f1f4da")


def digest(data):
    return sha256(data).hexdigest()


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def subset_hash(refs, strict):
    return digest(pack(sorted(r["line"] for r in refs if not strict or r["strict"])))


def writer(page):
    return page.split("_")[0]


def wording(s):
    """Punctuation removal guards the split only. Scores use hn on each side."""
    return "".join(" " if unicodedata.category(c).startswith("P") else c
                   for c in hn(builder.norm(s))).split()


def stream(lines):
    return [(i, token) for i in sorted(lines) for token in wording(lines[i])]


def phrases(pages):
    known = set()
    for rows in pages:
        tokens = [s for _, s in stream(rows)]
        for n in range(1, 6):
            known.update(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
    return known


def exclude(rows, known):
    """A matching five-word window disqualifies every line that it touches."""
    bad = set()
    for i, s in rows.items():
        phrase = tuple(wording(s))
        if not phrase or (len(phrase) < 5 and phrase in known):
            bad.add(i)
    tokens = stream(rows)
    for i in range(len(tokens) - 4):
        window = tokens[i:i+5]
        if tuple(w for _, w in window) in known:
            bad.update(j for j, _ in window)
    return bad


def unique_pixels(raw, seen, decoded, *, add=True):
    import cv2
    import numpy as np

    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    key, pixels = digest(raw), (im.shape, digest(im.tobytes()))
    if key in seen or pixels in decoded:
        raise ValueError("duplicate image bytes or decoded grayscale")
    if add:
        seen.add(key)
        decoded.add(pixels)


def fresh_pages(scans, train, val, held):
    declared = train | val | held
    used = declared | {integrity.SHIFTED.get(p, p) for p in declared}
    if train & val or (train | val) & held or not used <= set(scans):
        raise ValueError("invalid historical page sets")
    used_writers = {int(writer(p)) for p in used}
    fresh = sorted(p for p in set(scans) - used if int(writer(p)) not in used_writers)
    return fresh, used


def history(root, read):
    """Retain even the shifted SFT sources. Read references only, never predictions."""
    prior = defaultdict(dict)
    groups, old_images = [], []
    for part, expected in zip(("train", "val"), VERIFIED, strict=True):
        lines = read(root / f"finetune/sft_{part}.ernie.jsonl").splitlines(keepends=True)
        retained = sha256()
        pages = set()
        for line in lines:
            row = json.loads(line)
            page = row["meta"]["page"]
            pages.add(page)
            path = Path(row["image_info"][0]["image_url"])
            if path.parent != Path("images/lines"):
                raise ValueError("unexpected historical image location")
            old_images.append(root / "finetune" / path)
            prior[page][integrity.line_id(page, path.name)] = row["text_info"][1]["text"]
            if page not in integrity.SHIFTED:
                retained.update(line)
        if retained.hexdigest() != expected:
            raise ValueError("verified train/validation split changed")
        groups.append(pages)

    held = integrity.held_out()
    covered = set()
    extra = set()
    for row in map(json.loads, read(root / "hwtestset/manifest.jsonl").splitlines()):
        covered.add(row["page"])
        extra.add(row["ref"])
        path = Path(row["img"])
        if path.parent.name != row["kind"] + "s" or len(path.parts) != 2:
            raise ValueError("unexpected historical test path")
        old_images.append(root / "hwtestset" / path)
    if covered != held or len(old_images) != 14988:
        raise ValueError("historical coverage changed")
    # Include all historical v2 recipe labels, one independent item at a time.
    faint = {Path(r["img"]).name: r["page"] for r in
             map(json.loads, read(root / "train/bnhtrd_faint/manifest.jsonl").splitlines())}
    for suffix in ("train_v2", "train_v2b", "train_v2c", "val_v2"):
        for r in map(json.loads, read(root / f"train/ernie/sft_{suffix}.ernie.jsonl").splitlines()):
            path = Path(r["image_info"][0]["image_url"])
            kind = r["meta"]["kind"]
            if kind in {"bnhtrd", "faint"}:
                page = faint[path.name] if kind == "faint" else path.stem.rsplit("_", 1)[0]
                if page not in prior:
                    raise ValueError("unknown page in earlier training")
            extra.add(r["text_info"][1]["text"])
    return [*groups, held], [*prior.values(), *({1: s} for s in extra)], old_images


def corpus(folder, used, fresh, read):
    """Use the active sheet, including all held pages and unselected lines."""
    pages = defaultdict(dict)
    words = {}
    writers = {int(writer(p)) for p in fresh}
    for d in sorted(folder.iterdir()):
        if not d.name.isdecimal() or not d.is_dir():
            continue
        book, = d.glob("*.xlsx")
        read(book)
        for (p, i), group in builder.load_xlsx_words(book).items():
            if writer(p).isdecimal() and int(writer(p)) in writers and d.name != writer(p):
                raise ValueError("ambiguous workbook alias")
            if writer(p) == d.name and (p in used or p in fresh):
                pages[p][i] = builder.norm(" ".join(w for _, w in group))
                if p in fresh:
                    words[p, i] = group
    if set(pages) != used | set(fresh):
        raise ValueError("missing workbook page")
    return pages, words


def rectangles(text, xml, width, height):
    boxes = [tuple(map(float, s.split()[1:])) for s in text.splitlines() if s.strip()]
    objects = ElementTree.fromstring(xml).findall("object")
    top = -1
    for box, obj in zip(boxes, objects, strict=True):
        x, y, w, h = box
        projected = ((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height)
        edges = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        left, y0, right, bottom = edges
        if not (0 <= left < right <= width and top < y0 < bottom <= height
                and all(abs(a-b) < .0025 for a, b in zip(projected, edges))):
            raise ValueError("invalid or out-of-order line rectangles")
        top = y0
        yield box, edges, obj.findtext("truncated") == "1"


def confirm_word(group, page, index, d, thumbnail, scale, edges, read):
    """Corroborate at least one independent word per line on the full resized scan."""
    import cv2
    import numpy as np

    x, y, u, v = edges
    matches = 0
    for ordinal, _ in group:
        raw = read(builder.find_word_image(d, page, index, ordinal))
        glyph = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        _, ncc, _, (a, b) = cv2.minMaxLoc(cv2.matchTemplate(thumbnail, glyph, cv2.TM_CCOEFF_NORMED))
        if (ncc >= .70 and x <= (a + glyph.shape[1]/2)/scale <= u
                and y <= (b + glyph.shape[0]/2)/scale <= v):
            matches += 1
    if not matches:
        raise ValueError("unconfirmed line")
    return matches


def extract(fresh, scans, pages, words, known, read):
    import cv2

    refs, images = [], {}
    # Original word patches have different scales, including a change within page one.
    scales = (.425, .1425, .143, .16, .145, .153, .175)
    for pos, (page, zoom) in enumerate(zip(fresh, scales, strict=True)):
        path = scans[page]
        directory, = [d for d in path.parent.iterdir() if d.name.lower() == "lines"]
        src = cv2.imread(str(path))
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        other = [cv2.imread(str(scans[p])) for p in fresh if writer(p) == writer(page) and p != page]
        boxes = rectangles(read(directory / (page + ".txt")), read(directory / (page + ".xml")),
                           src.shape[1], src.shape[0])
        labels = pages[page]
        bad = exclude(labels, known)
        if set(labels) != set(range(1, len(labels) + 1)):
            raise ValueError("line ordinals are not contiguous")
        for i, (box, edges, edge_flag) in zip(sorted(labels), boxes, strict=True):
            if pos == 0 and i == 17:
                zoom = .39
            if i == 1 or (pos == 0 and i == 17):
                thumb = cv2.resize(gray, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
            group = words[page, i]
            matched = confirm_word(group, page, i, path.parent, thumb, zoom, edges, read)
            gap = [n for n, _ in group] != list(range(1, len(group) + 1))
            name = f"{page}_{i}"
            raw = cv2.imencode(".jpg", integrity.projected(src, box))[1].tobytes()
            if pos:
                supplied = read(directory / page / (name + ".jpg"))
                if supplied != raw or any(cv2.imencode(".jpg", integrity.projected(alt, box))[1].tobytes()
                                          == raw for alt in other):
                    raise ValueError("supplied crop does not uniquely match the declared source")
            key = digest(raw)
            images[key] = raw
            refs.append(dict(id=key, line=name, ref=labels[i], folder="B" if pos else "A",
                             strict=i not in bad and not gap, ordinal_gap=gap, xml_truncated=edge_flag,
                             words=len(group), matches=matched))
    return sorted(refs, key=lambda r: r["id"]), images


def build(root):
    import cv2

    if builder.openpyxl is None:
        raise ValueError("openpyxl is required to resolve active sheets")
    cv2.setNumThreads(1)
    inventory = {}

    def read(path):
        raw = path.read_bytes()
        inventory[path.relative_to(root).as_posix()] = digest(raw)
        return raw

    folder = root / "BN-HTRd/Dataset"
    scans, others = {}, []
    for d in sorted(folder.iterdir()):
        if not d.name.isdecimal() or not d.is_dir():
            continue
        for path in d.iterdir():
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if not re.fullmatch(d.name + r"_[0-9]+", path.stem):
                others.append(path)
            elif path.stem in scans:
                raise ValueError("ambiguous scan")
            else:
                scans[path.stem] = path
    if len(scans) != 782 or len({tuple(map(int, p.split("_"))) for p in scans}) != len(scans):
        raise ValueError("unexpected scan inventory or numeric alias")

    groups, history_labels, old_images = history(root, read)
    fresh, used = fresh_pages(scans, *groups)
    if len(fresh) != 7 or len({writer(p) for p in fresh}) != 2 or writer(fresh[0]) == writer(fresh[1]):
        raise ValueError("unexpected writer folders")
    pages, words = corpus(folder, used, fresh, read)
    history_labels.extend(pages[p] for p in used)
    prior_text = {hn(builder.norm(s)) for page in history_labels for s in page.values()}
    seen, decoded = set(), set()
    for path in scans.values():
        unique_pixels(read(path), seen, decoded)
    for path in others:
        unique_pixels(read(path), seen, decoded, add=False)
    refs, images = extract(fresh, scans, pages, words, phrases(history_labels), read)
    if (len(images) != 109 or subset_hash(refs, False) != ALL or subset_hash(refs, True) != STRICT
            or any(hn(r["ref"]) in prior_text for r in refs if r["strict"])):
        raise ValueError("split changed or retained a previously seen line")
    seen, decoded = set(), set()
    for raw in images.values():
        unique_pixels(raw, seen, decoded)
    for path in old_images:
        unique_pixels(read(path), seen, decoded, add=False)
    blind = [dict(id=key, img=key + ".jpg", image_sha256=key) for key in sorted(images)]
    manifest = b"".join(pack(row) + b"\n" for row in blind)
    labels = pack(refs) + b"\n"
    audit = dict(source=digest(pack(inventory)), files=len(inventory), manifest=digest(manifest),
                 labels=digest(labels), words=sum(r["words"] for r in refs),
                 matches=sum(r["matches"] for r in refs),
                 reused=sum(hn(r["ref"]) in prior_text for r in refs))
    return images, manifest, labels, audit


def prepare(root, out):
    if out.exists():
        raise FileExistsError(out)
    images, manifest, labels, audit = build(root)
    if (audit["source"], digest(manifest), digest(labels)) != (SOURCE, MANIFEST, LABELS):
        raise ValueError("source inventory, labels or images changed")
    out.mkdir(mode=0o700)
    inputs = out / "inputs"
    inputs.mkdir(mode=0o700)
    (out / "refs.json").write_bytes(labels)
    (out / "audit.json").write_bytes(pack(audit) + b"\n")
    for key, raw in images.items():
        (inputs / (key + ".jpg")).write_bytes(raw)
    (inputs / "manifest.jsonl").write_bytes(manifest)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.out)))
