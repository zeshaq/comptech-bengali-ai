"""Reproduce the guarded BPS training JPEGs and verify one fixed mark-removal variant.

The approved component IDs and per-row random advances stay in two private
ledgers. No excluded source images or evaluation labels are needed.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import sys

from prepare import ROOT, digest, records
import bps_integrity as bps

REVIEW = "092d1d3593b3fcf3462b113b4861798a9123276aff3899c7ddb6027a5be93e27"
CONTROL = "396bcfd45bc8101eda925609769aad997456b56703550d538ea81aaa9917b5fc"
SOURCES = "7901de43b08d8f9a9cd2b95b911119bbbebcf2e87d9a181c0521145f1d06a084"
TREATMENT = "c93d1783ccad64d82fcc65d4a92e48edfec12d9e8cb85fbf5075f557e0ec6aae"
BUILDER = "24f84a4a5f06316812ee315567c3d5aa741ae033c420a4b68bb36ad354c876f5"
AUDIT = "7451857de0562b8d4d5fa5d700c120aed5bd503b78550d68143bde2d6bb82853"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def renderer():
    source = ROOT / "finetune/v2/build_bps_lines.py"
    require(digest(source) == BUILDER and digest(Path(bps.__file__)) == AUDIT, "changed BPS recipe")
    sys.path.insert(0, str(source.parent))
    import build_bps_lines as builder
    require(Path(builder.__file__).resolve() == source.resolve(), "wrong BPS renderer")
    builder.cv2.setNumThreads(1)
    return builder


def approvals(review, control, sheets):
    require(digest(review) == REVIEW and digest(control) == CONTROL, "unrecognized private ledger")
    evidence = json.loads(review.read_bytes())
    require(evidence["control_replay_sha256"] == CONTROL and evidence["train_manifest_sha256"] == bps.TRAIN_SHA
            and evidence["treatment_manifest_sha256_if_generated"] == TREATMENT, "incompatible review")
    changes = {}
    for row in evidence["decisions"]:
        key = row["sheet"], row["source_class"]
        hashes = set(row["sha256_u8_binary"])
        require(key not in changes and key[0] in sheets and 50 <= key[1] < 60
                and row["decision"] == ("remove_components" if hashes else "hold")
                and len(hashes) == len(row["sha256_u8_binary"]), "inconsistent training decision")
        changes[key] = hashes
    require(len(changes) == 14 and sum(map(bool, changes.values())) == 12
            and sum(map(len, changes.values())) == 13, "unexpected component selection")
    return changes, evidence["source_credit"]


def inventory(root, sheets):
    """Filter by approved training sheet before checking any file in the mixed publisher pools."""
    require(len(sheets) == 281 and not sheets & bps.SHEETS
            and all(w % 5 and w % 10 != 1 for w in sheets), "expected approved training sheets")
    files, signature = defaultdict(dict), []
    for pool in ("train", "validation", "test"):
        for cls in range(60):
            folder = root / pool / f"{cls:02d}"
            require(not any(p.is_symlink() for p in (root, folder.parent, folder)), "unexpected directory link")
            for name in sorted(os.listdir(folder)):
                match = re.match(r"img([0-9]+)", name)
                if not match or int(match[1]) not in sheets:
                    continue
                path, sheet = folder / name, int(match[1])
                require(not path.is_symlink() and path.is_file(), "unexpected training file")
                sha = digest(path)
                paths = files[sheet].setdefault(cls, [])
                require(not paths or (len(paths) == 1 and digest(paths[0]) == sha), "ambiguous training glyph")
                paths.append(path)
                signature.append(f"{sha}  {path.relative_to(root).as_posix()}\n")
    require(set(files) == sheets and sha256("".join(sorted(signature)).encode()).hexdigest() == SOURCES,
            "changed approved BPS inventory")
    return files


def erase(alpha, approved):
    """Zero only reviewed 8-connected components, with no recrop or relabelling."""
    import cv2
    import numpy as np

    require(alpha.ndim == 2 and np.isfinite(alpha).all() and 0 <= alpha.min() <= alpha.max() <= 1,
            "invalid input opacity")
    count, index = cv2.connectedComponents((alpha > 0).astype(np.uint8), connectivity=8)
    found = set()
    result = alpha.copy()
    for i in range(1, count):
        component = index == i
        code = sha256(component.astype(np.uint8).tobytes()).hexdigest()
        if code in approved:
            found.add(code)
            result[component] = 0
    require(approved and found == approved and result.any(), "unknown component or empty result")
    return result


def tokens(builder, rng, row, entry, rank, files, get):
    """Skip omitted draws as opaque 32-bit advances. Check the next retained row exactly."""
    for _ in range(entry["advance_32bit"]):
        rng.getrandbits(32)
    sheet = int(row["writer"])
    require(rng.getrandbits(len(rank).bit_length()) == rank[sheet], "wrong selected sheet")
    if entry["first_sheet"]:
        for aliases in files[sheet].values():
            rng.choice(aliases)  # All copies at a given key are byte-identical.
    mode = rng.random()
    kinds = (["num"] * rng.randint(1, 4) if mode < .45 else
             [rng.choice(["num", "let", "let"]) for _ in range(rng.randint(2, 6))])
    drawn = [builder.token(rng, kind) for kind in kinds]
    visible = [[c for c in token if get(sheet, c) is not None] for token in drawn]
    kept = [token for token in visible if token]
    require(sha256(repr(rng.getstate()).encode()).hexdigest() == entry["pre_render_sha256"]
            and kept == [list(bps.classes(t)) for t in row["ref"].split(" ")]
            and builder.text(kept) == row["ref"], "random draw or complete target changed")
    return kept


def placement(state, glyphs, words):
    """Recover each original destination rectangle before the optional 3×3 blur."""
    rng = random.Random()
    rng.setstate(state)
    xh = rng.randint(34, 58)
    gap, space = rng.uniform(.05, .2) * xh, rng.uniform(.6, 1.2) * xh
    height = int(xh * 1.9) + 20
    x = 20.
    boxes = []
    for token in words:
        for i, cls in enumerate(token):
            h, w = glyphs[cls].shape
            scale = xh * rng.uniform(.85, 1.15) / h
            if cls in (47, 48):
                scale *= .7
            h, w = max(2, int(h * scale)), max(2, int(w * scale))
            x += gap if i else space if boxes else 0
            y = max(0, min(height - h, int((height - h) / 2 + rng.randint(-4, 4))))
            boxes.append((cls, int(x), y, int(x) + w, y + h))
            x += w
    return boxes


def render_pair(builder, rng, masks, changes, words):
    """Use identical random draws. Bound every difference before lossy compression."""
    import numpy as np

    edited = dict(masks)
    for cls, hashes in changes.items():
        edited[cls] = erase(masks[cls], hashes)
    state = rng.getstate()
    boxes = placement(state, masks, words)
    require(boxes == placement(state, edited, words), "glyph placement changed")
    control = builder.render(rng, masks, words)
    other = random.Random()
    other.setstate(state)
    treatment = builder.render(other, edited, words)
    require(rng.getstate() == other.getstate() and control.shape == treatment.shape,
            "canvas or random stream changed")
    changed = control != treatment
    for cls, x, y, u, v in boxes:
        if cls in changes:
            require(changed[y:v, x:u].any(), "invisible component removal")
            changed[y - 1:v + 1, x - 1:u + 1] = False
    require(not changed.any() and (treatment >= control).all(), "unexpected change outside the approved marks")
    quality = rng.randint(70, 95)

    def jpeg(image):
        ok, data = builder.cv2.imencode(".jpg", image, [builder.cv2.IMWRITE_JPEG_QUALITY, quality])
        require(ok, "failed JPEG encoding")
        return data.tobytes()

    return jpeg(control), jpeg(treatment), control.shape, quality


def generate(training, raw, review, control):
    builder = renderer()
    manifest = training / "manifest.jsonl"
    require(digest(manifest) == bps.TRAIN_SHA, "wrong BPS training manifest")
    rows = list(records(manifest))
    sheets = {int(row["writer"]) for row in rows}
    changes, credit = approvals(review, control, sheets)
    files = inventory(raw, sheets)
    # The old renderer drew ranks before exclusions. Only integer ranks are
    # reconstructed for skipped groups. No excluded JPEG or label is read.
    order = sorted(sheets | bps.SHEETS | set(range(1, max(sheets) + 1, 10)))
    rank = {sheet: i for i, sheet in enumerate(order)}

    @lru_cache(maxsize=8192)
    def get(sheet, cls):
        aliases = files[sheet].get(cls)
        return builder.glyph(str(aliases[0])) if aliases else None

    rng = random.Random(12)
    counts = Counter()
    images, output, seen = {}, [], set()
    previous = -1
    for i, (row, entry) in enumerate(zip(rows, records(control), strict=True)):
        sheet = int(row["writer"])
        number = int(row["id"].split("_")[-1])
        require(i == entry["index"] and sheet == entry["writer"]
                and number - previous - 1 == entry["skip_indices"]
                and row["image_sha256"] == entry["image_sha256"]
                and sha256(row["ref"].encode()).hexdigest() == entry["ref_sha256"], "misaligned control")
        previous = number
        words = tokens(builder, rng, row, entry, rank, files, get)
        classes = Counter(c for word in words for c in word)
        flagged = {c: changes[sheet, c] for c in classes if (sheet, c) in changes}
        selected = {c: hashes for c, hashes in flagged.items() if hashes}
        masks = {c: get(sheet, c) for c in classes}
        original, paired, shape, quality = render_pair(builder, rng, masks, selected, words)
        name = row["img"]
        path = training / name
        require(path.parent == training and not path.is_symlink() and name == row["id"] + ".jpg"
                and original == path.read_bytes() and sha256(original).hexdigest() == row["image_sha256"]
                and shape == (entry["height"], entry["width"]) and quality == entry["q"],
                "control replay mismatch")
        sha = sha256(paired).hexdigest()
        require((paired != original) == bool(selected) and name not in images and sha not in seen,
                "unexpected treatment or duplicate composite")
        seen.add(sha)
        images[name] = paired
        output.append(json.dumps(dict(row, image_sha256=sha), ensure_ascii=False) + "\n")
        counts.update(verified_controls=1, total_positions=classes.total(),
                      all_flags_positions=sum(classes[c] for c in flagged), all_flags_lines=int(bool(flagged)),
                      selected_positions=sum(classes[c] for c in selected), selected_lines=int(bool(selected)),
                      changed_composites=int(paired != original), identical_composites=int(paired == original))
    get.cache_clear()
    result = "".join(output).encode()
    counts["extra_components"] = sum(map(len, changes.values()))
    require(len(images) == 3044 and counts == json.loads(review.read_bytes())["stats"]
            and sha256(result).hexdigest() == TREATMENT, "treatment inventory changed")
    report = dict(credit=credit, training=bps.TRAIN_SHA, sources=SOURCES, review=REVIEW, control=CONTROL,
                  generator=digest(Path(__file__)), renderer=BUILDER, manifest=TREATMENT, counts=counts)
    return report, result, images


def prepare(training, raw, review, control, stage=None):
    """Keep candidate bytes in memory until both full inventories have passed."""
    if stage is not None:
        require(not stage.exists() and not stage.is_symlink()
                and not any((p / ".git").exists() for p in stage.resolve().parents),
                "use a fresh private directory outside Git")
    report, data, images = generate(training, raw, review, control)
    if stage is not None:
        stage.mkdir(mode=0o700)
        for name, image in images.items():
            (stage / name).write_bytes(image)
        (stage / "manifest.jsonl").write_bytes(data)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("training", "raw", "review", "control"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--stage", type=Path, help="new training folder only after all checks pass")
    print(json.dumps(prepare(**vars(parser.parse_args())), sort_keys=True))
