"""Anonymous evaluation-only numeral probe from BanglaLekha-Isolated v2 (CC BY 4.0)."""
import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import itertools
import json
from pathlib import Path
import random
import re

from PIL import Image, ImageOps

from gcer import levenshtein_ops
from score_ocr_lines import bench, load_run, read_rows

# Biswas et al., Table 1 and Fig. 2 in https://arxiv.org/pdf/1703.10661 .
# The basic letters occupy slots 1–50. Read the ten numeral slots left to right.
DIGITS = "০১২৩৪৫৬৭৮৯"
ASCII_TO_BN = str.maketrans("0123456789", DIGITS)
SOURCE = "673727ced303058326b15a665fc6628556f1e1884830cfa35500a56b737dff12"
MANIFEST = "461ce1ba48f4993023459f38eed22dd59d52f6e021bd297f653792ef32ea9822"
MODELS = {
    "v1": ("v1", None),
    "specialist": ("v1", "a2e9199935ee463bbeadb084bd718d7f6227b07c34eacfcd154963bd8bf9e6f1"),
    "mixed": ("v1", "c648c5525084582c645699b1a35b480d207bc95581308049bc17aee355071ab1"),
    "base": ("base", None),
}


def digest(data):
    return hashlib.sha256(data).digest()


def inventory(images):
    """Group only numeral files. Never export the form prefix, which embeds demographics."""
    forms = defaultdict(dict)
    counts = Counter()
    for cls in range(51, 61):
        directory = images / str(cls)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("invalid class directory")
        for path in directory.iterdir():
            match = re.fullmatch(r"([0-9_]+)_" + str(cls) + r"\.png", path.name)
            if not match or path.is_symlink() or not path.is_file():
                raise ValueError("unexpected sample or class mismatch")
            data = path.read_bytes()
            with Image.open(BytesIO(data)) as image:
                if image.format != "PNG" or image.mode != "L" or image.getextrema() != (0, 255):
                    raise ValueError("invalid source PNG")
                pixels = digest(str(image.size).encode() + image.tobytes())
            counts[pixels] += 1
            forms[match[1]][cls] = (digest(data), pixels, path)
    # Rank by image contents, independent of either directory order or names.
    fingerprints, eligible = [], {}
    for group in forms.values():
        key = digest(b"".join(bytes([k]) + v[0] for k, v in sorted(group.items())))
        fingerprints.append(key)
        if len(group) == 10 and all(counts[v[1]] == 1 for v in group.values()):
            eligible[key] = group
    if digest(b"".join(sorted(fingerprints))).hex() != SOURCE or len(eligible) != 1875:
        raise ValueError("unexpected BanglaLekha numeral inventory")
    return [eligible[k] for k in sorted(eligible)]


def targets():
    """400 singles and 400 distinct composites. Every digit occurs 40 times per position."""
    rng = random.Random(1217)
    singles = [DIGITS[d] for _ in range(40) for d in rng.sample(range(10), 10)]
    # Distinct offsets ensure each line uses four different glyphs of one form.
    offsets = rng.sample(list(itertools.permutations(range(1, 10), 3)), 40)
    lines = ["".join(DIGITS[(first + n) % 10] for n in (0, *shift))
             for shift in offsets for first in rng.sample(range(10), 10)]
    return singles + lines


def render(group, text):
    canvas = Image.new("L", (24 + 72 * len(text), 96), 255)
    for i, char in enumerate(text):
        sha, _, path = group[51 + DIGITS.index(char)]
        data = path.read_bytes()
        if digest(data) != sha:
            raise ValueError("source changed after validation")
        with Image.open(BytesIO(data)) as src:
            digit = ImageOps.contain(ImageOps.invert(src), (64, 64), Image.Resampling.LANCZOS)
        canvas.paste(digit, (48 + 72 * i - digit.width // 2, 48 - digit.height // 2))
    png = BytesIO()
    canvas.save(png, format="PNG")
    return png.getvalue()


def prepare(images, out):
    forms = inventory(images)
    labels = targets()
    out.mkdir(mode=0o700)
    records = []
    for i, (group, text) in enumerate(zip(forms[:len(labels)], labels, strict=True)):
        data = render(group, text)
        key = digest(data).hex()
        name = key + ".png"
        with (out / name).open("xb") as stream:
            stream.write(data)
        records.append(dict(id=f"n{i:04d}", img=name, image_sha256=key))
    payload = "".join(json.dumps(r) + "\n" for r in records).encode()
    if digest(payload).hex() != MANIFEST:
        raise ValueError("rendered manifest mismatch")
    (out / "manifest.jsonl").write_bytes(payload)
    print(len(records), digest(payload).hex())


def measure(ref, row):
    text = row["hyp"]
    mapped = text.translate(ASCII_TO_BN)
    numeric = bool(re.fullmatch("[০-৯]+", mapped))
    return Counter(n=1, raw_exact=int(row["raw_hyp"] == ref), exact=int(text == ref),
                   equivalent=int(mapped == ref), wrong_digits=int(numeric and mapped != ref),
                   malformed=int(bool(text) and not numeric), empty=int(not text),
                   truncated=int(row["truncated"]), characters=len(ref),
                   edits=levenshtein_ops(ref, text)[0],
                   leading_zero=int(ref.startswith("০")), zero_exact=int(ref.startswith("০") and text == ref),
                   zero_equivalent=int(ref.startswith("০") and mapped == ref))


def paired(control, candidate, field):
    """One form per item. Resample paired outcomes within one length group."""
    changes = [b[field] - a[field] for a, b in zip(control, candidate, strict=True)]
    rng = random.Random(1217)
    draws = sorted(100 * sum(rng.choices(changes, k=len(changes))) / len(changes) for _ in range(2000))
    return dict(gains=changes.count(1), losses=changes.count(-1),
                delta_pp=100 * sum(changes) / len(changes), interval95_pp=[draws[50], draws[1949]])


def check_model(tag, summary):
    model, adapter = MODELS[tag]
    snapshot = bench.MODELS[model]
    pins = dict(repo=snapshot.repo, revision=snapshot.revision, adapter_sha256=adapter, batch_size=8,
                torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1", mrope_section=[16, 24, 24],
                vision_attention="sdpa", text_attention="sdpa", gpu="NVIDIA L40S")
    if any(summary.get(k) != v for k, v in pins.items()) or not summary.get("gpu_uuid"):
        raise ValueError(f"unexpected model, adapter or runtime for {tag}")


def compare(source, runs):
    path = source / "manifest.jsonl"
    if digest(path.read_bytes()).hex() != MANIFEST:
        raise ValueError("unexpected numeral probe")
    manifest = read_rows(path)
    if set(runs) != set(MODELS):
        raise ValueError("expected all four pinned models")
    results, control, device = {}, {}, None
    labels = targets()
    for tag in MODELS:
        summary, rows = load_run(runs[tag], manifest, allow_adapter=True)
        check_model(tag, summary)
        if device is not None and device != summary["gpu_uuid"]:
            raise ValueError("device changed")
        device = summary["gpu_uuid"]
        item = {k: summary[k] for k in ("seconds", "images_per_second", "batch_p95_seconds",
                                        "peak_allocated_mib", "peak_reserved_mib")}
        for length in (1, 4):
            pairs = [(ref, measure(ref, row)) for ref, row in zip(labels, rows, strict=True)
                     if len(ref) == length]
            counts, metrics = Counter(), []
            for _, metric in pairs:
                counts.update(metric)
                metrics.append(metric)
            group = dict(counts)
            if length == 1:
                group["exact_per_digit"] = [sum(m["exact"] for ref, m in pairs if ref == d) for d in DIGITS]
            if tag == "v1":
                control[length] = metrics
            else:
                for field in ("exact", "equivalent"):
                    group[field + "_vs_v1"] = paired(control[length], metrics, field)
            item[str(length)] = group
        results[tag] = item
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render_cmd = commands.add_parser("prepare")
    render_cmd.add_argument("images", type=Path)
    render_cmd.add_argument("output", type=Path)
    compare_cmd = commands.add_parser("compare")
    compare_cmd.add_argument("source", type=Path)
    for tag in MODELS:
        compare_cmd.add_argument("--" + tag, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.images, args.output)
    else:
        print(json.dumps(compare(args.source, {tag: getattr(args, tag) for tag in MODELS}), indent=2))


if __name__ == "__main__":
    main()
