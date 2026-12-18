"""Prospective, paired numeral transfer probe. No training or inference in this module."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
import math
from pathlib import Path
import random
import re

from PIL import Image, ImageOps

import banglalekha as bl
from score_ocr_lines import bench, comparison_settings, load_run

MODES = ("normal", "faint", "small")
PARENTS = ("base", "v1")
ADAPTED = ("base-full", "base-fields", "v1-full", "v1-fields")
ARMS = (*PARENTS, *ADAPTED)
PINS = Path(__file__).with_name("banglalekha_transfer_pins.json")
SELECTED_SHA = "8dcc1b4299bc8f6268f524a8f69f6f01b1047891ac5740774152b3164e530692"
MANIFEST_SHA = "779ea80dcdf9b585ecd8887ce7c54d6b4214a5f3eecd7b1b4fd8d173cb347036"
LABEL_SHA = "74e62d9bc78458f3725c0e1ff9f3d5c054c599bc28c33b9362256bf0c9794704"


def targets():
    """Use new four-digit sequences and 25 occurrences per digit per position."""
    rng = random.Random(20261217)
    singles = [bl.DIGITS[d] for _ in range(25) for d in rng.sample(range(10), 10)]
    # The old generator is public and deterministic. No previous images or readings.
    reserved = set(bl.targets()[400:])
    offsets = [p for p in permutations(range(1, 10), 3)
               if "".join(bl.DIGITS[i] for i in (0, *p)) not in reserved]
    lines = ["".join(bl.DIGITS[(start + d) % 10] for d in (0, *shift))
             for shift in rng.sample(offsets, 25) for start in rng.sample(range(10), 10)]
    if len(set(lines)) != 250 or reserved.intersection(lines):
        raise ValueError("repeated composite target")
    return singles + lines


def layout():
    """Match eight-image batch neighbors across conditions for the first 496 forms."""
    rng = random.Random(20261218)
    blocks = [[(i, mode) for i in range(start, start + 8)]
              for start in range(0, 496, 8) for mode in MODES]
    rng.shuffle(blocks)
    # Four remaining composites produce a full and a partial batch. Rotate which
    # condition goes last so all three appear in that final four-image batch.
    return [item for block in blocks for item in block] + [
        (i, MODES[(i + rotation) % 3]) for rotation in range(3) for i in range(496, 500)]


def select(forms):
    chosen = forms[800:1300]
    stamps = b"".join(group[k][0] for group in chosen for k in range(51, 61))
    if len(chosen) != 500 or sha256(stamps).hexdigest() != SELECTED_SHA:
        raise ValueError("unexpected form selection")
    return chosen


def png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def variants(group, ref):
    normal = bl.render(group, ref)
    with Image.open(BytesIO(normal)) as image:
        faint = image.point([255 - ((255 - v) * 48 + 127) // 255 for v in range(256)])
        small = Image.new("L", image.size, 255)
    for i, digit in enumerate(ref):
        expected, _, path = group[51 + bl.DIGITS.index(digit)]
        raw = path.read_bytes()
        if bl.digest(raw) != expected:
            raise ValueError("modified source image")
        with Image.open(BytesIO(raw)) as src:
            half = ImageOps.contain(ImageOps.invert(src), (32, 32), Image.Resampling.LANCZOS)
        small.paste(half, (48 + 72*i - half.width//2, 48 - half.height//2))
    return dict(normal=normal, faint=png(faint), small=png(small))


def bind(rows):
    refs = targets()
    labels = [(i, mode, refs[i], row["id"]) for (i, mode), row in zip(layout(), rows, strict=True)]
    if sha256(json.dumps(labels).encode()).hexdigest() != LABEL_SHA:
        raise ValueError("labels or image pairing changed")
    return labels


def prepare(images, out):
    selected = select(bl.inventory(images))
    groups = [variants(g, text) for g, text in zip(selected, targets(), strict=True)]
    out.mkdir(mode=0o700)
    records = []
    for i, mode in layout():
        raw = groups[i][mode]
        key = sha256(raw).hexdigest()
        with (out / (key + ".png")).open("xb") as stream:
            stream.write(raw)
        records.append(dict(id=key, img=key + ".png", image_sha256=key))
    payload = "".join(json.dumps(r) + "\n" for r in records).encode()
    if sha256(payload).hexdigest() != MANIFEST_SHA:
        raise ValueError("anonymous inputs changed")
    bind(records)
    (out / "manifest.jsonl").write_bytes(payload)
    print(len(records), MANIFEST_SHA)


def inputs(folder):
    if sha256((folder / "manifest.jsonl").read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("unexpected prospective manifest")
    rows = bench.load_records(folder)
    expected = {"manifest.jsonl"} | {r["img"] for r in rows}
    if len(rows) != 1500 or len(expected) != 1501 or {p.name for p in folder.iterdir()} != expected:
        raise ValueError("incomplete or extra inputs")
    return rows, bind(rows)


# Both parents use these exact splits, including the 3,044 retained BPS lines.
BPS = "09ad1cfb2e410a363125c771d524f98ff05973b0e451896f860e3a85e19071e1"
BPS_DEV = "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff"
BN = "4187f02ad4109b586652f641eb7ce6301119130cf17c7138ab28b65c02b97619"
BN_DEV = "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521"
PAPER = "34cdc30fec99bed04f968ef9106d1b2196950ef09fbcc6b390032a8d6d2a1106"
FIELDS = "4fed1d934f7932f5045d57dd2cdad2431955d0d732f20bf076bfb57e2b341542"
PAPER_DEV = "7228779cdeefbbb2dbdeba92b04e4fcb340bb66dd1259b1dcab578d1dfbfb2b3"
RUNTIME = dict(gpu="NVIDIA L40S", torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1")


def validate_pins(pins):
    if (not isinstance(pins, dict) or set(pins) != set(ADAPTED)
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in pins.values())
            or len(set(pins.values())) != len(ADAPTED)):
        raise ValueError("four distinct final adapter digests must be locked before inference")
    return pins


def training_scripts(fields):
    return {
        "adapter.py": "ecbb8a5b49bf1d3e00d69c3981740cc285c2b6eadaa4660770f243cf4d7c496b",
        "train.py": ("a74bcf5e4ca090f0ce6074578cdb9a52417b73636b5562fcac4967e2a34450ad" if fields else
                     "cf41059effa14d9a5f2a3dde94c7dc4e1674748d12c43afbe826879aeb9c0330"),
        "bench_ocr.py": "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7",
    }


def check_training(tag, report, checksum):
    """Bind the independent sha256sum to the requested parent, recipe and final epoch."""
    parent, intervention = tag.split("-")
    model = bench.MODELS[parent]
    fields = intervention == "fields"
    expected = dict(RUNTIME, repository=model.repo, base_revision=model.revision, seed=1217,
                    batch=8, epochs=2, rank=16, lr=0.0002, examples=15492, steps=3874,
                    trainable=2506752, scripts=training_scripts(fields), adapter_sha256=checksum, sources=[
                        ["bps", "train", BPS, "dev", BPS_DEV],
                        ["bn", "rehearsal/train", BN, "rehearsal/val", BN_DEV],
                        ["paper", "paper/train", FIELDS if fields else PAPER, "paper/dev", PAPER_DEV]])
    if (tag not in ADAPTED or "vision_tail" in report
            or any(report.get(k) != v for k, v in expected.items())):
        raise ValueError(f"wrong checkpoint, parent, inputs or training recipe for {tag}")
    metrics = report["metrics"]
    if len(metrics) != 2:
        raise ValueError("expected two completed epochs")
    for i, metric in enumerate(metrics, 1):
        if (metric["epoch"] != i or metric["paper_targets"] != (256 if fields else 512)
                or metric["targets"] <= 0 or set(metric["dev_nll"]) != {"bps", "bn", "paper"}
                or not all(math.isfinite(x) for x in [metric["train_nll"], *metric["dev_nll"].values()])):
            raise ValueError("incomplete training or incorrect blank supervision")


def proposed_pins(evidence, require_lock=False):
    pins = validate_pins({tag: checksum for tag, (_, checksum) in evidence.items()})
    for tag, (report, checksum) in evidence.items():
        check_training(tag, json.loads(Path(report).read_text()), checksum)
    if require_lock and pins != validate_pins(json.loads(PINS.read_text())):
        raise ValueError("adapter checksums disagree with the locked digests")
    return pins


def check_arm(tag, summary, pins):
    model = bench.MODELS[tag.split("-")[0]]
    expected = dict(RUNTIME, repo=model.repo, revision=model.revision, batch_size=8,
                    text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24],
                    adapter_sha256=pins.get(tag))
    if (tag not in ARMS or ("adapter_sha256" in summary) != (tag in ADAPTED)
            or not summary.get("gpu_uuid") or any(summary.get(k) != v for k, v in expected.items())):
        raise ValueError(f"unexpected model, adapter or settings for {tag}")


def measure(ref, row):
    counts = bl.measure(ref, row)
    mapped = row["hyp"].translate(bl.ASCII_TO_BN)
    leading = len(ref) == 4 and ref.startswith("০")
    # Count the exact deletion separately from other numeric changes and omissions.
    counts["leading_zero"] = int(leading)
    counts["zero_exact"] = int(leading and counts["exact"])
    counts["zero_equivalent"] = int(leading and counts["equivalent"])
    counts["zero_dropped"] = int(leading and mapped == ref[1:])
    counts["value_error"] = 1 - counts["equivalent"]
    counts["script_only"] = counts["equivalent"] - counts["exact"]
    return counts


def changes(control, candidate):
    result = {field: bl.paired(control, candidate, field) for field in ("exact", "equivalent")}
    for key in ("value_error", "wrong_digits", "zero_dropped", "empty", "truncated"):
        delta = [b[key] - a[key] for a, b in zip(control, candidate, strict=True)]
        result[key] = dict(appeared=delta.count(1), resolved=delta.count(-1))
    return result


def group(labels, rows):
    """Use form index as the pairing key, independently of the anonymous GPU order."""
    by_form = {}
    for (index, mode, ref, key), row in zip(labels, rows, strict=True):
        if row["id"] != key or mode not in MODES or (index, mode) in by_form:
            raise ValueError("unexpected, unpaired or duplicate observation")
        by_form[index, mode] = measure(ref, row)
    return {length: {mode: [by_form[i, mode] for i in ids] for mode in MODES}
            for length, ids in ((1, range(250)), (4, range(250, 500)))}


def summary(values):
    result = {}
    for length, views in values.items():
        block = {}
        for mode, observations in views.items():
            counts = Counter()
            for row in observations:
                counts.update(row)
            totals = dict(counts)
            if mode != "normal":
                paired = changes(views["normal"], observations)
                for field in ("empty", "wrong_digits", "malformed", "script_only", "truncated"):
                    paired["normal_exact_to_" + field] = sum(
                        a["exact"] * b[field] for a, b in zip(views["normal"], observations, strict=True))
                totals["vs_normal"] = paired
            block[mode] = totals
        result[length] = block
    return result


def compare(folder, runs):
    pins = validate_pins(json.loads(PINS.read_text()))
    if set(runs) != set(ARMS):
        raise ValueError("all six arms required")
    manifest, labels = inputs(folder)
    settings, observations, reports = None, {}, {}
    for tag in ARMS:
        meta, rows = load_run(runs[tag], manifest, allow_adapter=True, adapter_parents=PARENTS)
        check_arm(tag, meta, pins)
        current = comparison_settings(meta, False), meta["gpu_uuid"]
        if settings is not None and current != settings:
            raise ValueError("different device or generation settings")
        settings = current
        observations[tag] = group(labels, rows)
        timings = {k: meta[k] for k in ("seconds", "images_per_second", "batch_p95_seconds",
                                        "peak_allocated_mib", "peak_reserved_mib")}
        reports[tag] = dict(parent=meta["revision"], adapter=pins.get(tag), runtime=timings,
                            results=summary(observations[tag]))
    pairs = {}
    for parent in PARENTS:
        full, fields = parent + "-full", parent + "-fields"
        for control, candidate in ((full, fields), (parent, full), (parent, fields)):
            pairs[candidate + "_vs_" + control] = {
                length: {mode: changes(observations[control][length][mode], observations[candidate][length][mode])
                         for mode in MODES} for length in (1, 4)}
    return dict(manifest=MANIFEST_SHA, arms=reports, paired=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("prepare")
    stage.add_argument("images", type=Path)
    stage.add_argument("output", type=Path)
    check = commands.add_parser("check-input")
    check.add_argument("source", type=Path)
    lock = commands.add_parser("check-adapters", help="print proposed pins from private reports and sha256sum")
    lock.add_argument("--require-lock", action="store_true", help="verify the committed checkpoint pins")
    for tag in ADAPTED:
        lock.add_argument("--" + tag, dest=tag, nargs=2, required=True, metavar=("TRAINING_JSON", "SHA256"))
    score = commands.add_parser("compare")
    score.add_argument("source", type=Path)
    for tag in ARMS:
        score.add_argument("--" + tag, dest=tag, required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.images, args.output)
    elif args.command == "check-input":
        rows, _ = inputs(args.source)
        print(len(rows), MANIFEST_SHA, LABEL_SHA)
    elif args.command == "check-adapters":
        evidence = {tag: getattr(args, tag) for tag in ADAPTED}
        print(json.dumps(proposed_pins(evidence, args.require_lock), indent=2))
    else:
        print(json.dumps(compare(args.source, {tag: getattr(args, tag) for tag in ARMS}), indent=2))


if __name__ == "__main__":
    main()
