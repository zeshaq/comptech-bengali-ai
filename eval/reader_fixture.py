"""Prepare one invented Reader image and export a singleton OCR replay, both outside Git."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess

from reader_gateway import IMAGE, READER, check, validate_replay

MANIFEST = dict(id="reader", img="fixture.png", image_sha256=IMAGE)
STRIPPED = "511bfd4720fd01fac3f1f833b71eb8cb724126ebb30d2692e9a1568e8eb9c6d5"  # f8c3cd8
UNTRIMMED = "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7"  # 5ea3074

# The benchmark appends adapter provenance to the normal summary after inference.
STOCK_FIELDS = frozenset("""
    timestamp script_sha256 input_sha256 repo revision seed torch cuda transformers gpu gpu_uuid
    dtype prompt text_attention vision_attention mrope_section decode batch_size load_seconds
    warmup n tokens seconds generate_seconds images_per_second tokens_per_second batches
    batch_p50_seconds batch_p95_seconds empty truncated peak_allocated_mib peak_reserved_mib
""".split())


def prepare(reader, output):
    raw = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", reader, "show", READER + ":tests/fixtures/request.json"],
        env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0"))
    image = base64.b64decode(json.loads(raw)["image_base64"], validate=True)
    check(hashlib.sha256(image).hexdigest() == IMAGE, "Unexpected Reader fixture")
    output.mkdir(mode=0o700)
    (output / MANIFEST["img"]).write_bytes(image)
    (output / "manifest.jsonl").write_text(json.dumps(MANIFEST) + "\n")


def single_object(path):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "Repeated JSON field")
        return obj

    with path.open("rb") as source:
        data = source.read(262145)
    check(len(data) <= 262144, "Expected one fixture")
    result = json.loads(data, object_pairs_hook=unique)
    check(type(result) is dict, "Expected JSON object")
    return result


def singleton(run, original=None):
    summary = single_object(run / "summary.json")
    row = single_object(run / "predictions.jsonl")
    batch = single_object(run / "batches.jsonl")
    check(summary.keys() <= STOCK_FIELDS, "Adapter or unreviewed run metadata. Only stock weights may be replayed.")
    script = summary["script_sha256"]
    expected = hashlib.sha256(json.dumps([MANIFEST], sort_keys=True).encode()).hexdigest()
    check(script in (UNTRIMMED, STRIPPED) and summary["input_sha256"] == expected
          and MANIFEST.items() <= row.items(), "Benchmark script or input mismatch")
    check(all(type(n) is int and n == 1 for n in (summary["batch_size"], summary["batches"], summary["n"], batch["n"]))
          and summary["truncated"] == 0 and row["truncated"] is False
          and summary["tokens"] == batch["tokens"] == row["tokens"] > 0, "Expected completed batch of one")
    decode = dict(do_sample=False, max_new_tokens=256, use_cache=True)
    check(summary["prompt"] == "OCR:" and json.dumps(summary["decode"], sort_keys=True) == json.dumps(decode, sort_keys=True)
          and summary["dtype"] == "torch.bfloat16" and summary["seed"] == 42
          and summary["text_attention"] == summary["vision_attention"] == "sdpa"
          and summary["mrope_section"] == [16, 24, 24]
          and summary["repo"] == row["engine"] and summary["revision"] == row["revision"],
          "Unexpected generation or model")
    width = batch["padded_input_width"]
    if script == UNTRIMMED:
        check(row["prompt_tokens"] == width and row["raw_hyp"].strip() == row["hyp"], "Token or text mismatch")
        text = row["raw_hyp"]
    else:
        check(original is not None, "The older runner trims text. Compare with an untrimmed replay first.")
        text = row["hyp"]
    item = validate_replay(dict(model=row["engine"], revision=row["revision"], image_sha256=IMAGE, text=text,
                                prompt_tokens=width, completion_tokens=row["tokens"]))
    if original is not None:
        check(item == validate_replay(single_object(original)), "Replay changed")
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("output", type=Path)
    make.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
    save = commands.add_parser("export")
    save.add_argument("run", type=Path)
    save.add_argument("output", type=Path)
    save.add_argument("--compare", type=Path, help="An independent, untrimmed replay from the same run settings")
    args = parser.parse_args()
    check(not any((p / ".git").exists() for p in args.output.resolve().parents), "Choose a path outside Git")
    if args.action == "prepare":
        prepare(args.reader, args.output)
    else:
        item = singleton(args.run, args.compare)
        with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as target:
            print(json.dumps(item), file=target)


if __name__ == "__main__":
    main()
