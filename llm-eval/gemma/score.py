"""Dependency-free, fail-closed receipt scorer and separate lexical diagnostics."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from cases import FIELDS, SPLITS
from inference import ENGINES, EOS, SCHEMA, SEED
from snapshot import CHECKPOINTS

SCORER = "receipts-1"
# SHA-256 of the complete lists of input IDs from the pinned Gemma tokenizer
# and chat template, thinking disabled. Both snapshots ship identical files.
INPUTS = {
    "smoke": "6fd346fdc3aadf4d5a1acb80943c8901a0271d5e4d428d5c79b06f2d76bc59a9",
    "dev": "425c32c73d43c33d16ca4a4bbd150e8198d7b82cbe7682f23c635daf7060189b",
    "date-dev": "fdf14c3ee4282572979450510a0c140d185d13bf29ecdef21f6bae310f027426",
    "role-dev": "b2c60dc0050f8203ba27a7f77f18c015795cf139685d5da785538a0cafc8edbd",
    "load": "69907d11849cc75045636ffc544610a42304fc2a3d8294c51bcbd0789bc4eea1",
    "receipts": "db41f005b7f1040e646f383296d417e1b314391dbc46696c5bd67e798f52362b",
    "role-test": "c5b73688518381553670b711f1233319e10ba3a38c6d7db0333d37d34aa3ccba",
    "field-dev": "0b58c6d81d31656cf5ff33273dde87c1dc12b04469ebf2fe3696d6daa7eacae1",
    "field-test": "8ca4b5749a15d83049fac41aa33badfeb6fb9efc95f8651530d74b40d68374e3",
    "wording": "1ea4366fe419310c1313ef86705796d2f801104cb95996b825b1159542cce38d",
}
BATCH_SIZES = (1, 2, 4, 8, 16)


def limit(split):
    return 800 if split == "wording" else 128


def decoding(splits, guided=False):
    settings = {"thinking": False, "greedy": True, "seed": SEED, "eos": EOS,
                "max_new_tokens": {name: limit(name) for name in splits}}
    if guided:
        settings["json_schema"] = SCHEMA
    return settings


def reject_constant(value):
    raise ValueError("non-standard JSON constant")


def unique_object(items):
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("duplicate JSON key")
    return obj


def span(source, value):
    """Half-open Python code point offsets. A repeated quote cannot identify a region."""
    start = source.find(value)
    if start < 0 or source.find(value, start + 1) >= 0:
        return None
    return [start, start + len(value)]


def parse_receipt(text):
    """Strict syntax and schema only. No access to source or references."""
    try:
        answer = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if not (isinstance(answer, dict) and set(answer) == set(FIELDS)
            and all(v is None or isinstance(v, str) and v.strip() for v in answer.values())):
        return None, "invalid_schema"
    return answer, None


def receipt_score(case, text, stopped=True):
    result = Counter(rows=1, present=sum(v is not None for v in case.reference),
                     absent=case.reference.count(None))
    answer, error = parse_receipt(text)
    if error != "invalid_json":
        result["json"] = 1
    if error:
        result[error] = 1
        return result, {}
    result["schema"] = 1
    evidence = {}
    for field, expected in zip(FIELDS, case.reference, strict=True):
        value = answer[field]
        location = None if value is None else span(case.source, value)
        evidence[field] = {"reading": value, "span": location}
        if value is not None and location is None:
            result["unsupported_or_ambiguous"] += 1
        if expected is None:
            result["correct_null" if value is None else "false_fill"] += 1
        elif value is None:
            result["missing_value"] += 1
        elif value == expected and location:
            result["exact_value"] += 1
        else:
            result["wrong_value"] += 1
    result["grounded"] = int(not result["unsupported_or_ambiguous"])
    result["exact"] = int(stopped and result["exact_value"] + result["correct_null"] == len(FIELDS))
    return result, evidence


def terms(pattern):
    return re.compile(r"(?<![\u0980-\u09FF])(?:" + pattern + r")(?![\u0980-\u09FF])")


# Conservative descriptive pairs, independent of factual correctness. Quoting a word
# can count as a hit. Do not label any response wrong based on this lexicon alone.
BD = terms(r"পানি(?:র|তে|কে)?|গোসল(?:ের|ে)?|পিপাসা|তৃষ্ণা|খালা(?:র|কে)?|চাচি(?:র|কে)?|ফুফু(?:র|কে)?|মরিচ|লবণ")
ALTERNATE = terms(r"জল(?:ের|ে|কে)?|স্নান(?:ের|ে)?|তেষ্টা|মাসি(?:মা)?(?:র|কে)?|কাকিমা(?:র|কে)?|পিসি(?:র|কে)?|লঙ্কা|নুন")


def wording_score(text):
    return Counter(rows=1, bd_hit=int(bool(BD.search(text))),
                   alternate_hit=int(bool(ALTERNATE.search(text))), blank=int(not text.strip()))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def case_fingerprint(cases):
    return fingerprint([{
        "key": c.key, "category": c.category, "prompt": c.prompt,
        "source": c.source, "reference": c.reference,
    } for c in cases])


def validate_settings(manifest):
    pin = tuple(manifest.get(k) for k in ("repository", "revision", "file_digest"))
    if pin not in CHECKPOINTS.values() or not re.fullmatch("[0-9a-f]{40}", manifest.get("code", "")):
        raise ValueError("missing or unrecognized checkpoint or code revision")
    if manifest.get("scorer") != SCORER:
        raise ValueError("scorer version mismatch")
    if type(manifest.get("batch_size")) is not int or manifest["batch_size"] not in BATCH_SIZES:
        raise ValueError("invalid batch size")
    engine = manifest.get("engine")
    if engine not in ENGINES:
        raise ValueError("unrecognized engine")
    devices = manifest.get("gpus")
    counts = (2,) if engine == "transformers" or pin == CHECKPOINTS["base"] else (1, 2)
    if (not isinstance(devices, list) or len(devices) not in counts
            or not all(isinstance(card, str) and card for card in devices) or not manifest.get("cuda")):
        raise ValueError("missing or inconsistent GPU inventory")
    options = manifest.get("engine_options", {})
    if (options and engine != "vllm" or not options.keys() <= {"cuda_graphs", "memory_fraction"}
            or "cuda_graphs" in options and options["cuda_graphs"] is not True
            or "memory_fraction" in options and options["memory_fraction"] != 0.82):
        raise ValueError("unexpected runtime options")
    deps = ["torch", "transformers", "tokenizers", "compressed-tensors",
            "accelerate" if engine == "transformers" else "vllm"]
    if not all(manifest.get("packages", {}).get(k) for k in deps):
        raise ValueError("missing engine or package version")
    splits = manifest.get("splits")
    if not splits or not splits.keys() <= SPLITS.keys():
        raise ValueError("missing or unrecognized evaluation split")
    guided = "json_schema" in manifest["decoding"]
    if (guided and (engine != "vllm" or list(splits) != ["dev"])) or (
            fingerprint(manifest["decoding"]) != fingerprint(decoding(splits, guided))):
        raise ValueError("unexpected decoding settings")
    for split, hashes in splits.items():
        if hashes.get("cases") != case_fingerprint(SPLITS[split]()):
            raise ValueError("evaluation split has changed")
        if hashes.get("input_ids") != INPUTS[split]:
            raise ValueError("missing or unexpected prompt token fingerprint")


def duration(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def comparison_key(manifest):
    # Order matters because earlier splits warm up the same engine.
    return (manifest["code"], tuple(manifest["splits"].items()), manifest["decoding"],
            manifest["batch_size"], manifest["engine"], manifest.get("engine_options", {}),
            manifest["packages"], manifest["cuda"], manifest["gpus"])


def gpu_samples(root, manifest):
    """Match lab.sh's NVIDIA samples to the reserved cards. Keep UUIDs private."""
    with (root / "inventory.csv").open(encoding="utf-8") as stream:
        inventory = list(csv.DictReader(stream, skipinitialspace=True))
    cards = tuple((r["uuid"], r["driver_version"]) for r in inventory)
    peaks = {uuid: 0 for uuid, _ in cards}
    if (len(peaks) != len(cards) or [r["name"] for r in inventory] != manifest["gpus"]
            or not all(uuid and driver for uuid, driver in cards)):
        raise ValueError("GPU inventory mismatch")
    with (root / "gpu.csv").open(encoding="utf-8") as stream:
        for _, uuid, used, _, _ in csv.reader(stream, skipinitialspace=True):
            if uuid not in peaks or not used.isdecimal():
                raise ValueError("unexpected GPU sample")
            peaks[uuid] = max(peaks[uuid], int(used))
    if not all(peaks.values()):
        raise ValueError("missing GPU allocation samples")
    image = (root / "image").read_text("utf-8").strip()
    if not re.fullmatch(r"[\w/-]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("missing container image digest")
    return (cards, image), {"sampled_peak_MiB": list(peaks.values()), "image": image,
                            "drivers": [driver for _, driver in cards]}


def summarize(split, batches, evidence_file=None):
    """Score every case exactly once in fixed order. Incomplete runs never qualify."""
    cases = SPLITS[split]()
    stats = Counter()
    groups = defaultdict(Counter)
    durations = []
    rows = []
    for batch in batches:
        if not duration(batch["seconds"]) or not batch["rows"]:
            raise ValueError("invalid batch timing or empty batch")
        durations.append(batch["seconds"])
        rows.extend(batch["rows"])
    if [row["key"] for row in rows] != [case.key for case in cases]:
        raise ValueError("missing, duplicated or out-of-order predictions")
    for case, row in zip(cases, rows):
        if (not isinstance(row["stopped"], bool) or not isinstance(row["text"], str)
                or type(row["tokens"]) is not int or not 0 < row["tokens"] <= limit(split)
                or not row["stopped"] and row["tokens"] != limit(split)):
            raise ValueError("invalid generation metadata")
        stats["tokens"] += row["tokens"]
        stats["length_limited"] += int(not row["stopped"])
        if split == "wording":
            result = wording_score(row["text"])
        else:
            result, evidence = receipt_score(case, row["text"], row["stopped"])
            if evidence_file is not None:
                record = {"key": case.key, "source": case.source, "fields": evidence, "counts": result}
                print(json.dumps(record, ensure_ascii=True), file=evidence_file)
        stats.update(result)
        groups[case.category].update(result)
    seconds = sum(durations)
    return {
        "counts": stats, "by_category": groups,
        "seconds": seconds, "batches": len(durations),
        "median_batch_seconds": statistics.median(durations),
        "p95_batch_seconds": sorted(durations)[math.ceil(0.95 * len(durations)) - 1],
        "generated_tokens_per_second": stats["tokens"] / seconds,
        "requests_per_second": len(cases) / seconds,
    }


def rescore(directory):
    def read_json(text):
        return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)

    manifest = read_json((directory / "settings.json").read_text("utf-8"))
    completed = read_json((directory / "summary.json").read_text("utf-8"))
    validate_settings(manifest)
    if not (completed.get("ended") and duration(completed.get("load_seconds"))
            and duration(completed.get("warmup_seconds"))
            and completed.get("splits", {}).keys() == manifest["splits"].keys()
            and datetime.fromisoformat(completed["ended"]) > datetime.fromisoformat(manifest["started"])):
        raise ValueError("run is incomplete")
    summaries = {}
    for split in manifest["splits"]:
        cases = SPLITS[split]()
        with (directory / f"{split}.jsonl").open(encoding="utf-8") as stream:
            batches = [read_json(line) for line in stream]
        size = manifest["batch_size"]
        sizes = [min(size, len(cases) - i) for i in range(0, len(cases), size)]
        if [len(b["rows"]) for b in batches] != sizes:
            raise ValueError("batch boundaries differ from run settings")
        summaries[split] = summarize(split, batches)
        if fingerprint(summaries[split]) != fingerprint(completed["splits"][split]):
            raise ValueError("recomputed scores differ from recorded summary")
    return manifest, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-score runs and check prompt/decoding parity")
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--gpu", action="store_true", help="verify lab device samples and compare physical GPUs")
    args = parser.parse_args()
    comparison = None
    for directory in args.directories:
        manifest, summaries = rescore(directory)
        settings = comparison_key(manifest)
        if args.gpu:
            hardware, summaries["gpu"] = gpu_samples(directory.parent, manifest)
            settings += (hardware,)
        if comparison is not None and settings != comparison:
            parser.error("different code, ordered inputs, tokenization, decoding, batch size, runtime or GPUs")
        comparison = settings
        print(directory, json.dumps(summaries, indent=2))
