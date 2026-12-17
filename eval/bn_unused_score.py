"""Lock all five final adapters before inference. Score seven complete runs offline."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from uuid import UUID

import bn_unused as data
from gcer import conj_class, levenshtein_ops, seg
from hw_score import hn
from score_ocr_lines import bench, check_experiment, load_run, read_rows, UNTRIMMED

PARENTS = {"base": "base", "v1": "v1", "paired10-base-full": "base", "paired10-v1-full": "v1",
           "fields11-base-full": "base", "fields11-v1-full": "v1", "vision12-base-full": "base"}
ADAPTERS = tuple(PARENTS)[2:]
RUNTIME = dict(gpu="NVIDIA L40S", torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1")
TRAIN = {"paired10": "cf41059effa14d9a5f2a3dde94c7dc4e1674748d12c43afbe826879aeb9c0330",
         "fields11": "a74bcf5e4ca090f0ce6074578cdb9a52417b73636b5562fcac4967e2a34450ad",
         "vision12": "3cab3d60aa636263e4302392e97f25d0fc302a87b1401185177aa569df6f4330"}


def study_settings():
    folder = Path(__file__).resolve().parent
    files = ("bn_unused.py", "bn_unused_score.py", "hw_score.py", "gcer.py", "score_ocr_lines.py")
    if data.digest(Path(bench.__file__).read_bytes()) != UNTRIMMED:
        raise ValueError("benchmark revision changed")
    return dict(version="bn-unused01", manifest_sha256=data.MANIFEST, labels_sha256=data.LABELS,
                source_sha256=data.SOURCE, arm_order=list(PARENTS), bench_sha256=UNTRIMMED,
                scripts={name: data.digest((folder / name).read_bytes()) for name in files})


def training_recipe(tag, checksum):
    parent = bench.MODELS[PARENTS[tag]]
    family = tag.split("-")[0]
    vision = family == "vision12"
    adapter = ("7dbeb29802d3e68345a18f59c663e966a4a3106d125180be8ade765997867def" if vision else
               "ecbb8a5b49bf1d3e00d69c3981740cc285c2b6eadaa4660770f243cf4d7c496b")
    paper = ("4fed1d934f7932f5045d57dd2cdad2431955d0d732f20bf076bfb57e2b341542" if family == "fields11"
             else "34cdc30fec99bed04f968ef9106d1b2196950ef09fbcc6b390032a8d6d2a1106")
    return dict(RUNTIME, adapter_sha256=checksum, base_revision=parent.revision, repository=parent.repo,
                seed=1217, batch=8, epochs=2, rank=16, lr=.0002, examples=15492, steps=3874,
                trainable=3096576 if vision else 2506752,
                scripts={"adapter.py": adapter, "train.py": TRAIN[family], "bench_ocr.py": UNTRIMMED},
                sources=[["bps", "train", "09ad1cfb2e410a363125c771d524f98ff05973b0e451896f860e3a85e19071e1",
                          "dev", "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff"],
                         ["bn", "rehearsal/train", "4187f02ad4109b586652f641eb7ce6301119130cf17c7138ab28b65c02b97619",
                          "rehearsal/val", "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521"],
                         ["paper", "paper/train", paper,
                          "paper/dev", "7228779cdeefbbb2dbdeba92b04e4fcb340bb66dd1259b1dcab578d1dfbfb2b3"]])


def check_training(tag, report, checksum):
    expected = training_recipe(tag, checksum)
    if (any(report.get(k) != v for k, v in expected.items())
            or report.get("vision_tail", False) is not tag.startswith("vision12-")):
        raise ValueError(f"wrong parent, data, training recipe or checksum for {tag}")
    for epoch, row in zip((1, 2), report["metrics"], strict=True):
        if (row["epoch"] != epoch or row["targets"] <= 0
                or row["paper_targets"] != (256 if tag.startswith("fields11-") else 512)
                or set(row["dev_nll"]) != {"bn", "bps", "paper"}
                or not all(math.isfinite(x) for x in [row["train_nll"], *row["dev_nll"].values()])):
            raise ValueError(f"incomplete or invalid metrics for {tag}")


def inputs(study):
    """Recheck blind bytes and ordering before locking and again before scoring."""
    folder = study / "inputs"
    labels = (study / "refs.json").read_bytes()
    if (data.digest((folder / "manifest.jsonl").read_bytes()) != data.MANIFEST
            or data.digest(labels) != data.LABELS):
        raise ValueError("unexpected manifest or local labels")
    refs = json.loads(labels)
    files = list(folder.iterdir())
    expected = {"manifest.jsonl"} | {r["id"] + ".jpg" for r in refs}
    if {p.name for p in files} != expected or any(p.is_symlink() for p in files):
        raise ValueError("missing or unexpected file in blind inputs")
    manifest = bench.load_records(folder)
    if manifest != [dict(id=r["id"], image_sha256=r["id"], img=r["id"] + ".jpg") for r in refs]:
        raise ValueError("unpaired or nonblind inputs")
    return manifest, refs


def validate_lock(lock):
    pins = lock["adapters"]
    if (set(pins) != set(ADAPTERS) or any(lock.get(k) != v for k, v in study_settings().items())
            or str(UUID(lock["gpu_uuid"])) != lock["gpu_uuid"]
            or datetime.fromisoformat(lock["created"]).tzinfo is None):
        raise ValueError("invalid study lock")
    for field in ("adapter_sha256", "training_sha256"):
        stamps = {record[field] for record in pins.values()}
        if len(stamps) != 5 or not all(re.fullmatch(r"[a-f0-9]{64}", s) for s in stamps):
            raise ValueError("expected five distinct adapter and report hashes")


def lock_study(study, gpu, evidence):
    inputs(study)
    pins = {}
    for tag, training, checksum in evidence:
        if tag not in ADAPTERS or tag in pins:
            raise ValueError("unexpected or repeated adapter")
        raw = Path(training).read_bytes()
        check_training(tag, json.loads(raw), checksum)
        pins[tag] = dict(adapter_sha256=checksum, training_sha256=data.digest(raw))
    lock = dict(study_settings(), created=datetime.now(timezone.utc).isoformat(), adapters=pins,
                gpu_uuid=str(UUID(gpu.removeprefix("GPU-"))))
    validate_lock(lock)
    raw = data.pack(lock) + b"\n"
    with (study / "lock.json").open("xb") as f:
        f.write(raw)
    return data.digest(raw)


def metrics(refs, predictions):
    groups = defaultdict(Counter)
    for ref, row in zip(refs, predictions, strict=True):
        if ref["id"] != row["id"]:
            raise ValueError("unpaired prediction")
        a, b = hn(ref["ref"]), hn(row["hyp"])
        clusters = seg(a)
        errors, matches = levenshtein_ops(clusters, seg(b))
        conjuncts = [ok for c, ok in zip(clusters, matches, strict=True) if conj_class(c)]
        counts = dict(lines=1, exact=int(a == b), empty=int(not b), caps=int(row["truncated"]),
                      g_err=errors, g_ref=len(clusters), cp_err=levenshtein_ops(a, b)[0], cp_ref=len(a),
                      conj_ok=sum(conjuncts), conj_ref=len(conjuncts),
                      xml_truncated=int(ref["xml_truncated"]), ordinal_gap=int(ref["ordinal_gap"]))
        for subset in (["all", "strict"] if ref["strict"] else ["all"]):
            for folder in ("pooled", ref["folder"]):
                groups[f"{subset}/{folder}"].update(counts)
    for c in groups.values():
        for key, num, den in (("GER_%", "g_err", "g_ref"), ("CER_%", "cp_err", "cp_ref"),
                              ("conjunct_recall_%", "conj_ok", "conj_ref")):
            c[key] = round(100 * c[num] / c[den], 4) if c[den] else None
    return dict(groups)


def check_arm(tag, summary, lock, last):
    snapshot = bench.MODELS[PARENTS[tag]]
    meta = dict(RUNTIME, repo=snapshot.repo, revision=snapshot.revision, script_sha256=UNTRIMMED,
                gpu_uuid=lock["gpu_uuid"], batch_size=8, seed=42, prompt="OCR:", dtype="torch.bfloat16")
    if tag in ADAPTERS:
        meta["adapter_sha256"] = lock["adapters"][tag]["adapter_sha256"]
    when = datetime.fromisoformat(summary["timestamp"])
    if (any(summary.get(k) != v for k, v in meta.items())
            or ("adapter_sha256" in summary) != (tag in ADAPTERS)
            or "decode_experiment" in summary or when.tzinfo is None or when <= last):
        raise ValueError(f"unexpected identity, date, order or runtime for {tag}")
    for key in ("peak_allocated_mib", "peak_reserved_mib", "load_seconds"):
        if not math.isfinite(summary[key]) or summary[key] <= 0:
            raise ValueError("invalid memory or timing")
    if summary["peak_reserved_mib"] < summary["peak_allocated_mib"]:
        raise ValueError("inconsistent memory counters")
    return when


def score(study, runs, expected_sha):
    raw = (study / "lock.json").read_bytes()
    if data.digest(raw) != expected_sha:
        raise ValueError("study lock differs from reviewed digest")
    lock = json.loads(raw)
    validate_lock(lock)
    manifest, refs = inputs(study)
    last = datetime.fromisoformat(lock["created"])
    results = {}
    for tag in PARENTS:
        folder = runs / tag
        summary, rows = load_run(folder, manifest, allow_adapter=True, adapter_parents=("base", "v1"))
        last = check_arm(tag, summary, lock, last)
        check_experiment(summary, rows, read_rows(folder / "batches.jsonl"))
        keys = ("timestamp", "revision", "input_sha256", "tokens", "load_seconds", "seconds",
                "images_per_second", "tokens_per_second", "peak_allocated_mib", "peak_reserved_mib")
        results[tag] = dict({k: summary[k] for k in keys}, adapter_sha256=summary.get("adapter_sha256"),
                            raw_empty=summary["empty"], metrics=metrics(refs, rows))
    return dict(lock_sha256=expected_sha, runs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("lock")
    lock.add_argument("study", type=Path)
    lock.add_argument("--gpu", required=True)
    lock.add_argument("--adapter", action="append", nargs=3, required=True,
                      metavar=("TAG", "TRAINING_JSON", "INDEPENDENT_SHA256"))
    compare = sub.add_parser("score")
    compare.add_argument("study", type=Path)
    compare.add_argument("runs", type=Path)
    compare.add_argument("--lock-sha", required=True)
    args = parser.parse_args()
    if args.action == "lock":
        print(lock_study(args.study, args.gpu, args.adapter))
    else:
        print(json.dumps(score(args.study, args.runs, args.lock_sha), indent=2))


if __name__ == "__main__":
    main()
