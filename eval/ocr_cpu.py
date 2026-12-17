"""Compare offline workstation runs against the two fixed GPU development controls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from uuid import UUID

from gcer import levenshtein_ops, norm, seg
from hw_score import hn
from score_ocr_lines import bench, check_experiment, load_run, read_rows

CONTROLS = {
    "print": ("base", "a2d0a196440ea28535cc462529ee91809bd39870b69eafdb3ff040e4bf124816", norm),
    "bn": ("v1", "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521", hn),
}


def anonymous(rows):
    """Preserve image hashes and exact batch order. Disambiguate repeated bytes."""
    result = []
    for i, row in enumerate(rows):
        digest = row["image_sha256"]
        key = hashlib.sha256(f"{i}-{digest}".encode()).hexdigest()
        result.append(dict(id=key, img=key + Path(row["img"]).suffix, image_sha256=digest))
    return result


def compare(rows, gpu, cpu, normalize):
    stats = Counter()
    for ref, a, b in zip(rows, gpu, cpu, strict=True):
        if not ref["image_sha256"] == a["image_sha256"] == b["image_sha256"]:
            raise ValueError("Image or order changed between runtimes")
        truth, control, trial = (normalize(r[k]) for r, k in [(ref, "ref"), (a, "hyp"), (b, "hyp")])
        x, y, z = seg(truth), seg(control), seg(trial)
        stats.update(n=1, g_ref=len(x), gpu_edits=levenshtein_ops(x, y)[0],
                     cpu_edits=levenshtein_ops(x, z)[0], disagreement_edits=levenshtein_ops(y, z)[0],
                     gpu_exact=int(control == truth), cpu_exact=int(trial == truth),
                     changed=int(control != trial), raw_changed=int(a["raw_hyp"] != b["raw_hyp"]),
                     prompt_lengths_changed=int(a["prompt_tokens"] != b["prompt_tokens"]),
                     output_lengths_changed=int(a["tokens"] != b["tokens"]))
    return stats


def calibrate(kind, original, gpu_run, cpu_run):
    model, digest, normalize = CONTROLS[kind]
    if hashlib.sha256((original / "manifest.jsonl").read_bytes()).hexdigest() != digest:
        raise ValueError("Expected original development manifest")
    rows = bench.load_records(original)
    gpu, a = load_run(gpu_run, rows)
    check_experiment(gpu, a, read_rows(gpu_run / "batches.jsonl"))
    cpu, b = load_run(cpu_run, anonymous(rows), cpu=True)
    parent = bench.MODELS[model]
    if (gpu["gpu"] != "NVIDIA L40S" or not UUID(gpu["gpu_uuid"]).int or gpu["batch_size"] != 8
            or any(r["repo"] != parent.repo or r["revision"] != parent.revision for r in (gpu, cpu))):
        raise ValueError("Expected the matched development controls")
    result = dict(comparison=compare(rows, a, b, normalize))
    for key, run in (("gpu", gpu), ("cpu", cpu)):
        result[key] = {k: run[k] for k in ("empty", "truncated", "seconds", "tokens", "images_per_second")}
    result["cpu"]["peak_rss_kib"] = cpu["peak_rss_kib"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=CONTROLS)
    for arg in ("original", "gpu_run", "cpu_run"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(calibrate(**vars(args)), indent=2, allow_nan=False))
