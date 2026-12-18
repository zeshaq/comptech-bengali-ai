"""Join blinded predictions to local reference lines and compare paired error rates."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

from prepare import digest, records, ROOT, REFERENCE_SHA
sys.path.insert(0, str(ROOT / "eval"))
from gcer import levenshtein_ops, seg, conj_class
from hw_score import hn
from score_ocr_lines import load_run


def measure(reference, prediction):
    a, b = hn(reference), hn(prediction)
    ac, bc = Counter(a.replace(" ", "")), Counter(b.replace(" ", ""))
    overlap = sum((ac & bc).values()) / max(1, ac.total(), bc.total())
    clusters = seg(a)
    error, matches = levenshtein_ops(clusters, seg(b))
    conjuncts = [ok for c, ok in zip(clusters, matches, strict=True) if conj_class(c)]
    return Counter(lines=1, exact=int(a == b), empty=int(not b),
                   low_overlap=int(bool(b) and overlap < 0.30),
                   cp_err=levenshtein_ops(a, b)[0], cp_ref=len(a),
                   g_err=error, g_ref=len(clusters), conj_ok=sum(conjuncts),
                   conj_ref=len(conjuncts))


def ratio(n, d):
    return round(100 * n / d, 3) if d else None


def summarize(rows):
    c = Counter()
    for _, row in rows:
        c.update(row)
    return dict(c, cer=ratio(c["cp_err"], c["cp_ref"]), ger=ratio(c["g_err"], c["g_ref"]),
                conjunct_recall=ratio(c["conj_ok"], c["conj_ref"]))


def paired_interval(left, right, samples=2000):
    """Resample pages (BN) or writer IDs (BPS) jointly for the GER point difference."""
    groups = defaultdict(Counter)
    for (key, a), (other, b) in zip(left, right, strict=True):
        if key != other or a["g_ref"] != b["g_ref"]:
            raise ValueError("unpaired samples")
        groups[key].update(diff=b["g_err"] - a["g_err"], n=a["g_ref"])
    if not groups or any(group["n"] == 0 for group in groups.values()):
        raise ValueError("cannot bootstrap empty references")
    rng = random.Random(1217)
    pool = list(groups.values())
    draws = []
    for _ in range(samples):
        sample = rng.choices(pool, k=len(pool))
        draws.append(100 * sum(r["diff"] for r in sample) / sum(r["n"] for r in sample))
    draws.sort()
    return [round(draws[i], 3) for i in (samples // 40, samples - 1 - samples // 40)]


def score(root, run):
    if digest(root / "manifest.jsonl") not in REFERENCE_SHA.values():
        raise ValueError("reference labels or split changed")
    labels = [r for r in records(root / "manifest.jsonl") if r["kind"] == "line"]
    manifest = [dict(id=r["id"], img=Path(r["img"]).name, image_sha256=digest(root / r["img"]))
                for r in labels]
    summary, rows = load_run(run, manifest, allow_trimmed=True, allow_adapter=True)
    slices = defaultdict(list)
    for ref, row in zip(labels, rows, strict=True):
        metric = measure(ref["ref"], row["hyp"])
        metric.update(truncated=int(row["truncated"]))
        group = ref["writer"] if "writer" in ref else ref["page"]
        subset = ref["bucket"] if "writer" in ref else ref["sample"][0]
        for name in ("all", subset):
            slices[name].append((group, metric))
    return summary, slices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    control = settings = None
    for run in args.runs:
        summary, groups = score(args.references, run)
        current = tuple(summary[key] for key in ("input_sha256", "decode", "batch_size", "prompt", "dtype"))
        if settings is not None and settings != current:
            parser.error("runs have different inputs or decoding settings")
        settings = current
        print(run.name, summary["revision"], summary.get("adapter_sha256", "unmodified"))
        for name, rows in groups.items():
            result = summarize(rows)
            if control:
                result["paired_ger_delta_95"] = paired_interval(control[name], rows)
            print(name, json.dumps(result))
        if control is None:
            control = groups


if __name__ == "__main__":
    main()
