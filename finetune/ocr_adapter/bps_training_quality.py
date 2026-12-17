"""Aggregate-only, CPU audit of digit masks reused in the guarded BPS training lines."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import hand_fields as hand
from prepare import ROOT, digest, records

GENERATOR = "44072fe7af2f5274b6adb87fe64ca1a1c78c847c3b6e0ebb480636f8c89722d7"
REVIEW = "761c12aa3263ace1b4fb80b363a6c28070e62f402ce282ffb4f1aecbeff44451"
CATEGORIES = ("clear", "minor", "ambiguous", "extra_ink", "wrong_label")
RULES = ("fragmented", "sparse", "dense", "narrow", "wide", "many_gaps")


def training_usage(training):
    """Count a repeated glyph once per key and preserve its multiplicity per row."""
    manifest = training / "manifest.jsonl"
    hand.writers(manifest)
    usage = defaultdict(Counter)
    for i, row in enumerate(records(manifest)):
        path = training / row["img"]
        if path.is_symlink() or path.parent != training or digest(path) != row["image_sha256"]:
            raise ValueError("unexpected training composite")
        for cls in hand.bps.classes(row["ref"]):
            if cls >= 50:
                usage[int(row["writer"]), cls][i] += 1
    return usage


def flags(mask):
    """Measure positive opacity on the original cropped ink, before any line resizing."""
    import cv2
    import numpy as np

    ink = (np.asarray(mask) > 0).astype(np.uint8)
    height, width = ink.shape
    area, pixels = ink.size, int(ink.sum())
    if not pixels:
        raise ValueError("empty mask")
    components = cv2.connectedComponents(ink, connectivity=8)[0] - 1
    # Padding gives all exterior background the same label. Pixels on the
    # diagonal belong to one ink stroke and separate background regions.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - np.pad(ink, 1), connectivity=4)
    holes = sum(stats[i, cv2.CC_STAT_AREA] >= 12 for i in range(1, count) if i != labels[0, 0])
    hits = dict(fragmented=components > 1, sparse=100 * pixels < 13 * area,
                dense=2 * pixels > area, narrow=5 * width < 2 * height,
                wide=2 * width > 3 * height, many_gaps=holes >= 3)
    return {name for name, hit in hits.items() if hit}


def controls(keys, flagged, prior):
    """Take 20 unreviewed, unflagged training keys per class without replacement."""
    pool = set(keys) - flagged - prior
    selected = set()
    for cls in range(50, 60):
        choices = [(sha256(f"bps-training-quality20:control:{w}:{c}".encode()).digest(), (w, c))
                   for w, c in pool if c == cls]
        if len(choices) < 20:
            raise ValueError("insufficient control pool")
        selected.update(k for _, k in sorted(choices)[:20])
    return selected


def counts(keys, usage):
    return dict(keys=len(keys), positions=sum(usage[k].total() for k in keys),
                lines=len({i for k in keys for i in usage[k]}), sheets=len({w for w, _ in keys}))


def reviewed(path, usage, flagged, sample, prior):
    """Replay the private annotations, counting exposures independently from the labels."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != REVIEW:
        raise ValueError("expected frozen private visual review")
    rows = json.loads(raw)["decisions"]
    verified = {(r["sheet"], r["source_class"]): r for r in rows}
    earlier = {k for k, r in verified.items() if r["earlier"] in CATEGORIES[2:]}
    if (len(verified) != len(rows) or len(earlier) != 9 or not earlier <= prior
            or set(verified) != flagged | sample | earlier):
        raise ValueError("visual review selection mismatch")
    groups = dict(all=set(verified), flagged=flagged, controls=sample, previous=earlier,
                  previous_only=earlier - flagged, new_flags=flagged - prior)
    result = {}
    for name, keys in groups.items():
        result[name] = {cat: counts({k for k in keys if verified[k]["category"] == cat}, usage)
                        for cat in CATEGORIES}
    for reason in ("remote", "extra"):
        result[reason] = counts({k for k, row in verified.items() if row["reason"] == reason}, usage)
    result["detachable"] = counts({k for k, row in verified.items() if row["detachable"]}, usage)
    return result


def audit(training, raw, printed, observations=None):
    if (digest(Path(hand.__file__)) != GENERATOR
            or any(digest(ROOT / "finetune" / name) != sha for name, sha in hand.SCRIPTS.items())):
        raise ValueError("unexpected training renderer")
    usage = training_usage(training)
    manifest = printed / "manifest.jsonl"
    if digest(manifest) != hand.PRINTED:
        raise ValueError("expected printed-field training manifest")
    sources, _ = hand.inventory(raw, training)
    masks, _ = hand.mask_inventory(raw, sources)
    # Recreate the earlier 271 training keys to exclude them from the fresh sample.
    plan = hand.assignments(records(manifest), masks)
    prior = {(w, cls) for w, classes in plan.values() for cls in classes}
    if len(prior) != 271 or not prior <= usage.keys() <= masks.keys():
        raise ValueError("training mask coverage mismatch")
    hits = {k: flags(masks[k]) for k in usage}
    flagged = {key for key in hits if hits[key]}
    sample = controls(usage, flagged, prior)
    groups = dict(all=set(usage), flagged=flagged, controls=sample, previous_fields=prior,
                  new_flags=flagged - prior, control_pool=usage.keys() - prior - flagged)
    groups.update({rule: {key for key in hits if rule in hits[key]} for rule in RULES})
    report = dict(source_credit=hand.CREDIT, sources=len(sources), usable_masks=len(masks),
                  maximum_reuse=max(row.total() for row in usage.values()),
                  counts={name: counts(keys, usage) for name, keys in groups.items()})
    if observations is not None:
        report["visual"] = reviewed(observations, usage, flagged, sample, prior)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="guarded 3,044-row train directory")
    parser.add_argument("raw", type=Path, help="BPS2025 Raw data directory")
    parser.add_argument("printed", type=Path, help="original 512-row printed training controls")
    parser.add_argument("--observations", type=Path, help="private frozen review, optional")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
