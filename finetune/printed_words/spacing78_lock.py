"""Check the four fits against the fixed Varied report, then seal them before any observation."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

from tracking_lock import SEEDS, digest, dump, require, record, FILES

HISTORY = "faef16a1cbd917ee3fa3a939a206499f357bbd499b77bef8ec2baf8199dfb487"
PREVIOUS = "e1b1d50bb696d54a353a6dc8154857d333ca4cd2230a5010a3216f5d90662c9a"
RELATIVE = "2df696b68c4b106d9ce9633aa9c8cb182a080031d0867bcf2571ca825dae1b80"
INPUT = "fc086e95aa8f96e2183a962667c0ac7ea0911294d734590f91684d9edfdc1a97"
COUNT, GAPS = 5376, 103773
METHODS = ("varied", "relative", "focus", "both")
CODE = ("train_spacing78.py", "spacing78.py", "read_spacing78.py", "spacing78_lock.py")


def positive(x):
    return type(x) is float and 0 < x < math.inf


def start(doc):
    stamp = datetime.fromisoformat(doc["timestamp"])
    require(stamp.tzinfo == timezone.utc, "Missing UTC time")
    return stamp.timestamp()


def recipe(history, sources, arm):
    old = history["config"]
    require(arm in METHODS, "Unexpected arm")
    relative = arm in ("relative", "both")
    return dict(old, arm=arm, relative=relative, focus=arm in ("focus", "both"),
                architecture="line-relative-78-v1" if relative else old["architecture"],
                trainable=157249+512*relative, initial=RELATIVE if relative else old["initial"],
                base_initial=old["initial"], base_script=old["script"], previous=PREVIOUS,
                script=sources["train_spacing78.py"], extension=sources["spacing78.py"])


def validate(arm, doc, history, sources):
    expected = recipe(history, sources, arm)
    require(doc.keys() == history.keys() | {"initial_logits", "bce_losses"}
            and dump(doc["config"]) == dump(expected) and dump(doc["evidence"]) == dump(history["evidence"]),
            "Changed recipe or training data")
    for key in ("gpu", "gpu_name", "torch", "cuda", "strict", "tf32", "cudnn_tf32"):
        require(dump(doc[key]) == dump(history[key]), "Different training environment")
    metrics = doc["metrics"]
    losses, bce = metrics["losses"], doc["bce_losses"]
    require(dump(dict(metrics, losses=history["metrics"]["losses"])) == dump(history["metrics"])
            and metrics["steps"] == 4144 and metrics["tokens_per_epoch"] == 1319625
            and metrics["positives_per_epoch"] == 206336 and len(losses) == len(bce) == 14
            and all(map(positive, losses+bce)), "Changed replay, order, or epoch measurements")
    if expected["focus"]:
        # The log-mean-exp term never falls below the arithmetic mean.
        require(all(a >= b - 1e-6 for a,b in zip(losses, bce, strict=True)) and losses != bce,
                "Missing emphasis on difficult gaps")
    else:
        require(dump(losses) == dump(bce), "Unexpected objective")
    require(all(re.fullmatch("[a-f0-9]{64}", doc[k]) for k in ("initial_logits", "final"))
            and doc["final"] != expected["initial"] and all(positive(doc[k]) for k in
            ("peak_allocated_mib", "peak_reserved_mib", "encode_seconds", "training_seconds", "elapsed"))
            and doc["peak_allocated_mib"] <= doc["peak_reserved_mib"]
            and doc["encode_seconds"] + doc["training_seconds"] <= doc["elapsed"], "Inconsistent fit")
    if arm == "varied":
        require(doc["final"] == history["final"] and dump(metrics) == dump(history["metrics"]),
                "Control does not reproduce Varied")


def matched(previous, fits):
    preceding, probes, states = previous, set(), set()
    for arm in METHODS:
        current = fits[arm]
        require(start(preceding)+preceding["elapsed"] <= start(current), "Fit order or duration mismatch")
        probes.add(current["initial_logits"])
        states.add(current["final"])
        preceding = current
    require(len(probes) == 1 and len(states) == len(METHODS), "Different initial logits or duplicate states")


def seal(folders, history, previous):
    require(not history.is_symlink() and digest(history) == HISTORY and not previous.is_symlink()
            and digest(previous) == PREVIOUS and set(folders) == set(METHODS), "Unexpected history or roster")
    archive = json.loads(history.read_bytes())
    anchor = json.loads(previous.read_bytes())
    require(anchor["final"] == archive["heads"]["varied"]["state"] and anchor["weights"] ==
            archive["heads"]["varied"]["weights"], "Historical Varied state mismatch")
    sources = dict(archive["sources"])
    for k in CODE:
        sources[k] = digest(Path(__file__).with_name(k))
    require(all(not Path(__file__).with_name(k).is_symlink() and digest(Path(__file__).with_name(k)) == pin
                for k,pin in sources.items()), "Changed sources")
    fits, heads = {}, {}
    for arm, path in folders.items():
        receipt = sha256(record(path, FILES)).hexdigest()
        doc = json.loads((path/FILES[0]).read_bytes())
        require({p.name for p in path.iterdir()} == set(FILES) and dump(doc) == (path/FILES[0]).read_bytes()
                and dump(doc["config"]) == (path/FILES[1]).read_bytes()
                and digest(path/FILES[1]) == doc["config_sha256"] and digest(path/FILES[2]) == doc["weights"],
                "Unbound fit files")
        validate(arm, doc, anchor, sources)
        fits[arm] = doc
        heads[arm] = dict(receipt=receipt, state=doc["final"], weights=doc["weights"])
    matched(anchor, fits)
    return dict(archive, sources=sources, history=HISTORY, previous=PREVIOUS, inputs={"ordinary":INPUT},
                sizes={"ordinary":COUNT}, methods=list(METHODS), heads=heads, gaps=GAPS,
                probe=fits["varied"]["initial_logits"])


def local(lab):
    fit = lab/"spacing78/fit"
    folders = {k:fit/k for k in METHODS}
    for k, path in folders.items():
        receipt = fit/(k+".hashes")
        require(not receipt.is_symlink() and record(path, FILES) == receipt.read_bytes(), "Changed fit transfer")
    return seal(folders, lab/"spacing59.lock", lab/"results/spacing59-varied/training.json")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("lab", type=Path)
    lab = p.parse_args().lab
    require(not any((p/".git").exists() for p in (lab, *lab.resolve().parents)), "Use a private lab")
    body = dump(local(lab))
    out = lab/"spacing78/models.lock"
    with out.open("xb") as f:
        f.write(body)
    print(digest(out))
