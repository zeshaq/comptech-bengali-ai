"""Descriptive check for common high-scoring errors on the closed padding panel."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

if __package__:
    from . import field_padding_study as trial
else:
    import field_padding_study as trial

OFFICIAL = "de95bee1369d035758d9b1a8ec6b39454a7bcce511941c0d26f3c2a844726f64"
MINIMUM = Decimal("0.99")


def tally(refs, streams):
    """One vote per required seed, one observation per input. A shared blank is no claim."""
    check = trial.check
    check(streams.keys() == set(trial.m.SEEDS), "Expected exactly the original seeds")
    counts, failed = Counter(), Counter()
    for ref, *values in zip(refs, *(streams[s] for s in trial.m.SEEDS), strict=True):
        counts["inputs"] += 1
        if len({v[0] for v in values}) != 1 or not values[0][0]:
            continue
        counts["identical_nonempty"] += 1
        if any(min(ctc, gate) < MINIMUM for _, ctc, gate in values):
            continue
        counts["high"] += 1
        if ref["kind"] == "digits" and ref["label"] == values[0][0]:
            counts["correct"] += 1
        else:
            failed[ref["kind"]] += 1
    check(counts["correct"]+failed.total() == counts["high"], "Lost agreement")
    return dict(counts, wrong=failed.total(), wrong_by_kind=dict(failed))


def score(lab):
    official = lab/"scores/hand55.json"
    trial.check(trial.old.digest(official) == OFFICIAL, "Different development record")
    data = json.loads(official.read_bytes())
    items, refs = trial.m.panel.load(lab/"hand50-dev")
    metadata, _, modes = trial.read(lab, items, refs)
    trial.check(all(data["reads"][str(k)]["host"] == r["host"] for k, r in metadata.items()),
                "Different observer file")
    return dict(record=OFFICIAL, minimum=str(MINIMUM),
                modes={name:tally(refs, arm["intruder"]) for name, arm in modes.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    print(json.dumps(score(parser.parse_args().lab), sort_keys=True, allow_nan=False))
