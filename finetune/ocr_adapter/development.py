"""Score fixed batch-8 development runs only, keeping blank probes separate."""
import argparse
from collections import Counter
import json
from pathlib import Path

from prepare import digest, records
from score import load_run, measure, summarize
from score_ocr_lines import measure as printed

SPLITS = {
    "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff": "bps",
    "a12a6fd40d01300e1cb82ca790d03e6f2186f73fab2da4f4308fc5d5cfacad6c": "bn",
    "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521": "bn-verified",
    "7228779cdeefbbb2dbdeba92b04e4fcb340bb66dd1259b1dcab578d1dfbfb2b3": "paper",
    "a2d0a196440ea28535cc462529ee91809bd39870b69eafdb3ff040e4bf124816": "print",
}


def evaluate(source, runs):
    split = SPLITS.get(digest(source / "manifest.jsonl"))
    if split is None:
        raise ValueError("expected frozen development manifest")
    manifest = list(records(source / "manifest.jsonl"))
    for run in runs:
        meta, rows = load_run(run, manifest, allow_adapter=True, adapter_parents=("base", "v1"))
        if meta["batch_size"] != 8:
            raise ValueError("expected development run at batch eight")
        if split in ("paper", "print"):
            counts = Counter()
            for item in rows:
                counts.update(printed(item))
        else:
            counts = summarize([(r["writer"], measure(r["ref"], r["hyp"])) for r in rows])
            counts["truncated"] = meta["truncated"]
        yield dict(run=run.name, split=split, parent=meta["revision"],
                   adapter=meta.get("adapter_sha256"), **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    for result in evaluate(args.source, args.runs):
        print(json.dumps(result))
