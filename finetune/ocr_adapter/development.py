"""Score fixed batch-8 development runs only, keeping blank probes separate."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from prepare import digest, records
from score import load_run, measure, summarize
from score_ocr_lines import measure as printed
from gcer import norm

SPLITS = {
    "6cf5893637c826e652644d28bafca7afcb2c0e101b1b0caa85bcf8ffb9d64cff": "bps",
    "a12a6fd40d01300e1cb82ca790d03e6f2186f73fab2da4f4308fc5d5cfacad6c": "bn",
    "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521": "bn-verified",
    "7228779cdeefbbb2dbdeba92b04e4fcb340bb66dd1259b1dcab578d1dfbfb2b3": "paper",
    "a2d0a196440ea28535cc462529ee91809bd39870b69eafdb3ff040e4bf124816": "print",
}


def shared_references(training, manifest):
    path = training / "manifest.jsonl"
    if digest(path) not in {
        "6e23883e82e5f4e10fbfb60e0d78ae85678045883ef734d8857af964084d91db",
        "4187f02ad4109b586652f641eb7ce6301119130cf17c7138ab28b65c02b97619",
    }:
        raise ValueError("expected verified BN training references")
    examples = list(records(path))
    for key in ("id", "writer", "image_sha256"):
        if {r[key] for r in examples} & {r[key] for r in manifest}:
            raise ValueError(f"BN development overlap in {key}")
    return {norm(r["ref"]) for r in examples}


def handwriting(rows, known):
    slices = defaultdict(list)
    authors = defaultdict(list)
    for row in rows:
        value = measure(row["ref"], row["hyp"])
        value.update(truncated=int(row["truncated"]), cap_g_err=value["g_err"] if row["truncated"] else 0)
        entry = row["writer"], value
        slices["all"].append(entry)
        if known is not None:
            group = "shared" if norm(row["ref"]) in known else "other"
            slices[group].append(entry)
            authors[row["writer"]].append(entry)
    counts = summarize(slices.pop("all"))
    if known is not None:
        counts["wording"] = {name: summarize(entries) for name, entries in slices.items()}
        # The four validation writer folders vary in size. Count each once for macro GER.
        rates = [sum(x["g_err"] for _, x in items) / sum(x["g_ref"] for _, x in items)
                 for items in authors.values()]
        counts["macro_writer_ger"] = round(100 * sum(rates) / len(rates), 3)
    return counts


def evaluate(source, runs, bn_training=None):
    split = SPLITS.get(digest(source / "manifest.jsonl"))
    if split is None:
        raise ValueError("expected frozen development manifest")
    manifest = list(records(source / "manifest.jsonl"))
    if bn_training and split != "bn-verified":
        raise ValueError("wording comparison requires verified BN validation")
    known = shared_references(bn_training, manifest) if bn_training else None
    for run in runs:
        meta, rows = load_run(run, manifest, allow_adapter=True, adapter_parents=("base", "v1"))
        if meta["batch_size"] != 8:
            raise ValueError("expected development run at batch eight")
        if split in ("paper", "print"):
            counts = Counter()
            for item in rows:
                counts.update(printed(item))
        else:
            counts = handwriting(rows, known)
            if bn_training:
                counts["wording_source"] = digest(bn_training / "manifest.jsonl")
        yield dict(run=run.name, split=split, parent=meta["revision"],
                   adapter=meta.get("adapter_sha256"), **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--bn-training", type=Path, help="fixed reference pool for shared-wording slices")
    args = parser.parse_args()
    for result in evaluate(args.source, args.runs, args.bn_training):
        print(json.dumps(result))
