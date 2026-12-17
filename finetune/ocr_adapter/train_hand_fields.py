"""Train v1 with handwritten numeral fields using the unmodified fields11 schedule.

Stage this entry point beside the three pinned 5237448 files. The only
override is the training paper manifest. No timings, losses or checkpoints
are rewritten. A separate receipt identifies the intervention.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

STUDY = "hand-fields20"
REVISION = "5237448d37fd78159b37f1141d74162005fbe8b6"
PRINTED = "4fed1d934f7932f5045d57dd2cdad2431955d0d732f20bf076bfb57e2b341542"
HAND = "5b3775227fd5d33508ef8b850b6c35b9d168800e898fa0c5532396204f256b3a"
SCRIPTS = {
    "train.py": "a74bcf5e4ca090f0ce6074578cdb9a52417b73636b5562fcac4967e2a34450ad",
    "adapter.py": "ecbb8a5b49bf1d3e00d69c3981740cc285c2b6eadaa4660770f243cf4d7c496b",
    "bench_ocr.py": "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7",
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def trainer():
    folder = Path(__file__).resolve().parent
    paths = [folder / "train.py", folder / "adapter.py", folder.parents[1] / "scripts/bench_ocr.py"]
    if any(p.is_symlink() or digest(p) != SCRIPTS[p.name] for p in paths):
        raise ValueError("stage the three frozen trainer sources at 5237448")
    import train
    if (train.FIELD_SHA != PRINTED or any(Path(m.__file__).resolve() != p
            for m, p in zip((train, train.adapter, train.bench), paths, strict=True))):
        raise ValueError("unexpected imported trainer, adapter or loader")
    return train


def receipt(size, training_sha256, adapter_sha256):
    return dict(study=STUDY, model="v1", size=size, schedule="fields11", revision=REVISION,
                scripts=SCRIPTS, entry_sha256=digest(__file__), original_fields_sha256=PRINTED,
                fields_sha256=HAND, training_sha256=training_sha256, adapter_sha256=adapter_sha256)


def run(args):
    if args.model != "v1" or not (args.fields and args.rehearsal):
        raise ValueError("requires v1, --fields and --rehearsal")
    if digest(args.data / "paper/train/manifest.jsonl") != HAND:
        raise ValueError("wrong hand fields manifest")
    train = trainer()
    try:
        train.FIELD_SHA = HAND
        train.run(args)
    finally:
        train.FIELD_SHA = PRINTED

    raw = (args.out / "training.json").read_bytes()
    report = json.loads(raw)
    adapter = digest(args.out / "adapter.safetensors")
    if (report["scripts"] != SCRIPTS or report["sources"][2][:3] != ["paper", "paper/train", HAND]
            or report["adapter_sha256"] != adapter):
        raise ValueError("unexpected training provenance")
    evidence = receipt("full" if args.full else "small", sha256(raw).hexdigest(), adapter)
    with (args.out / "hand_fields.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(evidence, sort_keys=True), file=stream)
    print(json.dumps(evidence))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("lab", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", choices=("v1",), required=True)
    parser.add_argument("--rehearsal", action="store_true", required=True)
    parser.add_argument("--fields", action="store_true", required=True)
    parser.add_argument("--full", action="store_true")
    return parser


if __name__ == "__main__":
    run(arguments().parse_args())
