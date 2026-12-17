"""Verify the v1 hand-fields20 receipt and all five development runs on CPU."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import train_hand_fields as entry

TRAIN_ENTRY = "3e2665f85196795d6ab41838b1abb0a1bac6887b90660758d86968e92eb83a62"
SCORER = "f9166304f863c07d0fddfc3cdf26744225fa1ab0165a8b7ed9c602deaec8d1dd"


def verifier():
    """Keep the historical verifier's globals and printed-fields evidence isolated."""
    source = Path(__file__).with_name("study.py")
    if entry.digest(source) != SCORER or entry.digest(entry.__file__) != TRAIN_ENTRY:
        raise ValueError("unexpected study verifier or trainer entry point")
    spec = spec_from_file_location("_hand_fields_study", source)
    study = module_from_spec(spec)
    spec.loader.exec_module(study)
    if study.FIELDS != entry.PRINTED or study.TRAINERS["fields11"] != entry.SCRIPTS["train.py"]:
        raise ValueError("unexpected original training recipe")
    study.FIELDS = entry.HAND
    return study


def verify(size, runs, manifests, *, training, adapter_sha256):
    stage = verifier()
    training = Path(training)
    evidence = training.with_name("hand_fields.json").read_bytes()
    actual = json.loads(evidence, object_pairs_hook=stage.unique_keys)
    expected = entry.receipt(size, entry.digest(training), adapter_sha256)
    if actual != expected:
        raise ValueError("mismatched hand fields receipt")
    result = stage.verify("fields11", "v1", size, runs, manifests,
                          training=training, adapter_sha256=adapter_sha256)
    if result["training"]["report_sha256"] != actual["training_sha256"]:
        raise ValueError("training report changed during verification")
    return dict(result, study=entry.STUDY, hand_fields=actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--study", choices=(entry.STUDY,), default=entry.STUDY)
    parser.add_argument("--model", choices=("v1",), default="v1")
    parser.add_argument("--size", choices=("small", "full"), required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--adapter-sha256", required=True, help="independently measured adapter digest")
    for key in ("bn-small", "bn-full", "contrast"):
        parser.add_argument("--" + key, type=Path, required=True)
    kinds = ("bn", "bps", "print", "paper")
    for key in kinds:
        parser.add_argument("--" + key, nargs=2, type=Path, required=True, metavar=("MANIFEST", "RUN"))
    args = parser.parse_args()
    manifests = {k: getattr(args, k)[0] for k in kinds}
    manifests.update(small=args.bn_small, full=args.bn_full)
    runs = {k: getattr(args, k)[1] for k in kinds}
    runs["contrast"] = args.contrast
    result = verify(args.size, runs, manifests, training=args.training, adapter_sha256=args.adapter_sha256)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
