"""Reproduce the blind review decisions, then reconcile all baseline counts against study 78."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __package__:
    from . import print_review81_decisions as blind, print_review81_metrics as measures
else:
    import print_review81_decisions as blind
    import print_review81_metrics as measures

check, digest, dump = blind.check, blind.digest, blind.dump


def sources():
    files = (Path(__file__), Path(blind.__file__), Path(measures.__file__))
    check(all(p.resolve().parent == files[0].resolve().parent for p in files), "Different reviewer")
    return {p.name: digest(p) for p in files}


def evidence(path, pin):
    check(not path.is_symlink() and path.is_file(), "Missing or indirect evidence")
    data = path.read_bytes()
    check(sha256(data).hexdigest() == pin, "Wrong receipt")
    parsed = json.loads(data)
    check(dump(parsed) == data, "Noncanonical receipt")
    return parsed


def cross_check(proof, earlier, result):
    """Compare serialized values so a count of one cannot be replaced with true."""
    expected = dict(zip(blind.lock.SEEDS, proof["hosts"], strict=True))
    check(earlier["source_pin"] == proof["program"] == blind.PROGRAM and
          earlier["sources_sha256"] == blind.study.sources() and earlier["lock"] == proof["models"] and
          dump(earlier["host"]) == dump(expected) and earlier["stage"] == result["stage"] == measures.study.PACK
          and earlier["sources"] == result["sources"] == 256 and
          dump(earlier["predictions"]) == dump(result["predictions"]), "Different study 78 observations")
    original = earlier["methods"][blind.ARM]
    expected = dict(geometry=original["geometry"], readings=original["seeds"][str(blind.SEED)])
    check(dump(expected) == dump(result["baseline"]), "Study 78 baseline disagrees")


def score(lab, decision_pin, spacing_pin, source):
    code = sources()
    check(sha256(dump(code)).hexdigest() == source and tuple(blind.POLICIES) == measures.RULES,
          "Changed scoring program or methods")
    blind.metrics.panel.private(lab/"spacing78", True)
    # Replay on anonymous evidence before opening either the label set or any labeled scores.
    decisions, paths, pins = blind.verified(lab, decision_pin)
    proof = evidence(lab/"spacing78/review81.lock", decision_pin)
    earlier = evidence(lab/"scores/spacing78.json", spacing_pin)
    result = measures.score(lab/"panel78-dev", paths, pins, decisions)
    cross_check(proof, earlier, result)
    check(sources() == code and blind.study.source_pin() == blind.PROGRAM and
          sha256(dump(decisions)).hexdigest() == proof["decisions"], "Scoring or decision drift")
    return dict(result, decision_pin=decision_pin, proof=proof, spacing_pin=spacing_pin,
                sources_sha256=code, source_pin=source)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--spacing", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.lab, args.decision, args.spacing, args.source), sort_keys=True, allow_nan=False))
