"""CPU replay of the paired marks26 v1 study on development inputs only.

Pass the parent of marks26-v1-{control,clean}-{train,bn,bps,print,paper,contrast}
and both independent adapter digests. --bpsfields adds the two -bpsfields
runs with the private 328-image development stage. Legacy arm counts keep
the original scoring rules. Paired exact, blank and digit successes require
uncapped responses. In each event, added means false to true from control
to clean and removed means true to false. Edits are clean minus control.
Digit comparisons keep order and leading zeros, ignoring separators.
The BPS line GER interval resamples whole development sheets.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import study
import train_marks as entry
from study import require
import bps_fields
import score
from gcer import norm, seg, levenshtein_ops

ENTRY = "5c1cab247ef457535aaa5e2f668d3607aae101cdbbb7147a3de4f8bc33eb3428"
STUDY = "f9166304f863c07d0fddfc3cdf26744225fa1ab0165a8b7ed9c602deaec8d1dd"
FIELDS = "6d7bf7c863bed0804e029f7dac594179e4874d179d526e7526d8232d0c5eb8e6"
FINAL = {"metrics", "seconds", "examples_per_second", "peak_allocated_mib", "peak_reserved_mib", "adapter_sha256"}


def verifier(arm):
    """Pin the archived trainer and change only the private verifier's BPS manifest."""
    source = Path(__file__).with_name("study.py")
    require(arm in ("control", "clean") and entry.digest(source) == STUDY
            and entry.digest(entry.__file__) == ENTRY, "unexpected arm, training entry or study verifier")
    spec = spec_from_file_location("_marks26_" + arm, source)
    check = module_from_spec(spec)
    spec.loader.exec_module(check)
    require(check.BPS == entry.MANIFESTS["control"] and check.DEV["bps"] == entry.DEV
            and entry.SCRIPTS == {"train.py": check.TRAINERS["fields11"], "adapter.py": check.TEXT,
                                 "bench_ocr.py": check.UNTRIMMED}, "wrong fields11 baseline")
    check.BPS = entry.MANIFESTS[arm]
    return check


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def read(path):
    require(not path.parent.is_symlink() and not path.is_symlink() and path.is_file(), "expected regular file")
    return path.read_bytes()


def parse(data):
    return json.loads(data, object_pairs_hook=study.unique_keys)


def validate_training(check, folder, arm, adapter):
    training = folder / "training.json"
    raw = read(training)
    receipt = parse(read(folder / "marks.json"))
    expected = entry.receipt(arm, sha256(raw).hexdigest(), adapter)
    require(canonical(receipt) == canonical(expected), "wrong marks26 receipt")
    local = folder / "adapter.safetensors"
    if local.exists() or local.is_symlink():
        require(sha256(read(local)).hexdigest() == adapter, "changed local adapter")
    config = read(folder / "config.json")
    report = parse(raw)
    require(canonical(parse(config)) == canonical({k: v for k, v in report.items() if k not in FINAL}),
            "changed training config")
    verified = check.training_report("fields11", "v1", "small", training, adapter)
    require(verified["report_sha256"] == receipt["training_sha256"]
            and [m["targets"] for m in verified["metrics"]] == [91942, 91942], "wrong training targets or report")
    return dict(receipt, config_sha256=sha256(config).hexdigest())


def outputs(path, verified):
    """Only reuse predictions with the byte identity already checked by study.inference."""
    raw = read(path / "predictions.jsonl")
    require(sha256(raw).hexdigest() == verified["predictions_sha256"], "changed predictions")
    summary, timings = read(path / "summary.json"), read(path / "batches.jsonl")
    meta = parse(summary)
    batches = [parse(line) for line in timings.splitlines()]
    counters = {"n", "tokens", "padded_input_width", "seconds", "generate_seconds"}
    keys = {"timestamp", "script_sha256", "input_sha256", "adapter_sha256", "repo", "revision", "seed",
            "gpu_uuid", "dtype", "prompt", "text_attention", "vision_attention", "mrope_section", "decode",
            "batch_size", "load_seconds", "warmup", "empty", "truncated", *study.MEMORY, *study.RUNTIME,
            *study.bench.summarize(batches)}
    require(meta.keys() == keys and type(meta["truncated"]) is int and type(meta["empty"]) is int
            and all(b.keys() == counters and all(type(b[k]) is int for k in ("n", "padded_input_width", "tokens"))
                    for b in [*batches, meta["warmup"]]), "unexpected inference counters")
    verified.update(summary_sha256=sha256(summary).hexdigest(), batches_sha256=sha256(timings).hexdigest())
    return [parse(line) for line in raw.splitlines()]


def verify_arm(root, arm, adapter, manifests, extra):
    check = verifier(arm)
    prefix = f"marks26-v1-{arm}-"
    train = root / (prefix + "train")
    receipt = validate_training(check, train, arm, adapter)
    paths = {k: root / (prefix + k) for k in (*check.DEV, "contrast")}
    result = check.verify("fields11", "v1", "small", paths, manifests, training=train / "training.json",
                          adapter_sha256=adapter)
    require(result["training"]["report_sha256"] == receipt["training_sha256"], "changed training report")
    result.update(study="marks26", marks=receipt)
    if extra:
        paths["bpsfields"] = root / (prefix + "bpsfields")
        timing, _ = check.inference(paths["bpsfields"], extra[0], "v1", adapter)
        require(timing["gpu_uuid_sha256"] == result["training"]["gpu_uuid_sha256"], "changed BPS fields device")
        result["bpsfields"] = timing
        result["manifests"].update(bpsfields=bps_fields.MANIFEST, bpsfields_refs=bps_fields.REFERENCES)
    return result, {k: outputs(path, result[k]) for k, path in paths.items()}


def events(target, text, capped):
    """Binary indicators. Caps, omissions and script-only changes are visible separately."""
    digits = "".join(c for c in target if c.isdecimal())
    seen = "".join(c for c in text if c.isdecimal())
    flags = dict(capped=capped, capped_match=capped and target == text, capped_empty=capped and not text)
    if not target:
        return dict(flags, blank_correct=not capped and not text, false_read=bool(text), blank_digits=bool(seen))
    flags.update(exact=not capped and target == text, omitted=not text)
    if not digits:
        return dict(flags, invented_digits=bool(seen))
    same = list(map(int, digits)) == list(map(int, seen))
    return dict(flags, digit_exact=not capped and digits == seen, digit_value=not capped and same,
                script_only=not capped and same and digits != seen, value_changed=not same,
                no_digits=not seen, fewer_digits=len(seen) < len(digits))


def paired(name, control, clean, refs):
    """Aggregate paired changes without returning any text, image or writer identities."""
    normalize = score.hn if name in ("bn", "bps") else norm
    totals = defaultdict(Counter)
    changed = Counter()
    errors = Counter()
    old, new = [], []
    for a, b, label in zip(control, clean, refs, strict=True):
        require(all(a[k] == b[k] for k in ("id", "image_sha256", "prompt_tokens")), "unpaired predictions")
        target, left, right = map(normalize, (label, a["hyp"], b["hyp"]))
        changed.update(n=1, raw=int(a["raw_hyp"] != b["raw_hyp"]), normalized=int(left != right))
        first, second = events(target, left, a["truncated"]), events(target, right, b["truncated"])
        for key, x in first.items():
            y = second[key]
            totals[key].update(n=1, control=int(x), clean=int(y), added=int(y and not x), removed=int(x and not y))
        if target:
            units = seg(target)
            x, y = (levenshtein_ops(units, seg(answer))[0] for answer in (left, right))
            errors.update(g_ref=len(units), control=x, clean=y, delta=y - x, improved=int(y < x), worse=int(y > x))
            if name == "bps":
                old.append((a["writer"], dict(g_ref=len(units), g_err=x)))
                new.append((b["writer"], dict(g_ref=len(units), g_err=y)))
    result = dict(changed=changed, events=totals, positive_edits=errors)
    if name == "bps":
        result["sheet_ger_delta_95_pp"] = score.paired_interval(old, new)
    return result


def compare(root, control_sha, clean_sha, manifests, bpsfields=None):
    require(entry.digest(bps_fields.__file__) == FIELDS, "unexpected BPS fields scorer")
    extra = bps_fields.load(bpsfields) if bpsfields else None
    control, left = verify_arm(root, "control", control_sha, manifests, extra)
    clean, right = verify_arm(root, "clean", clean_sha, manifests, extra)
    require(control["training"]["gpu_uuid_sha256"] == clean["training"]["gpu_uuid_sha256"],
            "different devices across arms")
    labels = {k: [row["ref"] for row in left[k]] for k in study.DEV}
    _, fields = study.matched_fields()
    labels["contrast"] = ["" if mode == "blank" else value for _, value, mode in fields]
    if extra:
        refs = extra[1]
        labels["bpsfields"] = [r["ref"] for r in refs]
        control["bpsfields"].update(bps_fields.score(refs, left["bpsfields"]))
        clean["bpsfields"].update(bps_fields.score(refs, right["bpsfields"], left["bpsfields"]))
    comparisons = {k: paired(k, left[k], right[k], values) for k, values in labels.items()}
    return dict(study="marks26", scorer_sha256=entry.digest(__file__), control=control, clean=clean,
                paired=comparisons, identical_adapters=control_sha == clean_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("results", type=Path)
    parser.add_argument("control_sha", help="independent control adapter SHA-256")
    parser.add_argument("clean_sha", help="independent cleaned adapter SHA-256")
    for name in ("bn-small", "bn-full", *study.DEV):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bpsfields", type=Path, help="private BPS fields development stage")
    args = parser.parse_args()
    paths = {k: getattr(args, k) for k in study.DEV}
    paths.update(small=args.bn_small, full=args.bn_full)
    report = compare(args.results, args.control_sha, args.clean_sha, paths, args.bpsfields)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
