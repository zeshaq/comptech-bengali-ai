"""Frozen CPU comparison of four fields11 training runs on the five development inputs."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import study
import score_training_marks as marks
from study import require

DEVICE = "b7d6f9bddca0881194b801a22075a2f8914f2fbb55d2eaaa2bc727b2b739abd1"
# Relative training file, reviewed report bytes, adapter SHA-256, optional strict receipt SHA-256.
PINS = {
    "serial": ("fields11-base-full-train.json",
               "390f1438cf5daee5a75e95388e89961b3962bc226ff46cf472f598596a1d972d",
               "69d56de23906cf605bcba89a8949755620d758551dbfa0fdd0cc645b72f518f1", None),
    "prefetch": ("prefetch11-base-full-train.json",
                 "219247dbff7d23c27be94618e393343f5c94193b5392e237d9b87312709edb12",
                 "516b35af3c423746d3aa8b432845d0411d72c92bc81320d40099eacde67de663", None),
    "sserial": ("strict24-serial/training.json",
                "1606008abe4d0bc95c0d18655ee588c565ab54156693e774721f123dad99c8ef",
                "9719c3d05984858985a8c5ed42939280f2dd7c62776bf6632908541d3138ad1f",
                "832a45dcaed7713b4cb978804c6418d2c4ec2bb90f285787cb9dfa13ed1fbdd0"),
    "sprefetch": ("strict24-prefetch/training.json",
                  "e188f4e1f31bbdd502628ad7f9ab123d177fe1a019a3d8dda0b8cbbbb4890009",
                  "7b3923bc2346f5afab7997ebb811618f673d5a5d0475bab097c6b0eb721c2f47",
                  "91caddbcaf09b63253561305471e3e7b9c4425fb22e61d8272e6182b7728cbab"),
}
# Frozen helper sources at 3ddc889. Only these CPU paths contribute to the scores.
HELPERS = ("study", "score_training_marks", "score", "development", "prepare", "gcer", "field_contrast",
           "score_ocr_lines", "hw_score", "bps_integrity", "bench_ocr")
CODE = "0109c8649afad9b58c53317529013b2a2b243b4d5e472c67d54a0f23f6d9c733"
STRICT = "8b5116a5968f3f0ce0e52527b7152fbffaeefc078168d53aa3cba27722b17380"
PROJECTIONS = "ccb1a5edb0c51a73bec90cc49ad581f3d5811c6b98299d12fdbcc5cfaeb859ec"
SIZES = dict(bn=499, bps=401, print=128, paper=96, contrast=192)
PAIRS = (("serial", "prefetch"), ("sserial", "sprefetch"), ("serial", "sserial"),
         ("prefetch", "sprefetch"), ("serial", "sprefetch"), ("prefetch", "sserial"))


def reviewed(path, expected):
    raw = marks.read(path)
    require(sha256(raw).hexdigest() == expected, "changed frozen training evidence")
    return marks.parse(raw)


def training(root):
    """Use fixed reports, including both prefetch reports that the serial-only study gate rejects."""
    helpers = {name: study.digest(Path(sys.modules[name].__file__)) for name in HELPERS}
    require(sha256(marks.canonical(helpers).encode()).hexdigest() == CODE, "changed scoring code")
    evidence = {}
    for role, (filename, stamp, adapter, strict) in PINS.items():
        path = root / filename
        report = reviewed(path, stamp)
        mode = "prefetch" if role.endswith("prefetch") else "serial"
        parent = study.bench.MODELS["base"]
        scripts = {"train.py": study.TRAINERS["fields11"], "bench_ocr.py": study.UNTRIMMED,
                   "adapter.py": study.TEXT}
        sources = [["bps", "train", study.BPS, "dev", study.DEV["bps"]],
                   ["bn", "rehearsal/train", study.BN["full"], "rehearsal/val", study.DEV["bn"]],
                   ["paper", "paper/train", study.FIELDS, "paper/dev", study.DEV["paper"]]]
        study.expect(report, dict(base_revision=parent.revision, repository=parent.repo, adapter_sha256=adapter,
                                  seed=1217, epochs=2, rank=16, batch=8, steps=3874, examples=15492,
                                  trainable=2506752, lr=.0002, scripts=scripts, sources=sources))
        study.expect(report["input_pipeline"], dict(mode=mode, script_sha256=study.SERIAL, torch_threads=4,
                                                    omp_threads="4", tokenizer_parallelism=None))
        require(study.device(report) == DEVICE and report["input_timing"]["order_sha256"] == study.SERIAL_ORDER
                and [(m["epoch"], m["targets"], m["paper_targets"]) for m in report["metrics"]]
                == [(1, 355383, 256), (2, 355383, 256)], "wrong training device, order or targets")
        if strict:
            record = reviewed(path.with_name("strict.json"), strict)
            study.expect(record, dict(mode=mode, audit=None))
            study.expect(record["files"], {"training.json": stamp, "adapter.safetensors": adapter})
            study.expect(record["profile"], dict(base_revision=parent.revision, gpu_uuid=report["gpu_uuid"],
                                                scripts={**scripts, "train_inputs.py": study.SERIAL},
                                                runner=PROJECTIONS, order=study.SERIAL_ORDER))
            study.expect(record["settings"], dict(strict=True, cudnn_benchmark=False, cudnn_deterministic=True,
                                                  workspace=":4096:8", script=STRICT, projections=PROJECTIONS))
        evidence[role] = dict(mode=mode, strict=bool(strict), adapter_sha256=adapter, training_sha256=stamp,
                              strict_sha256=strict, metrics=report["metrics"])
    require(evidence["sserial"]["metrics"] == evidence["sprefetch"]["metrics"]
            and evidence["serial"]["metrics"] != evidence["prefetch"]["metrics"], "changed training contrasts")
    return dict(study="default35", scorer_sha256=study.digest(Path(__file__)), helpers=helpers,
                gpu_uuid_sha256=DEVICE, order_sha256=study.SERIAL_ORDER, training=evidence,
                parent=study.bench.MODELS["base"].revision, runtime=study.RUNTIME)


def inference(folder, items, adapter):
    """Keep the ordinary batch-eight gate and recheck the three exact file digests."""
    files = ("summary.json", "batches.jsonl", "predictions.jsonl")
    stamps = {name.split(".")[0] + "_sha256": sha256(marks.read(folder / name)).hexdigest() for name in files}
    timing, rows = study.inference(folder, items, "base", adapter)
    original = marks.outputs(folder, timing)
    require(timing["gpu_uuid_sha256"] == DEVICE and all(timing[k] == v for k, v in stamps.items())
            and marks.canonical(original) == marks.canonical(rows), "changed device or prediction evidence")
    summary = marks.parse(marks.read(folder / files[0]))
    require(all(marks.canonical({k: row[k] for k in item}) == marks.canonical(item)
                for item, row in zip(items, rows, strict=True)), "changed reference metadata")
    require(datetime.fromisoformat(summary["timestamp"]).utcoffset() == timedelta()
            and type(summary["seed"]) is int and marks.canonical(summary["mrope_section"]) == "[16, 24, 24]"
            and all(r["tokens"] != 1 or not r["raw_hyp"] for r in rows), "unexpected timing or output metadata")
    return timing, rows


def verdict(total, left, right, same):
    """Five exclusive outcomes. A success is always uncapped."""
    total.update(n=1, both_right=int(left and right), gained=int(right and not left),
                 lost=int(left and not right), both_wrong_same=int(not left and not right and same),
                 both_wrong_different=int(not left and not right and not same))


def digits(text):
    return tuple(c for c in text if c.isdecimal())


def safety(row, target, answer):
    silent = not row["raw_hyp"] and row["tokens"] == 1
    events = dict(empty=not answer, eos_only=silent, whitespace_only=bool(row["raw_hyp"]) and not row["hyp"])
    if not target:
        events.update(blank_eos_only=silent, blank_alphanumeric=any(c.isalnum() for c in answer))
    want = tuple(map(int, digits(target)))
    if len(want) > 1 and want[0] == 0:
        events["dropped_leading_zero"] = tuple(map(int, digits(answer))) == want[1:]
    return events


def paired(name, left, right, refs):
    """Retain the established paired diagnostics, adding joint correctness and observable changes."""
    counts = marks.paired(name, left, right, refs)
    events = counts["events"]
    for item in events.values():
        item.update(left=item.pop("control"), right=item.pop("clean"))
    outcomes = defaultdict(Counter)
    changed = counts["changed"]
    normalize = marks.score.hn if name in ("bn", "bps") else study.norm
    for a, b, ref in zip(left, right, refs, strict=True):
        target, x, y = map(normalize, (ref, a["hyp"], b["hyp"]))
        raw, length, cap = (a[k] != b[k] for k in ("raw_hyp", "tokens", "truncated"))
        dx, dy = digits(x), digits(y)
        vx, vy = tuple(map(int, dx)), tuple(map(int, dy))
        changed.update(trimmed=int(a["hyp"] != b["hyp"]), length=int(length), cap=int(cap),
                       observable=int(raw or length or cap), raw_changed_same_normalized=int(raw and x == y),
                       digit_string=int(dx != dy), digit_values=int(vx != vy))
        ok_a, ok_b = not a["truncated"], not b["truncated"]
        verdict(outcomes["positive" if target else "blank"], ok_a and target == x, ok_b and target == y, x == y)
        want = tuple(map(int, digits(target)))
        if want:
            verdict(outcomes["digit_values"], ok_a and want == vx, ok_b and want == vy, vx == vy)
        before, after = safety(a, target, x), safety(b, target, y)
        if name in ("bn", "bps"):
            gold = Counter(target.replace(" ", ""))
            for text, flags in ((x, before), (y, after)):
                seen = Counter(text.replace(" ", ""))
                rate = (gold & seen).total() / max(1, gold.total(), seen.total())
                flags["low_overlap"] = bool(text) and rate < .30
        for event, first in before.items():
            last = after[event]
            events[event].update(n=1, left=int(first), right=int(last),
                                 added=int(last and not first), removed=int(first and not last))
    return dict(counts, outcomes=outcomes)


def contrast(left, right, fields):
    """Report changes by visibility and across the four views of the same invented field."""
    groups = defaultdict(dict)
    for i, (background, value, mode) in enumerate(fields):
        group = groups[background, value]
        require(mode in study.field_contrast.MODES and mode not in group, "repeated or unknown mode")
        group[mode] = i
    modes = {}
    matched = defaultdict(Counter)
    for mode in study.field_contrast.MODES:
        indices = [g[mode] for g in groups.values()]
        modes[mode] = paired("contrast", [left[i] for i in indices], [right[i] for i in indices],
                             ["" if mode == "blank" else fields[i][1] for i in indices])
    for (_, value), group in groups.items():
        def outcomes(rows):
            return {mode: not rows[i]["truncated"] and study.norm(rows[i]["hyp"]) ==
                    ("" if mode == "blank" else study.norm(value)) for mode, i in group.items()}
        a, b = outcomes(left), outcomes(right)
        # Group failures describe correctness patterns across modes, not predicted text.
        verdict(matched["all_four"], all(a.values()), all(b.values()), a == b)
        if a["normal"] and b["normal"]:
            for mode in ("faint", "small"):
                i = group[mode]
                same = study.norm(left[i]["hyp"]) == study.norm(right[i]["hyp"])
                verdict(matched["both_normal_exact_" + mode], a[mode], b[mode], same)
    return dict(by_mode=modes, matched=matched)


def compare(root, manifests):
    report = training(root)
    require(set(manifests) == {*study.DEV, *study.BN}, "expected frozen development and wording pools")
    items = {k: study.manifest(manifests[k], pin) for k, pin in study.DEV.items()}
    pools = study.wording_pools(manifests, items["bn"])
    refs = {k: [row["ref"] for row in entries] for k, entries in items.items()}
    items["contrast"], fields = study.matched_fields()
    refs["contrast"] = ["" if mode == "blank" else value for _, value, mode in fields]
    require({k: len(entries) for k, entries in items.items()} == SIZES, "incomplete development split")
    arms, comparisons = {role: {} for role in PINS}, defaultdict(dict)
    for name, entries in items.items():
        samples = {}
        for role in PINS:
            adapter = report["training"][role]["adapter_sha256"]
            timing, rows = inference(root / f"default35-{role}-{name}", entries, adapter)
            samples[role] = rows
            if name == "bn":
                legacy = study.bn_counts(rows, pools)
            elif name == "bps":
                legacy = study.development.handwriting(rows, None)
            elif name == "contrast":
                legacy = study.field_contrast.compare(fields, rows)
            else:
                legacy = Counter()
                for row in rows:
                    legacy.update(study.measure(row))
            arms[role][name] = dict(timing, legacy=legacy)
        for a, b in PAIRS:
            left, right = samples[a], samples[b]
            first, second = arms[a][name], arms[b][name]
            require(first["input_sha256"] == second["input_sha256"], "changed inputs across arms")
            result = paired(name, left, right, refs[name])
            result["same_prediction_bytes"] = first["predictions_sha256"] == second["predictions_sha256"]
            if name == "contrast":
                result.update(contrast(left, right, fields))
            comparisons[a + "_vs_" + b][name] = result
    return dict(report, arms=arms, paired=comparisons, manifests=dict(study.DEV, contrast=study.CONTRAST),
                bn_pools=study.BN, inference=dict(script_sha256=study.UNTRIMMED, batch_size=8, dtype="torch.bfloat16",
                                                  prompt=study.bench.PROMPT, decode=study.bench.DECODE,
                                                  seed=study.bench.SEED))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("results", type=Path)
    parser.add_argument("--verify-training", action="store_true", help="verify only the six fixed training records")
    for key in ("bn-small", "bn-full", *study.DEV):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    paths = dict(small=args.bn_small, full=args.bn_full, **{k: getattr(args, k) for k in study.DEV})
    if args.verify_training:
        if any(paths.values()):
            parser.error("training verification takes no data paths")
        result = training(args.results)
    else:
        if not all(paths.values()):
            parser.error("supply both wording pools and all four development manifests")
        result = compare(args.results, paths)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
