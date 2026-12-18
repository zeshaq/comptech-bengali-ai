"""Verify v1vision41 full training and the five paired development comparisons offline."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re

import score_strength as baseline
from score_strength import marks, paired, require, runner, study


PREFIX = dict(stock="verify08-v1-stock", text="paired10-v1-full", vision="v1vision41-full")
BASELINE = "4a190167f89e3b7363899af3e46d614aff927cafa32333572b243e8d4eb85bc8"
PREDICT = "a508bcc6d629051e2f57ef4ac2d6831cc5204b66a770a15c4fe7ee569326d705"
# All 30 historical files, including the run summaries and timing streams.
HISTORY = "8be30b677c350999ea816fb655ef65bc0d8264dfc7aaa46cf8e2668d4621c43b"
SCRIPTS = {"train.py": study.TRAINERS["vision12"], "adapter.py": study.VISION, "bench_ocr.py": study.UNTRIMMED}
QUARTERS = {"stock": 0, "text": 4}


def canonical_sha(value):
    return sha256(marks.canonical(value).encode()).hexdigest()


def vision_training(path, adapter, text):
    """The independent vision contract permits only this full v1 recipe."""
    require(isinstance(adapter, str) and re.fullmatch("[a-f0-9]{64}", adapter)
            and adapter != runner.ADAPTER, "expected independently measured distinct vision adapter SHA-256")
    raw = marks.read(path)
    report = marks.parse(raw)
    keys = ("repository", "base_revision", "seed", "epochs", "batch", "rank", "steps", "examples", "lr", "sources")
    fixed = dict({k: text[k] for k in keys}, adapter_sha256=adapter, scripts=SCRIPTS, vision_tail=True,
                 trainable=3096576)
    expected = {*fixed, *study.RUNTIME, *study.MEMORY, "gpu_uuid", "metrics", "seconds", "examples_per_second"}
    require(report.keys() == expected and marks.canonical({k: report[k] for k in fixed}) == marks.canonical(fixed),
            "unexpected training recipe, sources or adapter")
    require(study.device(report) == runner.DEVICE, "wrong training device")
    seconds = report["seconds"]
    require(study.number(seconds) and study.number(report["examples_per_second"])
            and math.isclose(report["examples_per_second"], 30984 / seconds), "invalid training time")
    metrics = report["metrics"]
    require(isinstance(metrics, list) and len(metrics) == 2, "expected two epochs")
    for index, epoch in enumerate(metrics, 1):
        require(isinstance(epoch, dict) and epoch.keys() ==
                {"epoch", "train_nll", "dev_nll", "targets", "paper_targets"}, "unexpected epoch fields")
        study.expect(epoch, dict(epoch=index, targets=354671, paper_targets=512))
        dev = epoch["dev_nll"]
        require(isinstance(dev, dict) and dev.keys() == {"bps", "bn", "paper"}
                and all(study.number(v, positive=False) for v in (epoch["train_nll"], *dev.values())),
                "invalid epoch losses")
    return dict(fixed, report_sha256=sha256(raw).hexdigest(), gpu_uuid_sha256=runner.DEVICE,
                **{k: report[k] for k in ("seconds", "examples_per_second", "metrics", *study.MEMORY)})


def training(root, adapter, *, controls_only=False):
    """Reuse strength37's locked text report and its scoring dependencies without changing its guards."""
    require(runner.digest(baseline.__file__) == BASELINE
            and runner.digest(Path(__file__).with_name("predict.py")) == PREDICT
            and runner.digest(Path(__file__).with_name("train.py")) == SCRIPTS["train.py"],
            "unreviewed training, prediction or comparison source")
    evidence = baseline.training(root)
    text = evidence["training"]
    roles = {"text": text}
    if controls_only:
        require(adapter is None, "control-only run does not take a vision digest")
    else:
        roles["vision"] = vision_training(root / (PREFIX["vision"] + "-train.json"), adapter, text)
    return dict(study="v1vision41-controls" if controls_only else "v1vision41", training=roles,
                scorer_sha256=runner.digest(__file__), predict_sha256=PREDICT, reference_scorer_sha256=BASELINE,
                comparison_sha256=evidence["comparison_sha256"], helper_sha256=evidence["helper_sha256"],
                manifests=evidence["manifests"], wording_pools=evidence["wording_pools"], runtime=study.RUNTIME)


def file_hashes(folder):
    return {key: runner.digest(folder / key) for key in runner.FILES}


def verify_history(evidence):
    """Strength37 commits to the original ten prediction streams by quarter and source."""
    expected = {f"q{q}-{name}" for q in QUARTERS.values() for name in runner.INPUTS}
    require(evidence.keys() == expected and canonical_sha(evidence) == HISTORY, "changed historical files")
    predictions = {key: info["predictions.jsonl"] for key, info in evidence.items()}
    require(canonical_sha(predictions) == baseline.ENDPOINTS, "changed historical prediction endpoints")


def inference(folder, items, adapter, files):
    info, rows = study.inference(folder, items, "v1", adapter)
    meta = marks.parse(marks.read(folder / "summary.json"))
    batches = [marks.parse(line) for line in marks.read(folder / "batches.jsonl").splitlines()]
    keys = {"timestamp", "script_sha256", "input_sha256", "repo", "revision", "seed", "gpu_uuid", "dtype",
            "prompt", "text_attention", "vision_attention", "mrope_section", "decode", "batch_size",
            "load_seconds", "warmup", "empty", "truncated", *study.MEMORY, *study.RUNTIME,
            *study.bench.summarize(batches)}
    if adapter:
        keys.add("adapter_sha256")
    require(meta.keys() == keys and info["gpu_uuid_sha256"] == runner.DEVICE
            and all(type(meta[k]) is int for k in ("empty", "truncated", "seed"))
            and datetime.fromisoformat(meta["timestamp"]).utcoffset() == timedelta()
            and marks.canonical(meta["decode"]) == marks.canonical(study.bench.DECODE)
            and marks.canonical(meta["mrope_section"]) == "[16, 24, 24]", "invalid device or inference settings")
    for b in [meta["warmup"], *batches]:
        require(b.keys() == {"n", "tokens", "padded_input_width", "seconds", "generate_seconds"}
                and all(type(b[k]) is int for k in ("n", "tokens", "padded_input_width")),
                "unexpected inference counters")
    require(all(marks.canonical({k: row[k] for k in item}) == marks.canonical(item)
                and (row["tokens"] > 1 or not row["raw_hyp"])
                for item, row in zip(items, rows, strict=True)), "changed metadata or EOS-only response")
    require(files == file_hashes(folder) and info["predictions_sha256"] == files["predictions.jsonl"],
            "inference records changed during verification")
    return dict(info, summary_sha256=files["summary.json"], batches_sha256=files["batches.jsonl"],
                **{k: meta[k] for k in ("empty", "truncated", "generate_seconds", "batch_p50_seconds",
                                        "batch_p95_seconds")}), rows


def bn_cohorts(left, right, pools):
    """Only aggregate counts leave this function. Preserve first appearance for the paired bootstrap."""
    groups = {"small_shared": [], "full_only": [], "neither": []}
    folders = {}
    for i, row in enumerate(left):
        ref = study.norm(row["ref"])
        cohort = "small_shared" if ref in pools["small"] else "full_only" if ref in pools["full"] else "neither"
        groups[cohort].append(i)
        folders.setdefault(row["writer"], []).append(i)
    require([len(ids) for ids in groups.values()] == [23, 31, 445] and len(folders) == 4,
            "changed wording or writer population")

    def subset(indices):
        a, b = ([stream[i] for i in indices] for stream in (left, right))
        return paired.paired("bn", a, b, [r["ref"] for r in a])

    by_folder = [subset(indices) for indices in folders.values()]
    edits = [s["positive_edits"] for s in by_folder]
    old, new = ([(i, dict(g_ref=e["g_ref"], g_err=e[key])) for i, e in enumerate(edits)]
                for key in ("control", "clean"))
    return dict(by_folder=by_folder, wording_by_pool={name: subset(indices) for name, indices in groups.items()},
                folder_ger_delta_95_pp=marks.score.paired_interval(old, new))


def compare(root, manifests, adapter, *, controls_only=False):
    report = training(root, adapter, controls_only=controls_only)
    roles = dict(stock=None, **{role: info["adapter_sha256"] for role, info in report["training"].items()})
    require(set(manifests) == {*study.DEV, *study.BN}, "expected both wording pools and four manifests")
    folders = {(r, m): root / (PREFIX[r] + "-" + m) for r in roles for m in runner.INPUTS}
    pins = {key: file_hashes(folder) for key, folder in folders.items()}
    verify_history({f"q{QUARTERS[r]}-{m}": pin for (r, m), pin in pins.items() if r in QUARTERS})
    data = {k: study.manifest(manifests[k], pin) for k, pin in study.DEV.items()}
    pools = study.wording_pools(manifests, data["bn"])
    data["contrast"], fields = study.matched_fields()
    require({k: len(records) for k, records in data.items()} == paired.SIZES, "incomplete development inputs")
    arms = {key: {} for key in roles}
    contrasts = {}
    for split, items in data.items():
        refs = (["" if mode == "blank" else value for _, value, mode in fields] if split == "contrast"
                else [r["ref"] for r in items])
        observations = {}
        for role, sha in roles.items():
            info, rows = inference(folders[role, split], items, sha, pins[role, split])
            arms[role][split] = dict(info, legacy=baseline.legacy(split, rows, pools, fields))
            observations[role] = rows
        for a, b in combinations(roles, 2):
            left, right = observations[a], observations[b]
            stats = paired.paired(split, left, right, refs)
            if split == "bn":
                stats.update(bn_cohorts(left, right, pools))
            if split == "contrast":
                stats.update(paired.contrast(left, right, fields))
            contrasts.setdefault(a + "_vs_" + b, {})[split] = stats
    return dict(report, history_sha256=HISTORY, endpoint_sha256=baseline.ENDPOINTS, arms=arms, paired=contrasts,
                inference=dict(prompt=study.bench.PROMPT, decode=study.bench.DECODE, batch_size=8,
                               dtype="torch.bfloat16", seed=study.bench.SEED))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("results", type=Path)
    parser.add_argument("--adapter-sha", help="independent v1vision41 adapter SHA-256 from the training host")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-training", action="store_true")
    action.add_argument("--verify-controls", action="store_true", help="reconstruct only stock and text controls")
    for name in ("bn-small", "bn-full", *study.DEV):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.verify_controls != (args.adapter_sha is None):
        parser.error("supply --adapter-sha for every check except --verify-controls")
    paths = dict(small=args.bn_small, full=args.bn_full, **{key: getattr(args, key) for key in study.DEV})
    if args.verify_training:
        if any(paths.values()):
            parser.error("training verification takes no input paths")
        report = training(args.results, args.adapter_sha)
    else:
        if not all(paths.values()):
            parser.error("supply both wording pools and all four development paths")
        report = compare(args.results, paths, args.adapter_sha, controls_only=args.verify_controls)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
