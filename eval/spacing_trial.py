"""Score all five spacing treatments, with geometry verified on the CPU before joining references."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
import math
import os
from pathlib import Path

import boundary_trial as trial
from boundary_trial import digest, ev, pack, parse, private, read, require, write
import cut_trial
import benchmark_lines
import relative_spacing
import robust_ink


STAGE = "d341b7fd6e9c7699187aa76cf3c8fc744cb4ba5269edf290e4906989c6c9c509"
DEVICE = "e63a04a49530fdf3c285d1d83a16455aebba9777da19fe198db9d474664ac42e"
ARMS = ("parent", "narrow", "relative", "local", "context")
SOURCES = {
    **cut_trial.SCRIPTS,
    "cut_training_data.py": "5ddb11bb21d80ba8e0f1e4b551c3b57fa7b9d49dca1e77b36c31b869bdc356ae",
    "line_training_data.py": "005cb5c21d94a56a572ee8442affbc0281b8978b456f680893850e8d53f6bb87",
    "line_context.py": "cc7bce2c2333aa82384136daedbab5aa14371797b90b7e2a2ecc2d8e35e0d0d4",
    "train_context.py": "eda99baa073ecfeedee1093bb2c2c3c4d9d7ec59feeb4defbe37c04bd56781de",
    "relative_spacing.py": "a5a826b13e6d462689f5dd9cc692cde1f7a4031a69eb6994965988e49f34cb8e",
    "line_pipeline.py": "716370e802c85120740502ab0aae4dd205a538bc0f4945ea9bf04d949f84eb69",
    "observe_spacing.py": "e944ef5a4e54a333e786282b6128fe55499301d44e90363d8c8452529f01f3a2",
}
LEARNED = {
    "local": dict(report="46d6b6287ae2fbc5815c3545035a7dc0026acab4495a184c546b905221bdabc8",
                  weights="475957a038be60762781b6103d7b355d235708297733c0e4cf0422aeaf502158",
                  state="802a4092d1257083463b335b96ad607e3ec94f2dd713c5b4e623c61550c158d7"),
    "context": dict(report="225745f6c0c4e2d527f4b0c828fffda4ce343cfd4c6e632cae1c22f31f8cddb6",
                    weights="52ce39ea044b279b943a8b82ddd8c512585ffdbe95e8658acfceec99d51bc3ee",
                    state="6b7ca80ef4263fcee682304733a6e0e4cace3b9fae5dd3d4cd0dd891d608c184"),
}
CONTROLS = {"parent": "500651aca7d7d0605bdbdc24493dadadbba3a70c84f84668b70aaa4542fa9de6",
            "narrow": "c3a90cfe9748bb0e64148227ae73bab06bc9f1afc3e806714182e6e95cb79449"}


def source_lock():
    require(all(digest(read(trial.PRINTED / key)) == h for key, h in SOURCES.items()), "Changed inference code")
    helpers = {Path(p).name: digest(read(Path(p))) for p in
               (__file__, benchmark_lines.__file__, trial.__file__, ev.__file__, cut_trial.__file__,
                trial.collector.__file__)}
    require(helpers["boundary_trial.py"] == cut_trial.PIN and
            helpers["cut_trial.py"] == "33f3892ee60348c60c456386ffe58e3f69402f14da1266c85ca1d87c3663114b"
            and helpers["printed_evidence.py"] == "75b9d83b40c6702fc10a3a64f2ba2c36299db57574068e8f487c3eadc5a9ffd8"
            and helpers["benchmark_lines.py"] == "bdc118670f5c0701f88a57250f2c940eeedff577fea5215ef1819590efa5e5ca",
            "Changed evaluator")
    return helpers


def training(runs):
    records = []
    for arm, proof in LEARNED.items():
        folder = runs / ("context40-" + arm)
        private(folder)
        raw = read(folder / "training.json")
        obj = parse(raw)
        config, metrics = obj["config"], obj["metrics"]
        require(digest(raw) == proof["report"] and digest(read(folder / "context.safetensors")) == proof["weights"]
                and obj["final"] == proof["state"] and config["arm"] == arm and obj["weights"] == proof["weights"]
                and read(folder / "config.json") == pack(config) and config["trainable"] == 157249
                and config["narrow"] == cut_trial.HEADS["narrow"] and config["reader"] == cut_trial.READER
                and digest(obj["gpu"].encode()) == DEVICE and obj["strict"] and not obj["tf32"]
                and metrics["tokens_per_epoch"] == 1072137 and metrics["positives_per_epoch"] == 172032
                and metrics["steps"] == 3472, "Unexpected training run")
        records.append(pack((dict(config, arm="paired"), obj["evidence"], metrics["order"])))
    require(len(set(records)) == 1, "Training samples, features, initial state or order differ")


def inputs(stage, split):
    private(stage)
    private(stage/split)
    folder = stage/split/"inputs"
    private(folder)
    raw = read(stage/"summary.json")
    pin = trial.STAGE if split == "dev" else STAGE
    require(digest(raw) == pin, "Unknown source split")
    cfg = parse(raw)["splits"][split]
    raw = read(folder/"manifest.jsonl")
    require(digest(raw) == cfg["inputs_sha256"], "Unexpected manifest")
    items = list(map(parse, raw.splitlines()))
    require(len(items) == len({x["id"] for x in items}) == cfg["images"]
            and all(x.keys() == set(ev.IDENTITY) for x in items), "Unblinded or malformed inputs")
    return pin, cfg, items


def settings(arm, split, cfg):
    require(arm in ARMS and split in ("dev", "fit", "test"), "Unknown split or arm")
    return dict(tag="printed-spacing-1", arm=arm, split=split, scripts=SOURCES,
                n=cfg["images"], batch=32, input_sha256=cfg["inputs_sha256"], mask="robust",
                parent=trial.collector.CHECKPOINT, reader=cut_trial.READER, learned=LEARNED.get(arm),
                narrow=None if arm == "parent" else cut_trial.HEADS["narrow"],
                seed=1217, cut_threshold=0, score_kind="ctc", gap_batch=1024, word_batch=192,
                gpu_name="NVIDIA L40S", torch="2.8.0+cu128", cuda="12.8", cudnn_benchmark=False,
                cudnn_tf32=True, matmul_tf32=False)


def check_summary(info, arm, split, cfg, order):
    expected = settings(arm, split, cfg)
    require(pack({k: info[k] for k in expected}) == pack(expected)
            and digest(info["gpu"].encode()) == DEVICE, "Changed decision method or device")
    p = info["profile"]
    benchmark_lines.check_profile(p, "prefetch", cfg["images"], order)
    times = sorted(p["batch_seconds"])
    require(all(p[k] == info[k] for k in ("seconds", "lines_s"))
            and all(times[math.ceil(len(times)*q)-1] == info[key]
                    for q, key in ((.50, "batch_p50"), (.95, "batch_p95")))
            and 0 < info["setup_seconds"] < math.inf
            and 0 < info["peak_allocated_mib"] <= info["peak_reserved_mib"] < math.inf, "Invalid clock or memory")
    if split == "dev" and arm in CONTROLS:
        require(info["observations_sha256"] == CONTROLS[arm], "Control drift")


def seal(stage, runs, split):
    helpers = source_lock()
    private(runs)
    training(runs)
    pin, cfg, items = inputs(stage, split)
    order = digest(pack(dict(batch=32, items=items)))
    previous, summaries = None, {}
    for arm in ARMS:
        folder = runs / f"spacing40-{split}-{arm}"
        private(folder)
        raw = read(folder/"summary.json")
        data = parse(raw)
        require(pack(data) == raw, "Changed summary encoding")
        check_summary(data, arm, split, cfg, order)
        timestamp = datetime.fromisoformat(data["timestamp"])
        require(previous is None or previous < timestamp, "Incorrect arm chronology")
        previous = timestamp
        summaries[arm] = digest(raw)
    return dict(stage=pin, split=split, helpers=helpers, summaries=summaries)


def observations(folder, path, items, pin, reference):
    raw = read(folder/"summary.json")
    require(digest(raw) == pin, "Changed summary")
    info = parse(raw)
    raw = read(folder/"observations.jsonl")
    require(info["observations_sha256"] == digest(raw), "Changed observations")
    projected, rows = [], []
    for i, (item, line) in enumerate(zip(items, raw.splitlines(keepends=True), strict=True)):
        row = parse(line)
        require(line == pack(row) and all(ev.valid_word(w, item["width"], item["height"]) for w in row["words"]),
                "Malformed reading")
        robust_ink.measured(read(path/item["img"]), item, row)
        if reference is not None:
            require(cut_trial.mask_signature(row) == cut_trial.mask_signature(reference[i]),
                    "Head changed the foreground")
        rows.append(row)
        projected.append(pack(dict(item, words=row["words"])))
    require(info["n"] == len(rows) and info["regions"] == sum(len(r["words"]) for r in rows)
            and info["gaps"] == sum(len(r["gaps"]) for r in rows)
            and info["predictions_sha256"] == digest(b"".join(projected)), "Missing or changed predictions")
    keys = ("gaps", "regions", "seconds", "lines_s", "batch_p50", "batch_p95", "peak_allocated_mib",
            "peak_reserved_mib", "observations_sha256", "predictions_sha256")
    return rows, {k: info[k] for k in keys}


def verify_routes(records):
    """Every routed logit must come from the recorded decision of one specific head."""
    for parent, narrow, routed in zip(*(records[k] for k in ("parent", "narrow", "relative")), strict=True):
        gaps = [(a, b) for a, b, _ in parent["gaps"]]
        scores = relative_spacing.route(parent["extent"], gaps, [s for a, b, s in parent["gaps"]],
                                        [s for a, b, s in narrow["gaps"]])
        require(pack(scores) == pack([s for a, b, s in routed["gaps"]]), "Routed output differs from controls")


def strata(refs, scores):
    groups = defaultdict(Counter)
    for ref, (counts, _) in zip(refs, scores, strict=True):
        size = len(ref["words"])
        groups[f"length/{size}"].update(counts)
        groups[f"tone/{ref['tone']}"].update(counts)
        if size >= 2:
            groups["multi/"+ref["spacing"]].update(counts)
        if size >= 3:
            groups["paired/"+ref["spacing"]].update(counts)
    return {key: ev.summary(group) for key, group in groups.items()}


def evaluate(stage, runs, receipt):
    split = receipt["split"]
    _, cfg, items = inputs(stage, split)
    records, timing = {}, {}
    for arm in ARMS:
        records[arm], timing[arm] = observations(runs/f"spacing40-{split}-{arm}", stage/split/"inputs", items,
                                                 receipt["summaries"][arm], records.get("parent"))
    verify_routes(records)
    raw = read(stage/split/"manifest.jsonl")
    require(digest(raw) == cfg["manifest_sha256"], "Changed references")
    refs = list(map(parse, raw.splitlines()))
    require(all(item == {k: ref[k] for k in ev.IDENTITY} for ref, item in zip(refs, items, strict=True))
            and len({r["group"] for r in refs}) == cfg["groups"], "Changed identity or sampling units")
    metrics, scores, boxes = {}, {}, {}
    for arm in ARMS:
        rows = records.pop(arm)
        metrics[arm], scores[arm] = trial.summarize(refs, rows)
        metrics[arm].update(strata(refs, scores[arm]))
        boxes[arm] = [{tuple(w["box"]): w["text"] for w in row["words"]} for row in rows]
        total = metrics[arm]["all"]
        require(total["gold"] == cfg["words"] and total["blank"] == cfg["blanks"]
                and total["emitted"] == timing[arm]["regions"] and total["emitted"] ==
                total["cuts"] + total["positive"] - total["no_mask"] + total["blank_regions"],
                "Unaccounted population")
    changes = {}
    for a, b in combinations(ARMS, 2):
        delta = trial.paired(refs, scores[a], scores[b])
        delta["shared_boxes"] = cut_trial.shared(refs, boxes[a], boxes[b])
        changes[b+"_minus_"+a] = delta
    return dict(receipt=receipt, timing=timing, metrics=metrics, comparisons=changes)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("seal", "score"))
    parser.add_argument("split", choices=("dev", "fit", "test"))
    for key in ("stage", "runs", "lock"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--lock-sha")
    args = parser.parse_args()
    private(args.lock.parent)
    receipt = seal(args.stage, args.runs, args.split)
    blob = pack(receipt)
    if args.action == "seal":
        require(not args.lock_sha, "Provide a fresh lock path")
        write(args.lock, blob)
        print(digest(blob))
    else:
        require(digest(blob) == args.lock_sha and read(args.lock) == blob, "Unknown comparison lock")
        print(pack(evaluate(args.stage, args.runs, receipt)).decode(), end="")
