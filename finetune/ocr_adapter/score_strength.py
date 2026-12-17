"""Verify 25 strength37 runs against stock and normal merge controls. Print aggregate results only."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import score_default35 as paired
import strength as runner
from score_default35 import marks, study, require

RUNNER = "412b5744c2dfe41f78c11af6c47c1c8b86bd308cab422a780383746f771943f5"
SCORER = "d3c35d08bdc44fa95d38d8a69565789a50617fd78552ce3bc63abd334c30abab"
ENDPOINTS = "b523f8719fb349f1c09f9dff07d2e17f8dce9936b3ed9ed7f1edbe23c796a682"


def training(root):
    """Bind the original report, historical verifier and the current merge code."""
    helpers = {name: runner.digest(sys.modules[name].__file__) for name in paired.HELPERS}
    require(runner.digest(runner.__file__) == RUNNER and runner.digest(paired.__file__) == SCORER
            and sha256(marks.canonical(helpers).encode()).hexdigest() == paired.CODE
            and runner.INPUTS == dict(study.DEV, contrast=study.CONTRAST), "unreviewed strength study code")
    runner.plan("bn", 0)
    path = root / "paired10-v1-full-train.json"
    require(runner.digest(path) == runner.TRAINING, "wrong original training report")
    train = study.training_report("paired10", "v1", "full", path, runner.ADAPTER)
    require(train["gpu_uuid_sha256"] == runner.DEVICE and train["report_sha256"] == runner.TRAINING
            and [m["targets"] for m in train["metrics"]] == [354671, 354671], "changed trained model")
    return dict(study="strength37", training=train, scorer_sha256=runner.digest(__file__),
                runner_sha256=RUNNER, comparison_sha256=SCORER, helper_sha256=paired.CODE,
                runtime=study.RUNTIME, manifests=runner.INPUTS, wording_pools=study.BN)


def receipt(folder, split, q):
    """Check immutable file hashes and recompute every fixed field of the merge record."""
    path = folder / "merge.json"
    raw = marks.read(path)
    obj = marks.parse(raw)
    a, b = (obj["proof"][k] for k in ("initial_sha256", "merged_sha256"))
    require(all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in (a, b))
            and (a == b) == (q == 0), "wrong projection fingerprints")
    proof = dict(runner.plan(split, q), initial_sha256=a, merged_sha256=b)
    files = {k: runner.digest(folder / k) for k in runner.FILES}
    require(raw == runner.encode(dict(proof=proof, files=files)), "wrong merge recipe or transferred file")
    return dict(proof=proof, files=files, merge_sha256=sha256(raw).hexdigest())


def validate_grid(root):
    """Fail before joining references if any replay differs or a coefficient changed across runs."""
    records, endpoints, weights = {}, {}, {}
    for q in runner.QUARTERS:
        for split in runner.INPUTS:
            key = f"q{q}-{split}"
            folder = root / ("strength37-" + key)
            entry = receipt(folder, split, q)
            records[q, split] = folder, entry
            if q in (0, 4):
                endpoints[key] = entry["files"]["predictions.jsonl"]
            proof = entry["proof"]
            require(proof["initial_sha256"] == weights.setdefault("q0", proof["initial_sha256"])
                    and proof["merged_sha256"] == weights.setdefault(f"q{q}", proof["merged_sha256"]),
                    "different parent or inconsistent merge across sources")
    require(len(set(weights.values())) == 5, "repeated merged state")
    require(sha256(marks.canonical(endpoints).encode()).hexdigest() == ENDPOINTS,
            "stock or full-merge predictions differ from historical controls")
    return records, weights


def inference(folder, entry, items, q):
    """Use the archived scoring contract, with two additional strength fields on each run."""
    timing, rows = study.inference(folder, items, "v1", runner.ADAPTER if q else None)
    meta = marks.parse(marks.read(folder / "summary.json"))
    batches = [marks.parse(b) for b in marks.read(folder / "batches.jsonl").splitlines()]
    keys = {"timestamp", "script_sha256", "input_sha256", "repo", "revision", "seed", "gpu_uuid", "dtype",
            "prompt", "text_attention", "vision_attention", "mrope_section", "decode", "batch_size",
            "load_seconds", "warmup", "empty", "truncated", "lora_quarter", "strength_sha256",
            *study.MEMORY, *study.RUNTIME, *study.bench.summarize(batches)}
    if q:
        keys.add("adapter_sha256")
    study.expect(meta, dict(lora_quarter=q, strength_sha256=sha256(runner.encode(entry["proof"])).hexdigest()))
    require(meta.keys() == keys and datetime.fromisoformat(meta["timestamp"]).utcoffset() == timedelta()
            and all(type(meta[k]) is int for k in ("seed", "empty", "truncated"))
            and marks.canonical(meta["mrope_section"]) == "[16, 24, 24]"
            and timing["gpu_uuid_sha256"] == runner.DEVICE, "changed runtime, device or merge summary")
    for b in [meta["warmup"], *batches]:
        require(b.keys() == {"n", "tokens", "padded_input_width", "seconds", "generate_seconds"}
                and all(type(b[k]) is int for k in ("n", "tokens", "padded_input_width")),
                "invalid inference counters")
    require(all(marks.canonical({k: r[k] for k in it}) == marks.canonical(it)
                and (r["tokens"] != 1 or not r["raw_hyp"]) for it, r in zip(items, rows, strict=True)),
            "incorrect manifest fields or EOS-only response")
    require(entry["files"] == {k: runner.digest(folder / k) for k in runner.FILES}
            and entry["merge_sha256"] == runner.digest(folder / "merge.json"), "changed verified evidence")
    return dict(timing, merge_sha256=entry["merge_sha256"], **{k: meta[k] for k in
                ("empty", "truncated", "generate_seconds", "batch_p50_seconds", "batch_p95_seconds")}), rows


def retention(patterns):
    """Count retained successes separately for each endpoint-defined reference population."""
    cohorts = {"11": "both", "00": "neither", "10": "stock_only", "01": "full_only"}
    result = {name: Counter(n=0, **{f"q{i}": 0 for i in runner.QUARTERS}) for name in cohorts.values()}
    for pattern, count in patterns.items():
        group = cohorts[pattern[0] + pattern[-1]]
        result[group].update(n=count, **{f"q{i}": int(bit) * count for i, bit in enumerate(pattern)})
    return dict(n=patterns.total(), patterns=patterns, endpoints=result)


def trajectories(split, samples, refs, fields=None):
    """One bit per strength, at the same position in every arm. Caps never earn a success."""
    def bits(values):
        return "".join("1" if ok else "0" for ok in values)

    normalize = marks.score.hn if split in ("bn", "bps") else study.norm
    counts = defaultdict(Counter)
    groups = defaultdict(dict)
    for i, ref in enumerate(refs):
        target = normalize(ref)
        flags = []
        for q in runner.QUARTERS:
            row = samples[q][i]
            flags.append(marks.events(target, normalize(row["hyp"]), row["truncated"]))
        key = "exact" if target else "blank_correct"
        hits = [v[key] for v in flags]
        counts[key][bits(hits)] += 1
        if "digit_exact" in flags[0]:
            for event in ("digit_exact", "digit_value"):
                counts[event][bits(v[event] for v in flags)] += 1
        if fields is not None:
            background, value, mode = fields[i]
            require(mode not in groups[background, value], "repeated view")
            groups[background, value][mode] = hits
            counts[mode][bits(hits)] += 1
    for modes in groups.values():
        require(set(modes) == set(study.field_contrast.MODES), "incomplete views")
        counts["all_four"][bits(all(view[q] for view in modes.values()) for q in runner.QUARTERS)] += 1
    return {k: retention(hist) for k, hist in counts.items()}


def legacy(split, rows, pools, fields):
    if split == "bn":
        return study.bn_counts(rows, pools)
    if split == "bps":
        return study.development.handwriting(rows, None)
    if split == "contrast":
        return study.field_contrast.compare(fields, rows)
    result = Counter()
    for row in rows:
        result.update(study.measure(row))
    return result


def compare(root, manifests):
    report = training(root)
    records, weights = validate_grid(root)
    require(set(manifests) == {*study.DEV, *study.BN}, "expected five development inputs and wording pools")
    items = {k: study.manifest(manifests[k], h) for k, h in study.DEV.items()}
    pools = study.wording_pools(manifests, items["bn"])
    items["contrast"], fields = study.matched_fields()
    require({k: len(rows) for k, rows in items.items()} == paired.SIZES, "incomplete development suite")
    arms, contrasts, paths = defaultdict(dict), defaultdict(dict), {}
    for split, expected in items.items():
        matched = split == "contrast"
        refs = (["" if mode == "blank" else value for _, value, mode in fields] if matched
                else [it["ref"] for it in expected])
        samples = {}
        for q in runner.QUARTERS:
            info, rows = inference(*records[q, split], expected, q)
            samples[q] = rows
            arms[f"q{q}"][split] = dict(info, legacy=legacy(split, rows, pools, fields))
        for a, b in combinations(runner.QUARTERS, 2):
            left, right = samples[a], samples[b]
            result = paired.paired(split, left, right, refs)
            if matched:
                result.update(paired.contrast(left, right, fields))
            contrasts[f"q{a}_vs_q{b}"][split] = result
        paths[split] = trajectories(split, samples, refs, fields if matched else None)
    return dict(report, weights=weights, endpoint_sha256=ENDPOINTS, arms=arms, paired=contrasts,
                trajectories=paths, coefficients={f"q{q}": q / 4 for q in runner.QUARTERS},
                inference=dict(prompt=study.bench.PROMPT, decode=study.bench.DECODE, batch_size=8,
                               dtype="torch.bfloat16", seed=study.bench.SEED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("results", type=Path)
    parser.add_argument("--verify-training", action="store_true")
    for name in ("bn-small", "bn-full", *study.DEV):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    paths = dict(small=args.bn_small, full=args.bn_full, **{k: getattr(args, k) for k in study.DEV})
    if args.verify_training:
        if any(paths.values()):
            parser.error("training verification takes no data paths")
        result = training(args.results)
    else:
        if not all(paths.values()):
            parser.error("supply both wording pools and four development manifests")
        result = compare(args.results, paths)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
