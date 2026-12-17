"""CPU-only branch36 verification, paired outcomes and four-cell interaction on frozen development data."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

import score_default35 as paired
import study
from study import require
import vision_ablation as ab

LOCK = "3b7f04c11f73c401c007854faa2788aac48b8221a60b38bffc0f49a2b70f704c"
PAIRED = "d3c35d08bdc44fa95d38d8a69565789a50617fd78552ce3bc63abd334c30abab"
ROLES = tuple(ab.BRANCHES)
PAIRS = (("none", "text"), ("none", "visual"), ("text", "full"),
         ("visual", "full"), ("none", "full"), ("text", "visual"))
PREFIX = {"none": "verify08-base-stock", "full": "vision12-base-full"}
# Frozen historical (summary, predictions) SHA-256. No historical predictions are opened by this scorer.
ENDPOINTS = {
    "none": {
        "bn": ("11079b6af8951d8601f4293f0c3691d35b6b1d4c4a8f7488aac1d3bbf2a4f212",
                 "d3e8e41472973a9e7dbc02a463041e20afbec086aa0d2eee2a44ebc0d88b753d"),
        "bps": ("0673925313108077cc3d4dcd0f4c0321dd94e2d7250ad33e3deb12016f5407e8",
                 "c2fa5d59bd6287888645e017564cd871d4f3e2891a711fcf40b8afdabe33706a"),
        "print": ("faa971a70a6dae5ebbee3750345f8838c2b1fce5182769c3f322a7489988d384",
                 "bbf84935382dd111add22c57f45ebded820c86df636c69fb4c4455230845c1a7"),
        "paper": ("46c0e68cf671e2fc988d378d36fb6de19d726ac0c8e41adc6fe0d1f178790678",
                 "e0fb0ea248c16dd09d11db7c5ac115e2a5e8ee1a9c8c17a22d68cc348bb76536"),
        "contrast": ("a7a8c48e2d2537f9af82c4ad4e824697eed3cb78b313510ce0ed2c86a5a4d5ca",
                 "d3e5202b1651669cdd4b735481a04ab2fc425e225f1e02593c5d899f5ececfbc"),
    },
    "full": {
        "bn": ("a46db87e51fd48930f9c95ead7f5b4343ad2ed81a0662bb8a6ced3282dfa6eff",
                 "040dbf95e3860ae403bfbe52c71f6fd0d99793e4cd3932d90abd86c693f4c336"),
        "bps": ("f0e48d4edd6a07af7674c86730a0109b7830a6c51635e5c738f55d0467393f91",
                 "f918505b9054f32c007c78eb5fa67b7cc7e9df8e51e2bc1b371f038a141ba58b"),
        "print": ("50e541be0de559d1c4d4c55fac140d7e6d51e5f7d65c06f1400ec2030e8ed3dd",
                 "3697c075aa15188b50e804bcd9b8353e77e792c5f0f7d54b8fa9a093b52bff72"),
        "paper": ("534e247448af5bae2f52c343b38cc1ae74c674e7e9af4f5f5d12b19d4a7b84e5",
                 "3d7841038766b4197b21870e7aae0fcbf9fbe299f2ea569dba22f8cb9b26d62d"),
        "contrast": ("4e268108c18424f6df4563c559c4bcee38f6108e6617e4e9aeb3103b8ba227e1",
                 "973d20c6f2bed23df30e9aa8264aeaf5ee6ee65af74ede7b2742cabf20c2fdfa"),
    },
}
TIMING = ("n", "tokens", "empty", "truncated", "load_seconds", "seconds", "generate_seconds",
          "images_per_second", "tokens_per_second", "batch_p50_seconds", "batch_p95_seconds", *study.MEMORY)


def preflight(root, checksum):
    require(checksum == LOCK and study.digest(Path(paired.__file__)) == PAIRED, "wrong lock or paired scorer")
    helpers = {k: study.digest(Path(sys.modules[k].__file__)) for k in paired.HELPERS}
    require(ab.digest(paired.marks.canonical(helpers).encode()) == paired.CODE, "changed helper source")
    raw = paired.marks.read(root / "branch36-lock.json")
    require(ab.digest(raw) == checksum and raw == ab.pack(ab.lock_record(paired.marks.parse(raw)["tensors"])),
            "changed tensor inventory or runner")
    trained = study.training_report("vision12", "base", "full", root / "vision12-base-full-train.json", ab.ADAPTER)
    require(trained["report_sha256"] == ab.TRAINING and trained["gpu_uuid_sha256"] == ab.DEVICE,
            "changed joint training provenance")
    old = defaultdict(dict)
    for branch, prefix in PREFIX.items():
        for split, (summary, output) in ENDPOINTS[branch].items():
            meta = paired.reviewed(root / f"{prefix}-{split}" / "summary.json", summary)
            n, _, identity = ab.SPLITS[split]
            study.expect(meta, dict(repo=study.bench.MODELS["base"].repo, revision=ab.BASE,
                                    batch_size=8, n=n, input_sha256=identity, script_sha256=ab.BENCH))
            require(meta.get("adapter_sha256") == (ab.ADAPTER if branch == "full" else None), "wrong endpoint")
            old[branch][split] = dict(summary_sha256=summary, predictions_sha256=output,
                                      gpu_uuid_sha256=study.device(meta), **{k: meta[k] for k in TIMING})
    return dict(study="branch36", lock_sha256=checksum, training=trained, historical=old,
                scorer_sha256=study.digest(Path(__file__)), paired_sha256=PAIRED, helpers=helpers,
                runner_sha256=ab.digest(ab.read(Path(ab.__file__))), runtime=study.RUNTIME, order=ROLES,
                generation=dict(script_sha256=ab.BENCH, seed=study.bench.SEED, batch_size=8,
                                prompt=study.bench.PROMPT, decode=study.bench.DECODE, dtype="torch.bfloat16"))


class _Files:
    """Read the benchmark files in place. Do not create a stock-compatible summary."""

    def __init__(self, folder):
        self.folder = folder

    def __truediv__(self, name):
        return self.folder / ("branch-summary.json" if name == "summary.json" else name)


def inference(folder, items, branch, split):
    files = {"branch-summary.json", "predictions.jsonl", "batches.jsonl"}
    require(not folder.is_symlink() and {f.name for f in folder.iterdir()} == files | {"branch.json"},
            "incomplete branch evidence")
    raw = {name: paired.marks.read(folder / name) for name in files}
    receipt = paired.marks.read(folder / "branch.json")
    matrix = paired.marks.parse(receipt)["weights"]
    hashes = {name: ab.digest(value) for name, value in raw.items()}
    require(receipt == ab.pack(dict(weights=matrix, files=hashes)), "changed branch receipt or outputs")
    info = ab.profile(branch, split, LOCK, matrix)
    # Use the original validator on the actual branch summary and ordered predictions.
    checked = paired.marks.parse(raw["branch-summary.json"])
    batches = [paired.marks.parse(row) for row in raw["batches.jsonl"].splitlines()]
    predictions = [paired.marks.parse(row) for row in raw["predictions.jsonl"].splitlines()]
    summary, rows = study.load_run(_Files(folder), items, allow_adapter=True, adapter_parents=("base",))
    require(ab.pack(checked) == ab.pack(summary) and ab.pack(predictions) == ab.pack(rows),
            "run changed during verification")
    study.check_experiment(summary, rows, batches)
    n, _, identity = ab.SPLITS[split]
    study.expect(summary, dict(repo=study.bench.MODELS["base"].repo, revision=ab.BASE, batch_size=8,
                               seed=study.bench.SEED, n=n, adapter_sha256=ab.ADAPTER, input_sha256=identity,
                               script_sha256=ab.BENCH, dtype="torch.bfloat16"))
    keys = {"timestamp", "script_sha256", "input_sha256", "adapter_sha256", "repo", "revision", "seed",
            "gpu_uuid", "dtype", "prompt", "text_attention", "vision_attention", "mrope_section", "decode",
            "batch_size", "load_seconds", "warmup", "empty", "truncated", "vision_ablation",
            *study.MEMORY, *study.RUNTIME, *study.bench.summarize(batches)}
    require(summary.keys() == keys and ab.pack(summary["vision_ablation"]) == ab.pack(info)
            and study.device(summary) == ab.DEVICE and ab.pack(summary["mrope_section"]) == ab.pack([16, 24, 24])
            and datetime.fromisoformat(summary["timestamp"]).utcoffset() == timedelta()
            and type(summary["empty"]) is type(summary["truncated"]) is int
            and study.number(summary["load_seconds"]), "unexpected branch, model, device or settings")
    for batch in [*batches, summary["warmup"]]:
        require(batch.keys() == {"n", "tokens", "padded_input_width", "seconds", "generate_seconds"}
                and all(type(batch[k]) is int for k in ("n", "tokens", "padded_input_width"))
                and all(study.number(batch[k]) for k in ("seconds", "generate_seconds"))
                and batch["generate_seconds"] <= batch["seconds"], "unexpected batch evidence")
    keys = {"engine", "revision", "raw_hyp", "hyp", "tokens", "prompt_tokens", "truncated"}
    require(all(r.keys() == item.keys() | keys and ab.pack({k: r[k] for k in item}) == ab.pack(item)
                and (r["tokens"] != 1 or not r["raw_hyp"]) for r, item in zip(rows, items, strict=True)),
            "changed metadata, order or response")
    return dict(files=hashes, receipt_sha256=ab.digest(receipt), weights=info["sides"], input_sha256=identity,
                gpu_uuid_sha256=ab.DEVICE, **{k: summary[k] for k in TIMING}), rows


def factorial(counts, values, *, binary=True):
    """Accumulate signed differences at fixed denominators. Record every binary response pattern."""
    n, t, v, f = map(int, values)
    counts.update(n=1, none=n, text=t, visual=v, full=f, text_given_none=t-n, visual_given_none=v-n,
                  text_given_visual=f-v, visual_given_text=f-t, interaction=f-t-v+n)
    if binary:
        counts["pattern_" + "".join(map(str, (n, t, v, f)))] += 1


def interactions(name, samples, refs, fields=None):
    normalize = paired.marks.score.hn if name in ("bn", "bps") else study.norm
    groups, tables = defaultdict(list), defaultdict(lambda: defaultdict(Counter))
    for i, (ref, *rows) in enumerate(zip(refs, *(samples[b] for b in ROLES), strict=True)):
        target = normalize(ref)
        answers = [normalize(row["hyp"]) for row in rows]
        flags = [dict(paired.marks.events(target, text, row["truncated"]), **paired.safety(row, target, text))
                 for row, text in zip(rows, answers, strict=True)]
        parts = ["all"]
        if fields is not None:
            background, value, mode = fields[i]
            parts.append(mode)
            groups[background, value].append([item["exact" if target else "blank_correct"] for item in flags])
        for key in flags[0]:
            for part in parts:
                factorial(tables[part][key], [item[key] for item in flags])
        if target:
            gold = paired.marks.seg(target)
            edits = [paired.marks.levenshtein_ops(gold, paired.marks.seg(x))[0] for x in answers]
            for part in parts:
                factorial(tables[part]["grapheme_edits"], edits, binary=False)
                tables[part]["grapheme_edits"]["g_ref"] += len(gold)
    for group in groups.values():
        require(len(group) == 4, "incomplete matched group")
        factorial(tables["all"]["all_four_correct"], [all(column) for column in zip(*group, strict=True)])
    return tables


def consistent(arms):
    """Every split and branch must agree on the two physical endpoints and the selected matrices."""
    for side in ("text", "visual"):
        before = {r["weights"][side]["before"] for runs in arms.values() for r in runs.values()}
        joint = {r["weights"][side]["joint"] for runs in arms.values() for r in runs.values()}
        require(len(before) == len(joint) == 1 and before != joint, "changed stock or merged weights")
        for role, runs in arms.items():
            applied = {r["weights"][side]["applied"] for r in runs.values()}
            require(applied == (joint if side in ab.BRANCHES[role] else before), "incorrect active weights")


def endpoints(arms, historical):
    matches = defaultdict(dict)
    require(historical.keys() == PREFIX.keys()
            and all(entries.keys() == ab.SPLITS.keys() for entries in historical.values()), "missing endpoint")
    for role, entries in historical.items():
        for name, old in entries.items():
            fresh = arms[role][name]
            matches[role][name] = dict(identical=old["predictions_sha256"] == fresh["files"]["predictions.jsonl"],
                                       same_device=old["gpu_uuid_sha256"] == ab.DEVICE,
                                       delta={k: fresh[k]-old[k] for k in TIMING})
    return matches


def compare(root, manifests, checksum):
    report = preflight(root, checksum)
    items = {k: study.manifest(manifests[k], pin) for k, pin in study.DEV.items()}
    pools = study.wording_pools(manifests, items["bn"])
    refs = {k: [row["ref"] for row in entries] for k, entries in items.items()}
    items["contrast"], fields = study.matched_fields()
    refs["contrast"] = ["" if mode == "blank" else value for _, value, mode in fields]
    arms = {role: {} for role in ROLES}
    outcomes, joint, comparisons = defaultdict(dict), {}, defaultdict(dict)
    for name, entries in items.items():
        samples = {}
        for role in ROLES:
            path = root / f"branch36-{role}-{name}"
            arms[role][name], rows = inference(path, entries, role, name)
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
            outcomes[role][name] = legacy
        for a, b in PAIRS:
            result = paired.paired(name, samples[a], samples[b], refs[name])
            if name == "contrast":
                result.update(paired.contrast(samples[a], samples[b], fields))
            comparisons[a + "_vs_" + b][name] = result
        joint[name] = interactions(name, samples, refs[name], fields if name == "contrast" else None)
    consistent(arms)
    matches = endpoints(arms, report["historical"])
    eligible = all(m["identical"] for results in matches.values() for m in results.values())
    report.update(runs=arms, endpoints=matches, eligible=eligible)
    if eligible:
        report.update(legacy=outcomes, paired=comparisons, interactions=joint)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("results", type=Path)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--verify-lock", action="store_true")
    for key in ("bn-small", "bn-full", *study.DEV):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    paths = dict(small=args.bn_small, full=args.bn_full, **{k: getattr(args, k) for k in study.DEV})
    if args.verify_lock:
        if any(paths.values()):
            parser.error("lock verification takes no data paths")
        report = preflight(args.results, args.lock_sha256)
    else:
        if not all(paths.values()):
            parser.error("supply the four development and two training wording paths")
        report = compare(args.results, paths, args.lock_sha256)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    if not report.get("eligible", True):
        raise SystemExit("Endpoint mismatch. Branch effects withheld.")


if __name__ == "__main__":
    main()
