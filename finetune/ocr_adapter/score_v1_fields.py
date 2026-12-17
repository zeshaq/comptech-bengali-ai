"""Offline v1fields44 development comparison of vision adaptation and printed field rehearsal."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re

import score_v1_vision as vision
from score_v1_vision import baseline, marks, paired, require, runner, study

VISION_SCORER = "891c552936a1084a14e18b44580acc069b41143c37306f890ef99dd4012b8b78"
FIELDS_TRAIN = "f259a6a0ea28f052cb7abf852a1cd483c9cfdc251f875717c419fe34931f3c45"
FIELDS_ADAPTER = "a53e993b18b8a92a49214159a46c77c72951a85ff92bf355ef13d5f83c7b91be"
# All three files in each of the ten original paired10 and fields11 development runs.
HISTORY = "a411b0c4ca337d2cfa7a161069705e9a7bcc48f149bd74f4315d797c1c7688b2"
PREFIX = dict(text=vision.PREFIX["text"], fields="fields11-v1-full",
              vision=vision.PREFIX["vision"], vision_fields="v1fields44-full")
CONTROLS = ("text", "fields")


def crossed_training(path, adapter, fields):
    """Use the unchanged fields11 sources and the ce09eec vision implementation."""
    raw = marks.read(path)
    report = marks.parse(raw)
    keys = ("repository", "base_revision", "seed", "epochs", "batch", "rank", "steps", "examples", "lr", "sources")
    fixed = dict({k: fields[k] for k in keys}, adapter_sha256=adapter, scripts=vision.SCRIPTS,
                 vision_tail=True, trainable=3096576)
    expected = {*fixed, *study.RUNTIME, *study.MEMORY, "gpu_uuid", "metrics", "seconds", "examples_per_second"}
    require(isinstance(report, dict) and report.keys() == expected and
            marks.canonical({k: report[k] for k in fixed}) == marks.canonical(fixed),
            "wrong v1fields44 training recipe, adapter or manifests")
    require(study.device(report) == runner.DEVICE, "wrong training device")
    seconds = report["seconds"]
    require(study.number(seconds) and study.number(report["examples_per_second"]) and
            math.isclose(report["examples_per_second"], 30984 / seconds), "invalid training duration")
    metrics = report["metrics"]
    require(isinstance(metrics, list) and len(metrics) == 2, "expected two completed epochs")
    for i, epoch in enumerate(metrics, 1):
        require(isinstance(epoch, dict) and epoch.keys() ==
                {"epoch", "train_nll", "dev_nll", "targets", "paper_targets"}, "unexpected epoch fields")
        study.expect(epoch, dict(epoch=i, targets=355383, paper_targets=256))
        dev = epoch["dev_nll"]
        require(isinstance(dev, dict) and dev.keys() == {"bps", "bn", "paper"} and
                all(study.number(x, positive=False) for x in (epoch["train_nll"], *dev.values())),
                "invalid epoch losses")
    return dict(fixed, report_sha256=sha256(raw).hexdigest(), gpu_uuid_sha256=runner.DEVICE,
                **{k: report[k] for k in ("seconds", "examples_per_second", "metrics", *study.MEMORY)})


def training(root, vision_sha, fields_sha, *, controls_only=False):
    """Require independent SHA-256 pins for both new final adapters before comparing them."""
    require(runner.digest(vision.__file__) == VISION_SCORER, "unreviewed vision scorer")
    if controls_only:
        require(vision_sha is fields_sha is None, "controls take no new adapter pins")
    else:
        require(all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in (vision_sha, fields_sha))
                and len({runner.ADAPTER, FIELDS_ADAPTER, vision_sha, fields_sha}) == 4,
                "expected four distinct adapter SHA-256 digests")
    original = vision.training(root, vision_sha, controls_only=controls_only)
    path = root / (PREFIX["fields"] + "-train.json")
    require(runner.digest(path) == FIELDS_TRAIN, "changed historical fields report")
    fields = study.training_report("fields11", "v1", "full", path, FIELDS_ADAPTER)
    require(fields["report_sha256"] == FIELDS_TRAIN and fields["gpu_uuid_sha256"] == runner.DEVICE
            and not fields["serial"] and [m["targets"] for m in fields["metrics"]] == [355383] * 2,
            "wrong historical fields training")
    roles = dict(text=original["training"]["text"], fields=fields)
    if not controls_only:
        roles["vision"] = original["training"]["vision"]
        roles["vision_fields"] = crossed_training(root / (PREFIX["vision_fields"] + "-train.json"),
                                                  fields_sha, fields)
    return dict(original, study="v1fields44-controls" if controls_only else "v1fields44",
                training=roles, scorer_sha256=runner.digest(__file__), vision_scorer_sha256=VISION_SCORER)


def difference(n, text, fields, vision, vision_fields):
    """Use the same denominator in all four cells. Preserve the sign of the recorded event."""
    require(n > 0, "empty interaction denominator")
    dt, dv = fields - text, vision_fields - vision
    return dict(n=n, counts=dict(text=text, fields=fields, vision=vision, vision_fields=vision_fields),
                fields_on_text=dt, fields_on_vision=dv, delta=dv-dt, delta_pp=100 * (dv-dt) / n)


def interaction(a, b):
    """Compare two field interventions on fixed populations, never on pair-specific successes."""
    require(a["events"].keys() == b["events"].keys(), "different event populations")
    events = {}
    for key, x in a["events"].items():
        y = b["events"][key]
        require(x["n"] == y["n"], "different event denominators")
        events[key] = difference(x["n"], x["left"], x["right"], y["left"], y["right"])
    result = dict(events=events)
    x, y = a["positive_edits"], b["positive_edits"]
    require(x["g_ref"] == y["g_ref"], "different grapheme denominators")
    if x["g_ref"]:
        result["positive_edits"] = difference(x["g_ref"], x["control"], x["clean"], y["control"], y["clean"])
    if "by_mode" in a:
        result["by_mode"] = {m: interaction(a["by_mode"][m], b["by_mode"][m]) for m in study.field_contrast.MODES}
        x, y = (p["matched"]["all_four"] for p in (a, b))
        require(x["n"] == y["n"] == paired.SIZES["contrast"] // 4, "incomplete matched groups")
        result["all_four"] = difference(x["n"], x["both_right"] + x["lost"], x["both_right"] + x["gained"],
                                        y["both_right"] + y["lost"], y["both_right"] + y["gained"])
    return result


def group_patterns(samples, fields, counts):
    """Recover joint correctness patterns on the 48 groups and cross-check the pair margins."""
    grouped = defaultdict(dict)
    for i, (background, value, mode) in enumerate(fields):
        group = grouped[background, value]
        require(mode in study.field_contrast.MODES and mode not in group, "unknown or repeated view")
        target = "" if mode == "blank" else study.norm(value)
        group[mode] = {role: not samples[role][i]["truncated"] and study.norm(samples[role][i]["hyp"]) == target
                       for role in PREFIX}
    patterns = Counter()
    for views in grouped.values():
        require(set(views) == set(study.field_contrast.MODES), "missing matched view")
        patterns["".join("1" if all(view[r] for view in views.values()) else "0" for r in PREFIX)] += 1
    require(patterns.total() == counts["n"] and all(
        sum(n for bits, n in patterns.items() if bits[i] == "1") == counts["counts"][role]
        for i, role in enumerate(PREFIX)), "inconsistent group totals")
    return dict(order=list(PREFIX), patterns=patterns)


def compare(root, manifests, vision_sha, fields_sha, *, controls_only=False):
    report = training(root, vision_sha, fields_sha, controls_only=controls_only)
    roles = report["training"]
    require(set(manifests) == {*study.DEV, *study.BN}, "expected frozen development and wording pools")
    folders = {(r, m): root / (PREFIX[r] + "-" + m) for r in roles for m in runner.INPUTS}
    pins = {key: vision.file_hashes(folder) for key, folder in folders.items()}
    history = {f"{r}-{m}": stamp for (r, m), stamp in pins.items() if r in CONTROLS}
    require(vision.canonical_sha(history) == HISTORY, "changed historical text files")
    data = {k: study.manifest(manifests[k], pin) for k, pin in study.DEV.items()}
    pools = study.wording_pools(manifests, data["bn"])
    data["contrast"], fields = study.matched_fields()
    require({k: len(rows) for k, rows in data.items()} == paired.SIZES, "incomplete development splits")
    arms, contrasts, effects = {r: {} for r in roles}, defaultdict(dict), {}
    for name, items in data.items():
        refs = (["" if mode == "blank" else value for _, value, mode in fields] if name == "contrast"
                else [r["ref"] for r in items])
        samples = {}
        for role, train in roles.items():
            timing, rows = vision.inference(folders[role, name], items, train["adapter_sha256"], pins[role, name])
            arms[role][name] = dict(timing, legacy=baseline.legacy(name, rows, pools, fields))
            samples[role] = rows
        for a, b in combinations(roles, 2):
            left, right = samples[a], samples[b]
            stats = paired.paired(name, left, right, refs)
            if name == "bn":
                stats.update(vision.bn_cohorts(left, right, pools))
            if name == "contrast":
                stats.update(paired.contrast(left, right, fields))
            contrasts[a + "_vs_" + b][name] = stats
        if not controls_only:
            effect = interaction(contrasts["text_vs_fields"][name], contrasts["vision_vs_vision_fields"][name])
            if name == "contrast":
                effect["all_four"].update(group_patterns(samples, fields, effect["all_four"]))
            effects[name] = effect
    return dict(report, history_sha256=HISTORY, arms=arms, paired=contrasts, interaction=effects,
                inference=dict(script_sha256=study.UNTRIMMED, prompt=study.bench.PROMPT,
                               decode=study.bench.DECODE, batch_size=8, dtype="torch.bfloat16", seed=study.bench.SEED))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("results", type=Path)
    parser.add_argument("--vision-sha", help="independent v1vision41 full adapter SHA-256")
    parser.add_argument("--fields-sha", help="independent v1fields44 full adapter SHA-256")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-training", action="store_true")
    action.add_argument("--verify-controls", action="store_true", help="replay paired10 and fields11 only")
    for name in ("bn-small", "bn-full", *study.DEV):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if any((h is None) != args.verify_controls for h in (args.vision_sha, args.fields_sha)):
        parser.error("supply --vision-sha and --fields-sha except for --verify-controls")
    paths = dict(small=args.bn_small, full=args.bn_full, **{k: getattr(args, k) for k in study.DEV})
    if args.verify_training:
        if any(paths.values()):
            parser.error("training verification takes no manifest paths")
        report = training(args.results, args.vision_sha, args.fields_sha)
    else:
        if not all(paths.values()):
            parser.error("supply both wording pools and all four development paths")
        report = compare(args.results, paths, args.vision_sha, args.fields_sha, controls_only=args.verify_controls)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
