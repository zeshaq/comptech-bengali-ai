"""Order-controlled follow-up restricted to the verified BN development ledger."""
import argparse
from collections import Counter
from datetime import datetime, timedelta
from io import BytesIO
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import bn_development as bn
from bn_development import digest, encode, read, require

STAGE = "d4fb90c0fd285c74ac991a9ab7d44d09e805f07a3459cc988bfd5d3fc1724a9f"
STUDY = "77eb68f31527abe812bf34ff86a2df2f60fbff4d46bcf257dcc8152d00bc7273"
BATCH = {"jpeg": 8, "source": 8, "pairs": 1}
FILES = ("summary.json", "predictions.jsonl", "batches.jsonl")
ARCHIVE = {
    "verify08-v1-stock-bn": (
        "a2daba146fb56fc32a9e1496fb764c3631591cc2c4d88c7e1bac4c8d73c3c8b0",
        "442c42281132aee73b61cf100ba0403166ac76fce1014efcc941ee25f4d73a8d",
        "c68645040b775f29b13b411c4fb883b5ccdcdf9f578d2644ac7cfa16370b94b3"),
    "bn38-v1": (
        "a660d33777d77dad9630e9c37c858c064e9beea6802e9ff843e558f699f5d80f",
        "9abd29f22a467a994ac257691e45aac25533486ff83eaee3aa28a87a781f0cb6",
        "9bc65eb9038f4a676ddce0a0a89e754fcc5f7e8a95fb7c448aa469a75dc879b0"),
}


def identities(pages, dev, grouped):
    """Map controls to the original manifest order via the physical page and ordinal."""
    controls, pairs = {}, []
    for page, key in zip(pages, sorted(grouped), strict=True):
        truth = page["truth"]
        labels = grouped[key]
        expected = [[i, j-1] for i, j in enumerate(sorted(labels))]
        require([j for j, t in enumerate(truth, 1) if "ref" in t] == sorted(labels)
                and page["matches"]["jpeg"] == page["matches"]["source"] == expected,
                "Changed ordinal coverage")
        for i, j in expected:
            row = labels[j+1]
            jpeg, source = (page["routes"][name][i] for name in ("jpeg", "source"))
            require(row["id"] not in controls and row["ref"] == truth[j]["ref"]
                    and jpeg["quad"] == source["quad"] == truth[j]["quad"], "Wrong control pairing")
            controls[row["id"]] = (page["writer"], row["ref"], jpeg["id"], source["id"])

        before, after = (dict(page["matches"][key]) for key in ("v5", "context"))
        require(all(before.get(i) == j for i, j in after.items()), "Unexpected extra or changed assignment")
        for i, (a, b) in enumerate(zip(page["routes"]["v5"], page["routes"]["context"], strict=True)):
            if a["id"] == b["id"]:
                require(before.get(i) == after.get(i), "Unchanged pixels moved between assignments")
                continue
            group = "retained" if i in after else "lost" if i in before else "unmatched"
            target = truth[before[i]]["ref"] if i in before else None
            pairs.append((page["writer"], target, a["id"], b["id"], group))
    require(len(controls) == len(dev), "Missing or duplicate control")
    return [controls[r["id"]] for r in dev], pairs


def verify_pixels(directory, images, dev, controls, lookup):
    for row, (_, _, jpeg, source) in zip(dev, controls, strict=True):
        with Image.open(BytesIO(read(directory / row["img"], row["image_sha256"]))) as old:
            for name in (jpeg, source):
                item = lookup[name]
                with Image.open(images / item["img"]) as image:
                    require(image.mode == "RGB" and image.format == "PNG"
                            and old.size == image.size == (item["width"], item["height"]),
                            "Unexpected control dimensions or encoding")
                    if name == jpeg:
                        require(image.tobytes() == old.convert("RGB").tobytes(), "Changed JPEG pixels")


def build(lab):
    stage = lab / "bn38"
    directory = lab / "verified-full/val"
    require(digest(read(Path(bn.__file__))) == STUDY, "Changed development evaluator")
    pages, union, _ = bn.inventory(stage, STAGE)
    dev = list(map(json.loads, read(directory / "manifest.jsonl", bn.DEV).splitlines()))
    controls, pairs = identities(pages, dev, bn.grouped(dev))
    lookup = {row["id"]: row for row in union}
    require(len(controls) == 499 and len(union) == 1698
            and Counter(p[4] for p in pairs) == dict(retained=151, lost=3, unmatched=15),
            "Changed development population")
    verify_pixels(directory, stage / "inputs", dev, controls, lookup)
    manifests = {name: [lookup[x[i]] for x in controls] for i, name in enumerate(("jpeg", "source"), 2)}
    # Stable deduplication in page and detection order, v5 then context at each change.
    manifests["pairs"] = [lookup[key] for key in dict.fromkeys(key for x in pairs for key in x[2:4])]
    require(len(manifests["pairs"]) == 338
            and all(len(rows) == len({x["id"] for x in rows}) for rows in manifests.values()),
            "Changed unique counts")
    return SimpleNamespace(dev=dev, union=union, controls=controls, pairs=pairs, manifests=manifests)


def stage_files(manifests):
    outputs = {}
    lock = dict(study="bn-order39", script_sha256=digest(read(Path(__file__).resolve())),
                bn38=STAGE, dev=bn.DEV, history=ARCHIVE, batch=BATCH, manifests={})
    for name, items in manifests.items():
        require(all(row.keys() == bn.KEYS and row["id"] == row["image_sha256"]
                    and row["img"] == row["id"] + ".png" for row in items), "Unexpected manifest fields")
        data = b"".join(encode(row) + b"\n" for row in items)
        outputs[name + "/manifest.jsonl"] = data
        lock["manifests"][name] = dict(n=len(items), sha256=digest(data),
                                       input_sha256=digest(json.dumps(items, sort_keys=True).encode()))
    outputs["lock.json"] = encode(lock) + b"\n"
    return outputs, lock


def private(directory):
    require(directory.is_dir() and directory.resolve() == directory.absolute()
            and directory.stat().st_uid == os.getuid() and not directory.stat().st_mode & 0o077
            and all(not (p / ".git").exists() for p in (directory, *directory.parents)),
            "Expected owner-only directory outside Git")


def materialize(lab, destination, expected):
    private(lab)
    require(destination.absolute().parent == lab.absolute() and not destination.is_symlink(),
            "Use a direct private lab subdirectory")
    if expected is None:
        require(not destination.exists(), "Use a new private destination")
    data = build(lab)
    files, lock = stage_files(data.manifests)
    pin = digest(files["lock.json"])
    if expected is None:
        destination.mkdir(mode=0o700)
        for mode in BATCH:
            (destination / mode).mkdir(mode=0o700)
        for name, value in files.items():
            with (destination / name).open("xb") as f:
                f.write(value)
    else:
        require(pin == expected, "Unreviewed order lock")
    private(destination)
    require({p.name for p in destination.iterdir()} == {"lock.json", *BATCH}, "Extra staged data")
    for mode in BATCH:
        folder = destination / mode
        private(folder)
        require([x.name for x in folder.iterdir()] == ["manifest.jsonl"], "Unexpected transfer payload")
    require(all(read(destination / name) == raw for name, raw in files.items()), "Changed staged bytes")
    return data, dict(lock_sha256=pin, manifests=lock["manifests"])


def unique(pairs):
    require(len(pairs) == len(dict(pairs)), "Duplicate evidence field")
    return dict(pairs)


def inference(folder, manifest, size, archive=None):
    """Validate each stock run, preserving its measured per-row batch padding."""
    evidence = {}
    for file in FILES:
        raw = read(folder / file)
        for part in ([raw] if file == "summary.json" else raw.splitlines()):
            json.loads(part, object_pairs_hook=unique)
        evidence[file] = digest(raw)
    require(archive is None or tuple(evidence.values()) == ARCHIVE[archive], "Changed historical run")
    info, rows = bn.load_run(folder, manifest)
    batches = bn.read_rows(folder / "batches.jsonl")
    bn.check_experiment(info, rows, batches)
    ref = bn.bench.MODELS["v1"]
    keys = {"timestamp", "script_sha256", "input_sha256", "repo", "revision", "seed", "torch", "cuda",
            "transformers", "gpu", "gpu_uuid", "dtype", "prompt", "text_attention", "vision_attention",
            "mrope_section", "decode", "batch_size", "load_seconds", "warmup", "empty", "truncated",
            "peak_allocated_mib", "peak_reserved_mib", *bn.bench.summarize(batches)}
    require(info.keys() == keys and info["batch_size"] == size and info["repo"] == ref.repo
            and info["revision"] == ref.revision and info["gpu"] == "NVIDIA L40S"
            and datetime.fromisoformat(info["timestamp"]).utcoffset() == timedelta()
            and 0 < info["peak_allocated_mib"] <= info["peak_reserved_mib"] < math.inf
            and 0 < info["load_seconds"] < math.inf and type(info["seed"]) is int
            and 0 < info["warmup"]["generate_seconds"] <= info["warmup"]["seconds"] < math.inf,
            "Unexpected stock benchmark")
    for b in [info["warmup"], *batches]:
        require(b.keys() == {"n", "tokens", "padded_input_width", "generate_seconds", "seconds"}
                and all(type(b[k]) is int for k in ("n", "tokens", "padded_input_width")),
                "Invalid batch measurements")
    outputs = {"engine", "revision", "raw_hyp", "hyp", "tokens", "prompt_tokens", "truncated"}
    for i, (item, row) in enumerate(zip(manifest, rows, strict=True)):
        require(row.keys() == item.keys() | outputs and encode({k: row[k] for k in item}) == encode(item)
                and (row["tokens"] != 1 or not row["raw_hyp"]), "Unexpected prediction schema")
        row["pad"] = batches[i // size]["padded_input_width"]
    require(evidence == {name: digest(read(folder / name)) for name in FILES}, "Run changed during scoring")
    runtime = {k: info[k] for k in ("n", "batch_size", "batches", "seconds", "generate_seconds",
                                    "tokens", "empty", "truncated", "peak_allocated_mib", "peak_reserved_mib")}
    return SimpleNamespace(evidence=evidence, runtime=runtime, rows=rows, device=info["gpu_uuid"],
                           widths=[b["padded_input_width"] for b in batches])


def paired(left, right, labels):
    """Changes on every call. Score only those with a physical reference."""
    changed = Counter()
    old, new = [], []
    for a, b, (writer, target, *_) in zip(left, right, labels, strict=True):
        raw, length, cap = (a[k] != b[k] for k in ("raw_hyp", "tokens", "truncated"))
        changed.update(n=1, raw=int(raw), trimmed=int(a["hyp"] != b["hyp"]),
                       left_empty=int(not a["hyp"]), right_empty=int(not b["hyp"]),
                       left_caps=int(a["truncated"]), right_caps=int(b["truncated"]),
                       normalized=int(bn.hn(a["hyp"]) != bn.hn(b["hyp"])),
                       tokens=int(length), capped=int(cap), observable=int(raw or length or cap),
                       prompt=int(a["prompt_tokens"] != b["prompt_tokens"]), padded=int(a["pad"] != b["pad"]))
        if target is not None:
            for entries, row in ((old, a), (new, b)):
                entries.append((writer, bn.errors(target, row["hyp"], row["truncated"])))
    if not old:
        return dict(changed=changed)
    summaries = []
    for group in (old, new):
        totals = bn.summarize(group)
        del totals["by_folder"]
        summaries.append(totals)
    delta = bn.change(old, new)
    del delta["folder_edits"]
    loo = list(delta.pop("leave_one_out_pp").values())
    if len(loo) > 1:
        delta["leave_one_out_range_pp"] = [min(loo), max(loo)]
    return dict(changed=changed, left=summaries[0], right=summaries[1], delta=delta)


def compare_controls(controls, archive, union, jpeg, source):
    def versus_archive(trial):
        data = paired(archive.rows, trial.rows, controls)
        widths = sum(a != b for a, b in zip(archive.widths, trial.widths, strict=True))
        data.update(width_batches=len(archive.widths), different_width_batches=widths,
                    aligned=not widths and not data["changed"]["prompt"])
        return data

    old_jpeg, old_source = map(versus_archive, (jpeg, source))
    readers = {r["id"]: r for r in union.rows}
    jpg = paired([readers[c[2]] for c in controls], jpeg.rows, controls)
    src = paired([readers[c[3]] for c in controls], source.rows, controls)
    require(not jpg["changed"]["prompt"] and not src["changed"]["prompt"],
            "Same control PNG produced different prompt length")
    identical = old_jpeg["aligned"] and not old_jpeg["changed"]["observable"]
    return dict(jpeg_replay_exact=identical, both_aligned=old_jpeg["aligned"] and old_source["aligned"],
                archive_to_jpeg=old_jpeg, archive_to_source=old_source, jpeg_to_source=paired(jpeg.rows, source.rows, controls),
                union_to_jpeg=jpg, union_to_source=src)


def compare_pairs(pairs, union, single):
    lookups = [{r["id"]: r for r in run.rows} for run in (union, single)]
    output = {}
    for scope in ("all", "anchored", "retained", "lost", "unmatched"):
        selected = [x for x in pairs if scope == "all" or x[4] == scope
                    or (scope == "anchored" and x[1] is not None)]
        blocks = [([rows[x[2]] for x in selected], [rows[x[3]] for x in selected]) for rows in lookups]
        (u5, uc), (s5, sc) = blocks
        delta5, deltac = paired(u5, s5, selected), paired(uc, sc, selected)
        require(not delta5["changed"]["prompt"] and not deltac["changed"]["prompt"],
                "Same paired PNG produced different prompt length")
        result = dict(union_to_single_v5=delta5, union_to_single_context=deltac,
                      single_v5_to_context=paired(s5, sc, selected), union_v5_to_context=paired(u5, uc, selected))
        if scope == "anchored":
            # A lost IoU match incurs every reference grapheme. Do not fabricate
            # an OCR response or token counts for an unassigned line.
            old, fresh = [], []
            for (writer, target, _, _, group), a, b in zip(selected, s5, sc, strict=True):
                old.append((writer, bn.errors(target, a["hyp"], a["truncated"])))
                fresh.append((writer, bn.errors(target, b["hyp"], b["truncated"])
                              if group == "retained" else bn.errors(target, "")))
            delta = bn.change(old, fresh)
            del delta["folder_edits"], delta["leave_one_out_pp"]
            result["single_after_reassignment_delta"] = delta
        output[scope] = result
    return output


def score(lab, data):
    root = lab / "results"
    old, pool = ARCHIVE
    archive = inference(root / old, data.dev, 8, old)
    union = inference(root / pool, data.union, 8, pool)
    runs = {key: inference(root / ("bn-order39-" + key), data.manifests[key], size) for key, size in BATCH.items()}
    require(all(run.device == archive.device for run in [union, *runs.values()]), "Different GPU")
    return dict(controls=compare_controls(data.controls, archive, union, runs["jpeg"], runs["source"]),
                pairs=compare_pairs(data.pairs, union, runs["pairs"]),
                runtime={k: v.runtime for k, v in runs.items()},
                files={k: v.evidence for k, v in runs.items()})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("stage", "verify", "score"))
    parser.add_argument("lab", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--lock-sha")
    args = parser.parse_args()
    if (args.action == "stage") != (args.lock_sha is None):
        parser.error("Use --lock-sha exactly when verifying or scoring")
    data, result = materialize(args.lab, args.destination, args.lock_sha)
    if args.action == "score":
        result.update(score(args.lab, data))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
