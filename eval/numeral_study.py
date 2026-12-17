"""Seal paired printed recognizers, then compare every spelling and matched intervention on CPU."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np

import printed_batches as batches
import printed_development as dev
import printed_evidence as ev
from printed_evidence import digest, digits, encode, read, require, values

ARM = ("replay", "homogeneous", "mixed")
SEEDS = (1217, 1218, 1219)
ORDER = ["syllable-27"] + [f"numbers42-{a}-{s}" for i, s in enumerate(SEEDS)
                           for a in ARM[i:] + ARM[:i]]
PARENT = "ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2"
TRAIN = "f9c0b4196be0586c834fb901df287904c783d2523c64ab33b17c751092574cc0"
PANEL = "6de39accd247cf8a333708e9326ad5e4f81421ca4a31258e94a574725c49bafa"
PROBE = "8686b23a8b51e06511b45da3a8c4e4bb4e67be19ae62ee2677ae5eacff3f7bb2"
INPUT = "06c9efc2a47257f5f1cae98fba0edf00bf95f6b67d4407ed33d4b978ccf69214"
LABELS = "f5d515f3f44620aaa77e6618621024abe5016d7bb0cb54df3d2114f80bd67aa3"
CODE = Path(__file__).resolve().parents[1] / "finetune/printed_words"
SPELLINGS = ("ascii", "bengali", "ascii_flip", "bengali_flip")


def checkpoint(blob, config, info):
    """Recompute both state fingerprints in the source trainer's order without loading Torch."""
    n = int.from_bytes(blob[:8], "little")
    require(0 < n <= 65536 and n + 8 < len(blob), "Invalid weight header")
    header = ev.parse(blob[8:8+n])
    require(header.pop("__metadata__") == dict(architecture="printed-words-crnn-1", alphabet=info["alphabet"],
                                               config_sha256=digest(config), training=info["stage"]),
            "Wrong model metadata")
    data = memoryview(blob)[8+n:]
    at = 0
    for item in sorted(header.values(), key=lambda x: x["data_offsets"]):
        start, end = item["data_offsets"]
        dtype = {"I64": "<i8", "F32": "<f4"}[item["dtype"]]
        require(start == at and end - start == math.prod(item["shape"]) * np.dtype(dtype).itemsize and
                end <= len(data) and np.isfinite(np.frombuffer(data[start:end], dtype=dtype)).all(),
                "Invalid checkpoint tensors")
        at = end
    hashes = {k: sha256() for k in ("reader", "cuts")}
    for full, item in sorted(header.items()):
        block, key = full.split(".", 1)
        start, end = item["data_offsets"]
        hashes[block].update(key.encode() + b"\x00")
        hashes[block].update(data[start:end])
    require(len(header) == 138 and at == len(data), "Unexpected tensor count or payload length")
    schema = {k: (v["shape"], v["dtype"]) for k, v in header.items()}
    return digest(encode(schema)), {k: h.hexdigest() for k, h in hashes.items()}


def model_lock(lab):
    folder = lab / "numbers42"
    ev.private(folder)
    raw = read(folder / "receipt.json")
    require(digest(raw) == PANEL and digest(read(folder / "dataset.json")) == json.loads(raw)["dataset"],
            "Unreviewed panel")
    dataset = json.loads(read(folder / "dataset.json"))
    for f, pin in dataset["scripts"].items():
        require(digest(read(CODE / f)) == pin, "Changed training source")
    proof = {}
    fingerprints = set()
    for tag in ORDER:
        name = tag.removeprefix("numbers42-")
        path = lab / "printed-scratch01" / tag if tag == ORDER[0] else folder / name
        ev.private(path)
        cfg = read(path / "config.json")
        raw = read(path / "training.json")
        weights = read(path / "printed.safetensors")
        info, report = json.loads(cfg), json.loads(raw)
        spec, hashes = checkpoint(weights, cfg, info)
        require(report["model_sha256"] == digest(weights) and all(report[k] == v for k, v in info.items())
                and info["alphabet"] == dataset["alphabet"] and hashes["reader"] not in fingerprints,
                "Mismatched training report or duplicate recognizer")
        fingerprints.add(hashes["reader"])
        if tag == ORDER[0]:
            schema, frozen, device = spec, hashes["cuts"], info["gpu"]
            require(digest(weights) == PARENT and info["stage"] == dev.FULL, "Wrong parent")
        else:
            arm, seed = name.split("-")
            expected = dict(arm=arm, seed=int(seed), parent=PARENT, gpu=device, scripts=dataset["scripts"],
                            stage=TRAIN, architecture="printed-words-crnn-1", rows=73728, batch=192,
                            epochs=6, boundary_epochs=0, steps=2304, peak_lr=.00015, panel=PANEL,
                            torch="2.8.0+cu128", cuda="12.8", cudnn=91002, frozen_cuts=frozen)
            require(spec == schema and hashes["cuts"] == frozen and hashes["reader"] == report["reader_sha256"]
                    and report["boundaries"] == [] and all(info[k] == v for k, v in expected.items())
                    and len(report["recognition"]) == 6 and all(
                        r["epoch"] == i and r["n"] == 4736 and 0 <= r["exact"] <= 4736 and math.isfinite(r["loss"])
                        for i, r in enumerate(report["recognition"], 1)), "Training contract mismatch")
            host = read(folder / (name + ".hashes"))
            require(host == (f"{digest(weights)}  printed.safetensors\n{digest(raw)}  training.json\n"
                             f"{digest(cfg)}  config.json\n").encode(), "Transfer identity mismatch")
        proof[tag] = dict(model_sha256=digest(weights), config_sha256=digest(cfg), training_sha256=digest(raw),
                          training_scripts=info["scripts"], stage=info["stage"], reader=hashes["reader"])
    return dict(models=proof, gpu_sha256=digest(device.encode()), frozen_cuts=frozen, panel=PANEL, probe=PROBE,
                sources={Path(m).name: digest(read(Path(m))) for m in
                         (__file__, batches.__file__, dev.__file__, ev.__file__, dev.gcer.__file__)})


def references(folder):
    ev.private(folder)
    raw = read(folder / "manifest.jsonl")
    blind = read(folder / "inputs/manifest.jsonl")
    require(digest(raw) == LABELS and digest(blind) == INPUT and digest(read(folder / "summary.json")) == PROBE,
            "Changed evaluation source")
    refs = [json.loads(row) for row in raw.splitlines()]
    for ref, line in zip(refs, blind.splitlines(), strict=True):
        require({k: ref[k] for k in ev.IDENTITY} == json.loads(line)
                and ref["img"] == ref["id"] + ".png" and ref["image_sha256"] == ref["id"]
                and digest(read(folder / "inputs" / ref["img"])) == ref["id"]
                and not ref["blank"] and len(ref["words"]) == 1 and ref["words"][0]["text"] == ref["label"],
                "Changed blind test image or identity")
    require(len(refs) == len({r["id"] for r in refs}) == 4096 and
            set(p.name for p in (folder / "inputs").iterdir()) == {"manifest.jsonl", *(r["img"] for r in refs)},
            "Incomplete blind test")
    return refs


def observation(ref, words):
    """Score the whole positioned word once. No reassembly of split words or digit conversions."""
    gold = ref["label"]
    one = len(words) == 1
    present = one and ev.iou(ref["words"][0]["box"], words[0]["box"]) * 2 >= 1
    answer = words[0]["text"] if present else ""
    want, got = digits(gold), digits(answer)
    value = values(want) == values(got)
    leading = int(want[0]) == 0
    high = present and words[0]["score"] >= .99
    exact = gold == answer
    result = dict(n=1, located=present, omitted=not words, split=len(words) > 1, misplaced=one and not present,
                  exact=exact, digit_string=want == got, value=value, script_only=value and want != got,
                  punctuation_or_letters=not exact and want == got, leading=leading,
                  leading_exact=leading and exact, drop_zero=leading and values(want[1:]) == values(got),
                  high=high, high_wrong=high and not exact, high_value_error=high and not value)
    if len(want) == len(got):
        result["aligned_slots"] = len(want)
        for a, b in zip(want, got, strict=True):
            if a != b:
                key = "slot_" + a + "_to_" + b
                result[key] = result.get(key, 0) + 1
    for axis in ("value", "script"):
        index = ref[axis + "_index"]
        result[axis+"_slot"] = len(want) == len(got) and want[index] == got[index]
    return {k: int(v) for k, v in result.items()}


def interventions(group):
    out = {}
    for kind in ("value", "script"):
        if kind == "value":
            pairs = [("a_"+s, "b_"+s) for s in SPELLINGS]
        else:
            pairs = [(m+"_"+s, m+"_"+s+"_flip") for m in ("a", "b") for s in SPELLINGS[:2]]
        for metric in ("exact", "digit_string", "value", kind+"_slot"):
            out[kind+"_pair_"+("edited_digit" if metric.endswith("_slot") else metric)] = sum(group[a][metric] * group[b][metric] for a, b in pairs)
    return out


def summarize(refs, aligned):
    sections, groups = defaultdict(Counter), defaultdict(dict)
    for ref, (state, words) in zip(refs, aligned, strict=True):
        require(state == "ok", "Incomplete prediction")
        row = observation(ref, words)
        for scope in ("all", "mixed" if ref["script"].endswith("_flip") else "homogeneous",
                      ref["script"], ref["family"], f'{ref["face"]}-{ref["weight"]}', str(ref["size"])):
            sections[scope].update(row)
        group = groups[ref["group"]]
        require(ref["variant"] not in group, "Duplicate controlled variant")
        group[ref["variant"]] = row
    require(len(groups) == 512 and all(set(g) == {a+"_"+b for a in ("a", "b") for b in SPELLINGS}
                                      for g in groups.values()), "Incomplete octets")
    pairs = Counter()
    for group in groups.values():
        pairs.update(interventions(group))
    return dict(scopes=sections, paired=pairs), groups


def compare(left, right, scope, metric, draws):
    spell = SPELLINGS[:2] if scope == "homogeneous" else SPELLINGS[2:]
    slots = [m + "_" + s for m in ("a", "b") for s in spell]
    order = sorted(left[0])
    require(len(left) == len(right) == len(SEEDS) and
            all(sorted(g) == order for g in [*left, *right]), "Mismatched group identities")
    delta = np.array([[[b[i][v][metric] - a[i][v][metric] for v in slots] for i in order]
                      for a, b in zip(left, right, strict=True)])
    group_pp = delta.mean(axis=(0, 2)) * 100
    samples = group_pp[draws].mean(axis=1)
    return dict(added=(delta > 0).sum(axis=(1, 2)).tolist(), lost=(delta < 0).sum(axis=(1, 2)).tolist(),
                mean_pp=float(group_pp.mean()), paired_95_pp=np.percentile(samples, [2.5, 97.5]).tolist())


def evaluate(lab, lock, pin):
    raw = read(lock)
    proof = model_lock(lab)
    require(digest(raw) == pin and raw == encode(proof), "Unsealed checkpoints or sources")
    result = dict(lock=pin, training=TRAIN, test=PROBE, models={}, comparisons={})
    by_tag = {}
    dev_refs, part = dev.development(lab / "printed-scratch01/full")
    test_refs = references(lab / "numprobe42")
    for split, refs, inputs in (("dev", dev_refs, part["inputs_sha256"]), ("probe", test_refs, INPUT)):
        for tag, record in proof["models"].items():
            path = lab / "numbers42" / f"{split}-{tag}"
            ev.private(path)
            raw = read(path / "predictions.jsonl")
            summary = read(path / "summary.json")
            audit, aligned = ev.align(refs, raw)
            require(audit["complete"], "Invalid predictions")
            boxes = [[w["box"] for w in words] for _, words in aligned]
            if tag == ORDER[0]:
                frozen = boxes
            require(boxes == frozen, "Boundary changes in recognition comparison")
            settings = dict(batches.SETTINGS, input_sha256=inputs, predictions_sha256=digest(raw),
                            batch=32, n=len(refs), regions=sum(map(len, boxes)), tag=tag,
                            **{k: record[k] for k in ("training_scripts", "model_sha256", "stage")})
            _, gpu, stats = batches.validate(ev.parse(summary), settings)
            require(digest(gpu.encode()) == proof["gpu_sha256"], "Wrong inference device")
            if split == "dev":
                scores = dev.evaluate(refs, raw)
            else:
                scores, by_tag[tag] = summarize(refs, aligned)
            result["models"].setdefault(tag, {})[split] = dict(
                timing=stats, summary_sha256=digest(summary), predictions_sha256=digest(raw),
                box_sha256=digest(encode(boxes)), scores=scores)
    draws = np.random.default_rng(1217).integers(512, size=(2000, 512))
    groups = {arm: [by_tag[f"numbers42-{arm}-{s}"] for s in SEEDS] for arm in ARM}
    groups["parent"] = [by_tag[ORDER[0]]] * len(SEEDS)
    for a, b in (("homogeneous", "mixed"), ("replay", "mixed"), ("parent", "mixed"),
                 ("replay", "homogeneous"), ("parent", "replay")):
        result["comparisons"][b+"_minus_"+a] = {
            scope: {metric: compare(groups[a], groups[b], scope, metric, draws)
                    for metric in ("exact", "digit_string", "value")}
            for scope in ("mixed", "homogeneous")}
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "score"))
    parser.add_argument("lab", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    if args.action == "seal":
        require(args.pin is None, "Seal before supplying the lock digest")
        ev.private(args.lock.parent)
        payload = encode(model_lock(args.lab))
        with args.lock.open("xb") as f:
            f.write(payload)
        print(digest(payload))
    else:
        result = evaluate(args.lab, args.lock, args.pin)
        print(json.dumps(result, allow_nan=False, sort_keys=True))
