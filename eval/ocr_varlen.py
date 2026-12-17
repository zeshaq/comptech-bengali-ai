"""Aggregate-only CPU scoring for the two fixed varlen43b development sweeps."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random

import ocr_offsets as previous
import score_ocr_lines as ocr
import bench_ocr_varlen as runner
from handwriting_schedule import digits
from hw_score import hn

require = runner.require
PREFIX = "varlen43b-"
SMOKE = "f7464fb073893bbd3a983bdf86ef950eabc476ebed4ea797968fd8fa885a8cfc"
SCRIPT = "a5bd94d00e8d87675fbb555fa6f341e77276ddc735b2a1352935b7fb6e7c1c2f"
AUDITS = {
    "bn": "c29e035aafa6d72161253b858f979976363acb7f3d8a4b088a27659d48b4dc92",
    "print": "d41570a528345d8ce6987cd5068cc0228c593eb5e4f75467e7e44738ce3d4e79",
}
MODES = ("dynamic", "fused", "graph", "fgraph")
PAIRS = (("dynamic", "fused"), ("graph", "fgraph"), ("dynamic", "graph"), ("fused", "fgraph"))
# Count, clusters, patches and first-batch patches from the pinned development inputs.
SETS = {"bn": (499, 4, 603956, 9100), "print": (128, 32, 82488, 10352)}


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def smoke(root):
    path = root / (PREFIX + "smoke-audit") / "audit.json"
    require(runner.digest(path) == SMOKE and runner.digest(runner.__file__) == SCRIPT
            and runner.digest(ocr.bench.__file__) == ocr.UNTRIMMED
            and runner.digest(runner.graph.__file__) == ocr.GRAPH_RUNNER, "Unreviewed runner or smoke")
    item = json.loads(path.read_bytes())
    proof = item["proof"]
    runner.validate(item, proof)
    require(proof["script_sha256"] == SCRIPT and proof["pins"] == runner.PINS
            and proof["schema"] == runner.SCHEMA and proof["kernel"] == runner.KERNEL,
            "Unexpected native operator or software")
    return proof


def audit(path, kind, manifest, size, snapshot, smoke_proof):
    expected, _, patches, first = SETS[kind]
    model = "v1" if kind == "bn" else "base"
    require(len(manifest) == expected and snapshot == ocr.bench.MODELS[model], "Wrong split or model")
    proof = dict(smoke_proof, model=model, revision=snapshot.revision, config_sha256=runner.CONFIG[model],
                 snapshot_sha256=snapshot.digest, n=expected, batch_size=size, limit=None,
                 input_sha256=sha256(canonical(manifest)).hexdigest())
    digest = runner.digest(path)
    require(digest == AUDITS[kind], "Unexpected full audit digest")
    item = json.loads(path.read_bytes())
    require(canonical(proof) == canonical(item["proof"]), "Runtime, model, device or inputs differ")
    runner.validate(item, proof)
    batches, features = item["batches"], item["images"]
    require(sum(b["patches"] for b in batches) == patches and batches[0]["patches"] == first,
            "Different patch schedule")
    same = item["feature_sha256"]["stock"] == item["feature_sha256"]["packed"]
    changed = sum(r["changed"] for r in features)
    require(same == (not changed), "Feature hashes contradict difference counters")
    counts = dict(forwards=len(batches)+1, images=expected+size, patches=patches+first,
                  calls=(len(batches)+1)*runner.BLOCKS)
    totals = runner.totals(item)
    bound = dict(**proof, audit_sha256=digest, audit=totals, counts=counts)
    report = dict(**totals, sha256=digest, feature_sha256=item["feature_sha256"],
                  input_sha256=proof["input_sha256"], batches=len(batches), patches=patches,
                  changed_images=sum(bool(r["changed"]) for r in features), changed_values=changed,
                  values=sum(r["values"] for r in features), max_changed_pct=max(r["changed_pct"] for r in features),
                  projection_ratio=totals["seconds"]["stock"]/totals["seconds"]["packed"])
    return report, bound, [r["values"]//runner.WIDTH for r in features], [bool(r["changed"]) for r in features]


def valid_time(value):
    return type(value) in (float, int) and 0 < value < math.inf


def load(folder, mode, manifest, bound, lengths):
    """Check the effective kernel directly. The stock-only scorer rejects packed runs."""
    paths = {name: folder / (name + ext) for name, ext in
             (("summary", ".json"), ("predictions", ".jsonl"), ("batches", ".jsonl"))}
    hashes = {name: runner.digest(path) for name, path in paths.items()}
    meta = json.loads(paths["summary"].read_bytes())
    rows, batches = (ocr.read_rows(paths[k]) for k in ("predictions", "batches"))
    require(mode in MODES and len(rows) == len(manifest) == bound["n"], "Wrong arm or line count")
    graph, fused = mode in ("graph", "fgraph"), mode in ("fused", "fgraph")
    snapshot = ocr.bench.MODELS[bound["model"]]
    size = bound["batch_size"]
    fixed = {k: bound[k] for k in ("input_sha256", "revision", "seed", "torch", "cuda", "transformers",
                                  "gpu", "gpu_uuid", "dtype", "batch_size")}
    fixed.update(repo=snapshot.repo, prompt=ocr.bench.PROMPT, decode=ocr.bench.DECODE,
                 script_sha256=ocr.UNTRIMMED, text_attention="sdpa", mrope_section=[16, 24, 24],
                 vision_attention=runner.KERNEL if fused else "sdpa")
    if fused:
        fixed["vision_varlen"] = dict(bound, decode_strategy="graph" if graph else "dynamic")
    prompt_extra = set()
    output_fields = {"engine", "revision", "raw_hyp", "hyp", "tokens", "truncated", "prompt_tokens"}
    for source, row, tokens in zip(manifest, rows, lengths, strict=True):
        require(row.keys() == source.keys() | output_fields and all(row[k] == v for k, v in source.items())
                and row["engine"] == snapshot.repo and row["revision"] == snapshot.revision,
                "Wrong manifest, order or prediction fields")
        require(type(row["prompt_tokens"]) is int and row["prompt_tokens"] > tokens
                and type(row["tokens"]) is int and 1 <= row["tokens"] <= ocr.bench.DECODE["max_new_tokens"]
                and type(row["truncated"]) is bool
                and (not row["truncated"] or row["tokens"] == ocr.bench.DECODE["max_new_tokens"])
                and isinstance(row["raw_hyp"], str) and row["hyp"] == row["raw_hyp"].strip(),
                "Invalid lengths, stopping or decoding")
        prompt_extra.add(row["prompt_tokens"] - tokens)
    require(len(prompt_extra) == 1, "Prompt counts disagree with the image grids")
    fixed.update(truncated=sum(r["truncated"] for r in rows), empty=sum(not r["hyp"] for r in rows))
    ocr.check_batches(meta, rows, batches, False)
    for batch in [meta["warmup"], *batches]:
        require(batch.keys() == {"n", "padded_input_width", "tokens", "seconds", "generate_seconds"}
                and all(type(batch[k]) is int for k in ("n", "padded_input_width", "tokens")),
                "Unexpected batch fields")
    if graph:
        captures, replays = ocr.graph_counts(rows, batches, size)
        require(replays > 0, "Missing CUDA graph replay")
        fixed["decode_experiment"] = dict(strategy="graph", cache_floor=512, script_sha256=ocr.GRAPH_RUNNER,
                                          captures=captures, replays=replays)
    extra = {"timestamp", "warmup", "load_seconds", "peak_allocated_mib", "peak_reserved_mib"}
    require(meta.keys() == fixed.keys() | extra | ocr.bench.summarize(batches).keys()
            and canonical({k: meta[k] for k in fixed}) == canonical(fixed), "Unreviewed experiment metadata")
    warmup = meta["warmup"]
    require(all(warmup[k] == batches[0][k] for k in ("n", "padded_input_width", "tokens"))
            and all(valid_time(t) for t in (warmup["seconds"], warmup["generate_seconds"], meta["load_seconds"],
                                            meta["peak_allocated_mib"], meta["peak_reserved_mib"]))
            and warmup["seconds"] >= warmup["generate_seconds"]
            and meta["peak_reserved_mib"] >= meta["peak_allocated_mib"], "Invalid warmup, load or allocator")
    timing = {k: meta[k] for k in ("timestamp", "seconds", "generate_seconds", "tokens", "empty", "truncated",
                                   "images_per_second", "batch_p50_seconds", "batch_p95_seconds",
                                   "peak_allocated_mib", "peak_reserved_mib")}
    timing.update(sha256=hashes, prompt_extra=prompt_extra.pop(),
                  decode_steps=sum(max(r["tokens"] for r in rows[i:i+size])-1 for i in range(0, len(rows), size)))
    if graph:
        timing.update(captures=captures, replays=replays)
    return timing, rows


def edits(a, b):
    return 0 if a == b else ocr.levenshtein_ops(a, b)[0]


def quality(refs, rows, kind):
    normalize = hn if kind == "bn" else ocr.norm
    totals, details = Counter(), []
    for ref, row in zip(refs, rows, strict=True):
        target, predicted = normalize(ref["ref"]), normalize(row["hyp"])
        dg, actual = digits(ref["ref"]), digits(row["raw_hyp"])
        values = list(map(int, actual))
        wrong_value = list(map(int, dg)) != values
        units, words = ocr.seg(target), target.split()
        require(units and words, "Expected positive development references")
        g, w = edits(units, ocr.seg(predicted)), edits(words, predicted.split())
        correct = int(target == predicted)
        totals.update(n=1, exact=correct, exact_uncapped=int(correct and not row["truncated"]),
                      g_err=g, w_err=w, g_ref=len(units), w_ref=len(words), digit_refs=int(bool(dg)),
                      digit_errors=int(bool(dg) and actual != dg), digit_value_errors=int(bool(dg) and wrong_value),
                      digit_script_only=int(dg != actual and not wrong_value),
                      invented_digits=int(not dg and bool(actual)))
        details.append(dict(raw=row["raw_hyp"], stripped=row["hyp"], tokens=row["tokens"], cap=row["truncated"],
                            normalized=predicted, digits=actual, values=values, exact=correct, g=g, w=w,
                            g_ref=len(units), w_ref=len(words), group=ref["writer"] if kind == "bn" else target))
    groups = Counter(d["group"] for d in details)
    require(len(groups) == SETS[kind][1] and (kind == "bn" or set(groups.values()) == {4}),
            "Wrong clusters or print view counts")
    return dict(totals, ger=100*totals["g_err"]/totals["g_ref"], wer=100*totals["w_err"]/totals["w_ref"],
                exact_pct=100*totals["exact"]/totals["n"]), details


def changes(draw):
    g, w, exact, gr, wr, n = map(sum, zip(*draw))
    return 100*g/gr, 100*w/wr, 100*exact/n


def sensitivity(clusters, kind):
    """Paired cluster resampling. Each tuple holds three differences and three denominators."""
    n = len(clusters)
    require(n == SETS[kind][1], "Expected the complete cluster set")
    rng = random.Random(42)
    if kind == "bn":
        samples = product(clusters, repeat=n)
    else:
        samples = (rng.choices(clusters, k=n) for _ in range(10000))
    draws = [changes(draw) for draw in samples]
    lo, hi = (math.ceil(q * len(draws))-1 for q in (.025, .975))
    result = dict(clusters=n, draws=len(draws))
    for i, name in enumerate(("ger", "wer", "exact")):
        ordered = sorted(row[i] for row in draws)
        result[name] = [ordered[lo], ordered[hi]]
        if kind == "bn":
            leave = [changes(clusters[:k] + clusters[k+1:])[i] for k in range(n)]
            result[name + "_omit_one"] = [min(leave), max(leave)]
    return result


def paired(control, treatment, kind, ranges=True, features=None):
    totals = Counter()
    groups = defaultdict(lambda: [0]*6)
    for a, b in zip(control, treatment, strict=True):
        require(all(a[k] == b[k] for k in ("group", "g_ref", "w_ref")), "Unpaired observations")
        g, w, exact = b["g"]-a["g"], b["w"]-a["w"], b["exact"]-a["exact"]
        values = (g, w, exact, a["g_ref"], a["w_ref"], 1)
        for j, value in enumerate(values):
            groups[a["group"]][j] += value
        x, y = a["normalized"], b["normalized"]
        totals.update(n=1, gained=int(exact > 0), lost=int(exact < 0),
                      delta_g=g, delta_w=w, fewer_g=int(g < 0), more_g=int(g > 0),
                      fewer_w=int(w < 0), more_w=int(w > 0),
                      between_g=edits(ocr.seg(x), ocr.seg(y)), between_w=edits(x.split(), y.split()),
                      changed_blank=int(bool(a["stripped"]) != bool(b["stripped"])),
                      changed_script_only=int(a["digits"] != b["digits"] and a["values"] == b["values"]),
                      changed_observable=int(any(a[k] != b[k] for k in ("raw", "tokens", "cap"))))
        for key in ("raw", "stripped", "normalized", "tokens", "cap", "digits", "values"):
            totals["changed_" + key] += a[key] != b[key]
    clusters = list(groups.values())
    result = dict(totals, delta_pp=dict(zip(("ger", "wer", "exact"), changes(clusters))))
    if ranges:
        result["paired_95_pp"] = sensitivity(clusters, kind)
    if features is not None:
        cross = {k: Counter(n=0, changed_raw=0, changed_normalized=0, changed_observable=0, delta_g=0, delta_w=0)
                 for k in ("same", "different")}
        for a, b, changed in zip(control, treatment, features, strict=True):
            cross["different" if changed else "same"].update(
                n=1, changed_raw=int(a["raw"] != b["raw"]), changed_normalized=int(a["normalized"] != b["normalized"]),
                changed_observable=int(any(a[k] != b[k] for k in ("raw", "tokens", "cap"))),
                delta_g=b["g"]-a["g"], delta_w=b["w"]-a["w"])
        result["by_audit_projection"] = cross
    return result


def order(runs):
    times = [datetime.fromisoformat(runs[mode]["trials"][i]["timestamp"])
             for i in (0, 1) for mode in (MODES if i == 0 else MODES[::-1])]
    require(all(t.utcoffset() is not None for t in times) and all(a < b for a, b in zip(times, times[1:])),
            "Expected two distinct reverse-order sweeps")


def comparison(a, b):
    before, after = a["trials"], b["trials"]
    require(len(before) == len(after) == 2, "Expected two sweeps")
    parity = len({t["sha256"]["predictions"] for t in before + after}) == 1
    speed = sum(t["seconds"] for t in before)/sum(t["seconds"] for t in after)
    return dict(sweep_ratios=[x["seconds"]/y["seconds"] for x, y in zip(before, after)],
                observed_ratio=speed, matched_ratio=speed if parity else None, identical_files=parity)


def score(source, kind, root, proof, audit_only=False):
    refs, manifest, size, snapshot = previous.data(source, kind)
    prefix = PREFIX + kind + "-"
    report, bound, lengths, features = audit(root / (prefix + "audit") / "audit.json", kind,
                                             manifest, size, snapshot, proof)
    if audit_only:
        return report
    runs, details, comparisons = {}, {}, {}
    for mode in MODES:
        trials, details[mode] = [], []
        for i in (1, 2):
            trial, rows = load(root / (prefix + f"{i}-{mode}"), mode, manifest, bound, lengths)
            trial["quality"], lines = quality(refs, rows, kind)
            trials.append(trial)
            details[mode].append(lines)
        seconds = sum(t["seconds"] for t in trials)
        runs[mode] = dict(trials=trials, rate=2*len(refs)/seconds, seconds=seconds,
                          generate_seconds=sum(t["generate_seconds"] for t in trials),
                          tokens_per_second=sum(t["tokens"] for t in trials)/seconds,
                          peak_allocated_mib=max(t["peak_allocated_mib"] for t in trials),
                          peak_reserved_mib=max(t["peak_reserved_mib"] for t in trials),
                          identical_repeats=trials[0]["sha256"]["predictions"] == trials[1]["sha256"]["predictions"],
                          repeat=paired(*details[mode], kind, ranges=False))
    order(runs)
    require(len({t["prompt_extra"] for r in runs.values() for t in r["trials"]}) == 1, "Changed prompt lengths")
    for control, treatment in PAIRS:
        timings = comparison(runs[control], runs[treatment])
        strata = features if treatment in ("fused", "fgraph") and control in ("dynamic", "graph") else None
        contrasts = [paired(a, b, kind, features=strata)
                     for a, b in zip(details[control], details[treatment], strict=True)]
        comparisons[treatment + "_vs_" + control] = dict(**timings, sweeps=contrasts)
    return dict(audit=report, runs=runs, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bn", "print", "results"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    proof = smoke(args.results)
    results = {k: score(getattr(args, k), k, args.results, proof, args.audit_only) for k in SETS}
    report = dict(smoke_sha256=SMOKE, runner_sha256=SCRIPT, scorer_sha256=runner.digest(__file__), **results)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
