"""Fit, freeze and evaluate word and whole-line correctness estimates on private observations."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import line_confidence as lc
import reader_line_content as content
import printed_evidence as ev
from printed_evidence import digest, read, require, private, write, ratio

STAGE = "abe4ea8581040e98bcbd52837bca6fbc603449270da7572da00e7bd08b49c88f"
CHECKPOINT = "ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2"
INPUT_SCRIPTS = {
    "ink.py": "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172",
    "observe_confidence.py": "0d3df3e77ab18f58ffcebdbd7236f16034c3e7417e14c73f6ec764aa5d475fd5",
    "read_scratch.py": "08ba37f09c1fe3034ddf391d9b74f0c96bae639a26c1f2c361f7edb4baa18737",
    "scratch_net.py": "cb7b878c036c4cd407e60c594684d551213c8ea8a7a3c78fac44c5075799d1cd",
}
FIT_OBSERVATIONS = "c0e41b9709241bb38cabb4775cbbe5098d24c1085d245acd2fb11f1ae231446f"
CONFIG = "7eb2fdf097b9f2cf38adf9f519379438999d4e3a915c0bf1dad56a6de15323ce"
TRAINING = "26061cdd2cf02d36f36342839b3d9a4f1a2fcbf44e8a29f1d2080fc50d1b8064"
VALIDATION = "97aa477bffa295de9d0a917b45385b77983b2af386c8bc6cf94bef9fd5e4ce0d"
COUNTS = {"fit": 4096, "validation": 4096}
BINS = (0., .01, .10, .25, .50, .75, .90, .99, 1.)


def pack(row):
    return (json.dumps(row, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n").encode()


def parse(raw):
    return json.loads(raw, object_pairs_hook=ev.unique, parse_constant=lambda _: require(False, "Nonfinite"))


def scripts():
    return {p.name: digest(read(p)) for p in map(Path, (__file__, lc.__file__, ev.__file__, content.__file__))}


def load_run(run, inputs, expected, reviewed=None):
    """Recompute projected predictions, identities, gap decisions and file hashes."""
    private(run)
    private(inputs)
    meta = read(run / "summary.json")
    info = parse(meta)
    require(pack(info) == meta, "Expected canonical collector summary")
    if info["input_sha256"] == VALIDATION:
        require(reviewed == digest(meta), "Use a sealed validation submission")
    blind = read(inputs / "manifest.jsonl")
    require(digest(blind) == expected == info["input_sha256"], "Changed or unexpected blind manifest")
    raw = read(run / "observations.jsonl")
    records = [parse(r) for r in raw.splitlines()]
    require(b"".join(pack(r) for r in records) == raw, "Lossy or noncanonical observation")
    settings = dict(cudnn_benchmark=False, cudnn_tf32=True, cut_threshold=0, gap_batch=1024,
                    matmul_tf32=False, seed=1217, word_batch=192)
    require(records and info["model_sha256"] == CHECKPOINT and info["batch"] == 32
            and info["script_sha256"] == INPUT_SCRIPTS["observe_confidence.py"]
            and info["config_sha256"] == CONFIG and info["training_sha256"] == TRAINING
            and info["score_kind"] == "ctc" and info["tag"] == "syllable-27"
            and info["settings"] == settings and info["scripts"] == INPUT_SCRIPTS
            and info["gpu_name"] == "NVIDIA L40S" and info["torch"] == "2.8.0+cu128"
            and info["cuda"] == "12.8" and len(info["batch_seconds"]) == math.ceil(len(records)/32)
            and info["observations_sha256"] == digest(raw), "Unverified observations")
    require(len(records) == len({r["id"] for r in records}) == info["n"]
            and sum(len(r["words"]) for r in records) == info["regions"]
            and sum(len(r["gaps"]) for r in records) == info["gaps"], "Unaccounted observations")
    projected = []
    for item, row in zip(blind.splitlines(), records, strict=True):
        lc.partition(row)
        identity = {k: row[k] for k in ev.IDENTITY}
        require(parse(item) == identity, "Changed order or identity")
        content.measured(read(inputs / identity["img"]), identity, row)
        projected.append(pack(dict(identity, words=row["words"])))
    require(digest(b"".join(projected)) == info["predictions_sha256"], "Changed predictor projection")
    proof = dict(inputs=expected, summary=digest(meta), observations=digest(raw),
                 predictions=info["predictions_sha256"], timestamp=info["timestamp"],
                 gpu=digest(info["gpu"].encode()), count=len(records))
    return proof, records


def seal(stage, run, model, checksum):
    """Review metadata and pin the submission before reading its observations or labels."""
    private(stage)
    private(stage.parent)
    private(run)
    meta = read(run / "summary.json")
    info = parse(meta)
    require(pack(info) == meta and info["input_sha256"] == VALIDATION
            and info["model_sha256"] == model["checkpoint"]
            and digest(info["gpu"].encode()) == model["fit"]["gpu"]
            and datetime.fromisoformat(info["timestamp"]) > datetime.fromisoformat(model["created"]),
            "Require fresh validation after fitting on the same device")
    record = pack(dict(stage=STAGE, model=checksum, summary=digest(meta), inputs=VALIDATION,
                       observations=info["observations_sha256"]))
    dest = stage.with_name(stage.name + ".validation-receipt.json")
    if dest.exists():
        require(read(dest) == record, "Validation submission changed")
    else:
        write(dest, record)
    return digest(meta)


def split(stage, name, run, reviewed=None):
    private(stage)
    raw = read(stage / "summary.json")
    require(digest(raw) == STAGE and name in COUNTS, "Unreviewed calibration pool")
    folder = stage / name
    private(folder)
    cfg = parse(raw)["splits"][name]
    proof, rows = load_run(run, folder / "inputs", cfg["inputs_sha256"], reviewed)
    if name == "fit":
        require(proof["observations"] == FIT_OBSERVATIONS, "Unexpected calibration sample")
    raw = read(folder / "manifest.jsonl")
    require(digest(raw) == cfg["manifest_sha256"], "Changed calibration labels")
    refs = [parse(line) for line in raw.splitlines()]
    groups = Counter(ref["group"] for ref in refs)
    require(len(refs) == len(rows) == COUNTS[name] and len(groups) == 2048
            and set(groups.values()) == {2} and sum(len(r["words"]) for r in refs) == 14336
            and sum(r["blank"] for r in refs) == 512, "Unexpected split coverage")
    return proof, refs, rows


def fit(stage, run, dest):
    import numpy as np
    private(dest.parent)
    proof, refs, rows = split(stage, "fit", run)
    heads = lc.fit(refs, rows)
    artifact = dict(version="printed-scores-1", checkpoint=CHECKPOINT, fit=proof,
                    stage=STAGE, code=scripts(), numpy=np.__version__, heads=heads,
                    created=datetime.now(timezone.utc).isoformat())
    raw = pack(artifact)
    write(dest, raw)
    return dict(sha256=digest(raw), samples={k: {n: h[n] for n in ("n", "correct", "steps")}
                                            for k, h in heads.items()})


def load_model(path, expected):
    private(path.parent)
    raw = read(path)
    require(digest(raw) == expected, "Wrong confidence model digest")
    model = parse(raw)
    require(model["version"] == "printed-scores-1" and model["code"] == scripts()
            and model["stage"] == STAGE and model["checkpoint"] == CHECKPOINT
            and model["fit"]["observations"] == FIT_OBSERVATIONS, "Unverified calibration procedure")
    return model


def write_scores(path, proof, expected, scores):
    private(path.parent)
    path.mkdir(mode=0o700)
    payload = b"".join(pack(row) for row in scores)
    result = dict(model_sha256=expected, input=proof, scores_sha256=digest(payload), n=len(scores),
                  no_line=sum(r["line_score"] is None for r in scores), code=scripts())
    write(path / "scored.jsonl", payload)
    write(path / "receipt.json", pack(result))
    return result


def reliability(values, gold):
    """Each observation is (estimated probability, correctness). No pseudo-score for missing predictions."""
    n = len(values)
    require(all(lc.finite(p) and 0 <= p <= 1 and type(ok) is bool for p, ok in values), "Bad score")
    bins = []
    for a, b in zip(BINS, BINS[1:]):
        sub = [(p, ok) for p, ok in values if a <= p and (p < b or p == b == 1)]
        if sub:
            bins.append(dict(lo=a, hi=b, n=len(sub), error=sum(not ok for _, ok in sub),
                             accuracy=sum(ok for _, ok in sub)/len(sub),
                             mean=math.fsum(p for p, _ in sub)/len(sub)))
    selected = {}
    for t in (.90, .99):
        subset = [ok for p, ok in values if p >= t]
        errors = len(subset) - sum(subset)
        selected[str(t)] = dict(n=len(subset), errors=errors, risk=ratio(errors, len(subset)),
                                fraction_emitted=ratio(len(subset), n), correct_per_gold=ratio(sum(subset), gold))
    return dict(n=n, errors=sum(not ok for _, ok in values), gold=gold, selected=selected, bins=bins,
                brier=ratio(math.fsum((ok-p)**2 for p, ok in values), n),
                log_loss=ratio(math.fsum(-math.log(max(1e-15, p if ok else 1-p)) for p, ok in values), n),
                ece=ratio(math.fsum(b["n"] * abs(b["accuracy"] - b["mean"]) for b in bins), n))


def brier_differences(groups):
    """Resample pairs, recomputing denominators because their word counts differ."""
    import numpy as np
    vectors = np.array([groups[g] for g in sorted(groups)])
    rng = np.random.default_rng(121729)
    deltas = []
    for _ in range(20):
        ids = rng.integers(0, len(groups), size=(100, len(groups)))
        totals = vectors[ids].sum(axis=1)
        require(np.all(totals[:, :2] > 0), "Empty bootstrap denominator")
        deltas.extend(totals[:, 2:] / totals[:, [0, 1, 1]])
    return {k: list(bounds) for k, bounds in zip(("word_ctc", "line_product", "line_minimum"),
             np.quantile(deltas, [.025, .975], axis=0).T.tolist(), strict=True)}


def evaluate(refs, rows, scores, intervals=True):
    samples = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    groups = defaultdict(lambda: [0, 0, 0., 0., 0.])
    for ref, row, score in zip(refs, rows, scores, strict=True):
        require(score["id"] == ref["id"], "Misaligned score")
        words, gold = row["words"], ref["words"]
        hits, complete, match = lc.targets(ref, row)
        require((complete is None) == (score["line_score"] is None), "Absent line score mismatch")
        group = groups[ref["group"]]
        keys = ["all", ref["condition"]]
        if ref["condition"] == "stress":
            keys.append(ref["stress_kind"])
        batch = defaultdict(list)
        for word, ok, p in zip(words, hits, score["word_scores"], strict=True):
            batch["word_raw"].append((word["score"], ok))
            batch["word_estimate"].append((p, ok))
            group[0] += 1
            group[2] += (ok - p)**2 - (ok - word["score"])**2
        if words:
            raw = [w["score"] for w in words]
            vals = [math.prod(raw), min(raw), score["line_score"]]
            for key, p in zip(("line_product", "line_minimum", "line_estimate"), vals, strict=True):
                batch[key].append((p, complete))
            group[1] += 1
            for k in (0, 1):
                group[3+k] += (complete - vals[2])**2 - (complete - vals[k])**2
        page = dict(gold=len(gold), emitted=len(words), located=len(match), correct=sum(hits),
                    missed=len(gold)-len(match), extras=len(words)-len(match), wrong=len(match)-sum(hits),
                    empty_regions=sum(not w["text"] for w in words), blank=int(not gold),
                    blank_correct=int(not gold and not words), positive=int(bool(gold)),
                    no_line=int(bool(gold) and not words), exact=int(bool(complete)),
                    blank_regions=len(words) if not gold else 0)
        for t in (90, 99):
            passed = [i for i, p in enumerate(score["word_scores"]) if p >= t / 100]
            page[f"extra_ge{t}"] = sum(i not in match for i in passed)
            page[f"wrong_matched_ge{t}"] = sum(i in match and not hits[i] for i in passed)
            page[f"blank_regions_ge{t}"] = len(passed) if not gold else 0
            page[f"blank_lines_ge{t}"] = int(not gold and bool(words) and score["line_score"] >= t / 100)
        for name in keys:
            counts[name].update(page)
            for k, values in batch.items():
                samples[name][k].extend(values)
    out = {}
    for name, c in counts.items():
        measures = {k: reliability(v, c["gold"] if k.startswith("word") else c["positive"])
                    for k, v in samples[name].items()}
        out[name] = dict(counts=dict(c), word_recall=ratio(c["correct"], c["gold"]),
                         word_precision=ratio(c["correct"], c["emitted"]),
                         positive_recall=ratio(c["exact"], c["positive"]), estimates=measures)
    return dict(groups=len(groups), scopes=out,
                brier_delta_95=brier_differences(groups) if intervals else None)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "apply", "validate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("stage" if name != "apply" else "inputs", type=Path)
        cmd.add_argument("run", type=Path)
        cmd.add_argument("model", type=Path)
        if name != "fit":
            cmd.add_argument("model_sha")
            cmd.add_argument("dest", type=Path)
        if name == "apply":
            cmd.add_argument("--inputs-sha", required=True)
    args = parser.parse_args()
    if args.command == "fit":
        result = fit(args.stage, args.run, args.model)
    else:
        model = load_model(args.model, args.model_sha)
        if args.command == "validate":
            pinned = seal(args.stage, args.run, model, args.model_sha)
            proof, refs, rows = split(args.stage, "validation", args.run, pinned)
        else:
            require(args.inputs_sha != VALIDATION, "Use validate for the sealed pool")
            proof, rows = load_run(args.run, args.inputs, args.inputs_sha)
        predictions = [lc.apply(model["heads"], r) for r in rows]
        report = evaluate(refs, rows, predictions) if args.command == "validate" else None
        result = write_scores(args.dest, proof, args.model_sha, predictions)
        if report:
            write(args.dest / "metrics.json", pack(dict(receipt=result, **report)))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
