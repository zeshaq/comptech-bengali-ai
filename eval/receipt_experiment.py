"""Bind the two-view Gemma benchmark to the official printed crops and reading receipts."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import printed_confidence as pc
import receipt_chain as chain
import receipt_run as runner
from printed_evidence import digest, read, require, private, write

METADATA = "905fec500343b0dfbcf1f9af5be22e2b813cdfd63d4f2fed91c330076a87171a"
OBSERVATIONS = "d97766e1ef05c9afba96299e47f8cd6fd93edf445e99f6bb1a0617918870f97d"
OBS_SUMMARY = "490c2b052750a7038335c8e372390db3d78ab2f1af70147192af4d7accc95f6a"
SCORER = "ce9a290f49d0ffe7794e141a709a07712ca4dce34ebb35f2c3cbf96345bdd1de"
IMAGE = "vllm/vllm-openai@sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff"
MODELS = ("base", "bangla")


def order(n):
    """Preserve contiguous A/B pairs and alternate which input view runs first."""
    require(n > 0 and n % 4 == 0, "Require groups of four complete records")
    return [(view, i) for j in range(n//4) for view in (chain.VIEWS[::-1] if j % 2 else chain.VIEWS)
            for i in range(j*4, j*4 + 4)]


def materials(stage, run):
    private(stage)
    chain.fixture.contract()
    require(digest(read(Path(chain.__file__))) == SCORER, "Unreviewed scorer")
    raw = read(stage / "metadata.json")
    require(digest(raw) == METADATA, "Wrong receipt inventory")
    meta = pc.parse(raw)
    sources = []
    for tag in ("refs", "receipts"):
        raw = read(stage / (tag + ".jsonl"))
        require(digest(raw) == meta[tag + "_sha256"], "Wrong labels or roles")
        sources.append([pc.parse(line) for line in raw.splitlines()])
    refs, docs = sources
    proof, observed = pc.load_run(run, stage / "inputs", meta["inputs_sha256"])
    require(proof["observations"] == OBSERVATIONS and proof["summary"] == OBS_SUMMARY
            and len(refs) == len(observed) == 432 and len(docs) == 96
            and all(ref["id"] == obs["id"] for ref, obs in zip(refs, observed, strict=True)),
            "Wrong receipt observations")
    by_id = {o["id"]: o for o in observed}
    prompts = []
    for view, idx in order(len(docs)):
        doc = docs[idx]
        text = doc["source"] if view == "source" else chain.ocr_text(doc, by_id)
        prompts.append(runner.cases.EXTRACT + text)
    stream = b"".join(map(runner.canonical, prompts))
    require(runner.read_stream(stream, digest(stream)) == prompts, "Prompt roundtrip failure")
    return stream, (refs, docs, observed)


def plan(stream):
    return dict(models=list(MODELS), prompts=digest(stream), sources=runner.sources(), settings=runner.RULES,
                image=IMAGE, observations=OBSERVATIONS, scorer=SCORER, panel=METADATA,
                launcher=digest(read(Path(runner.__file__).with_name("receipt_lab.sh"))),
                snapshots={k: list(runner.snapshot.CHECKPOINTS[k]) for k in MODELS},
                evaluator=digest(read(Path(__file__))), validator=pc.scripts())


def stage_inputs(path, stream):
    private(path.parent)
    path.mkdir(mode=0o700)
    lock = pc.pack(dict(plan(stream), created=datetime.now(timezone.utc).isoformat()))
    write(path / "prompts.jsonl", stream)
    write(path / "lock.json", lock)
    return dict(prompts=digest(stream), lock=digest(lock))


def verify(path, stream, pin):
    private(path)
    raw = read(path / "lock.json")
    require(digest(raw) == pin and read(path / "prompts.jsonl") == stream, "Unreviewed submission")
    lock = pc.parse(raw)
    require(lock == dict(plan(stream), created=lock["created"]), "Manifest changed")
    return lock


def split_outputs(docs, rows, lengths, times):
    slots = order(len(docs))
    require(len(rows) == len(lengths) == len(slots) == len(times) * 4
            and all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in times)
            and all(type(v) is int and 1 <= v <= 896 for v in lengths), "Incomplete inference counts")
    views, data = {}, {}
    for view in chain.VIEWS:
        indices = [idx for idx, (tag, _) in enumerate(slots) if tag == view]
        results = []
        for i in indices:
            require(type(rows[i]["key"]) is int and rows[i]["key"] == i, "Changed generation order")
            results.append(dict(rows[i], key=docs[slots[i][1]]["id"]))
        t = sorted(times[i//4] for i in indices if i % 4 == 0)
        seconds = math.fsum(t)
        views[view] = results
        data[view] = dict(seconds=seconds, output_tokens=sum(r["tokens"] for r in results),
                          input_tokens=sum(lengths[i] for i in indices), requests_s=len(indices)/seconds,
                          batch_p50=t[math.ceil(.5 * len(t))-1], batch_p95=t[math.ceil(.95 * len(t))-1])
    return views, data


def memory(path, devices):
    """Cross-check NVML samples, available memory and exact image recorded by the launcher."""
    require(read(path / "image").decode().strip() == IMAGE, "Unpinned runtime image")
    rows = list(csv.reader(read(path / "inventory.csv").decode().splitlines(), skipinitialspace=True))[1:]
    inventory = {uuid.removeprefix("GPU-"): (name, driver, int(total.split()[0]), int(free.split()[0]))
                 for uuid, name, driver, total, free in rows}
    ids = [uuid.removeprefix("GPU-") for uuid in devices]
    require(len(rows) == 2 and set(ids) == inventory.keys()
            and all(name == "NVIDIA L40S" and free >= 43000 for name, _, _, free in inventory.values()),
            "Inconsistent device inventory or headroom")
    series = {gpu: [] for gpu in ids}
    for _, gpu, value, _, _ in csv.reader(read(path / "gpu.csv").decode().splitlines(), skipinitialspace=True):
        series[gpu.removeprefix("GPU-")].append(int(value))
    require(all(len(s) >= 2 for s in series.values()), "No device samples")
    return [dict(driver=inventory[g][1], samples=len(series[g]), peak_mib=max(series[g]),
                 minimum_free_mib=inventory[g][2]-max(series[g])) for g in ids]


def validate_model(path, model, lock, start, docs):
    private(path)
    raw = read(path / "summary.json")
    report = pc.parse(raw)
    config = pc.parse(read(path / "config.json"))
    require(set(report) == set(config) | {"load_seconds", "warmup_seconds", "batch_seconds",
                                         "answers_sha256", "ended"}
            and all(report[k] == v for k, v in config.items()) and report["checkpoint"] == model
            and report["environment"] == runner.ENV
            and report["scripts"] == lock["sources"] and report["rules"] == lock["settings"]
            and report["snapshot"] == lock["snapshots"][model] and report["prompts_sha256"] == lock["prompts"]
            and len(set(report["gpu"])) == len(report["gpu"]) == 2, "Inconsistent hardware or recipe")
    end = datetime.fromisoformat(report["ended"])
    require(start < datetime.fromisoformat(report["timestamp"]) < end, "Wrong run order")
    answers = read(path / "answers.jsonl")
    require(digest(answers) == report["answers_sha256"], "Unbound output")
    rows = [pc.parse(line) for line in answers.splitlines()]
    result, timing = split_outputs(docs, rows, report["prompt_tokens"], report["batch_seconds"])
    require(report["load_seconds"] > 0 and report["warmup_seconds"] > 0, "Missing warm-up")
    proof = dict(measured=timing, devices=memory(path, report["gpu"]),
                 load_seconds=report["load_seconds"], warmup_seconds=report["warmup_seconds"],
                 summary_sha256=digest(raw), answers_sha256=digest(answers))
    return end, {k: config[k] for k in ("input_ids_sha256", "prompt_tokens", "software", "gpu")}, result, proof


def score(path, lock, inputs):
    answers, receipts, controls = {}, {}, None
    last = datetime.fromisoformat(lock["created"])
    for name in MODELS:
        last, evidence, answers[name], receipts[name] = validate_model(path / name, name, lock, last, inputs[1])
        require(controls is None or evidence == controls, "Hardware, tokenization or dependency mismatch")
        controls = evidence
    return dict(prompts_sha256=lock["prompts"], software=controls["software"],
                input_ids_sha256=controls["input_ids_sha256"], timing=receipts,
                metrics=chain.compare(*inputs, answers))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "verify", "score"))
    for name in ("receipts", "observations", "path"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lock-sha")
    args = parser.parse_args()
    stream, fixtures = materials(args.receipts, args.observations)
    if args.command == "stage":
        out = stage_inputs(args.path, stream)
    else:
        lock = verify(args.path, stream, args.lock_sha)
        out = score(args.path, lock, fixtures) if args.command == "score" else dict(verified=True)
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
