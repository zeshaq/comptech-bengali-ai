"""Bind the fitted readers, private tokenizer checks and blind answers before scoring study 71."""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path

import role71_run as run
from receipt_run import canonical, digest, require
from line_guard_study import utc, positive, validate
from line_roles_study import FILES
from role_study import IMAGE, MODELS, SOFTWARE, memory, private, read, strict

TEST = "9a53589f647509aa5db05cad2b6497cc4628f41e8c9d31db65c2c2f3cd334ee4"
INTERNAL = "c99e0a46d029a1c63037807bd68095e98c0288d2ed043e1efcdf114497410cae"
STATE = "0947583305c88c89da958c7448fff62b141bdbc04dbac0255c3d66a707cbe5d0"
PREFLIGHT = "b7da6ed96966919d9e3f05c5eee7eaf29761f9762d9d55fb8ec8619367fde12f"
ENCODED = "f372ad06b8c39842c156418d008619ab9a5a7ab18c23f1218aae6e94e174a0b6"
GPU = ["480c1357-07d4-73b0-fb63-e9b6b214bea3", "250306ec-c907-1efa-0d59-fd09a7258468"]
PROCEDURES = ("line_roles_metrics.py", "line_roles_control.py", "line_guard_study.py", "role_study.py",
              "line_roles_study.py", "score.py", "ROLE71-METHOD.md", "ROLE71-EVAL.md", "role71_lab.sh",
              "role71_fit.py", "role71_model.py", "role71_train_data.py", "role71_eval.py", "role71_predict.py",
              "role71_study.py")
PINS = {"role71_eval.py": "66f56f32913227d69c2b603d8b18a109d8743832c72d6d09c5f2ea9ec6c7606f",
        "role71_predict.py": "fb0fad96e09dc1371e2fe0cf3937589831d8be3982b2ddcc78112bc0ab6653cf",
        "role71_run.py": "00e41e6ee33614e5246d0cee18c3716b4ba7eea6b9e3cbdf5e51dab74835ec50",
        "role71_lab.sh": "e666a9c51f2e8b8df8be2709ad2318c743d0e855ff8b7116eef991311d7a87c4"}
HELPERS = {"role71-source.sha256": "5153c874c8b9851401f56ef06294eab6ca72a6a623de6b3c56d0731268812c9e",
           "role71-helpers.sha256": "93813612e17437f6e16d1a71e064e44cc2d60c4479803daa95c64a712fa6b38d",
           "role71-local.sh": "e1f5d0eacdabc86e98c600c7b14822762565d38e87d5a5c7418e0e3cbeaeda10"}


def save(path, result):
    raw = canonical(result)
    with path.open("xb") as f:
        f.write(raw)
    require(read(path) == raw, "Receipt write mismatch")
    return digest(raw)


def preflight(folder):
    raw = read(folder/"base.preflight")
    require(raw == read(folder/"bangla.preflight") and digest(raw) == PREFLIGHT, "Drift between tokenizers")
    pre = strict(raw)
    lengths = pre["prompt_tokens"]
    expect = dict(inputs_sha256=run.PAGES, prompts_sha256=run.TEXTS, scripts=run.sources(), rules=run.rules(),
                  prompt_tokens=lengths, input_ids_sha256=ENCODED)
    require(canonical(expect) == raw and len(lengths) == run.N and all(type(n) is int for n in lengths)
            and (min(lengths), max(lengths), sum(lengths)) == (460, 539, 189414), "Changed preflight")
    return pre


def plan(root):
    import role71_predict as small
    folder = root/"text71"
    for path in (root, folder, root/"role71-internal", root/"role71-test", root/"role71-test/inputs"):
        small.fit.data.private(path)
    procedures = {name:digest(read(Path(__file__).with_name(name))) for name in PROCEDURES}
    require(all((procedures | run.sources())[k] == v for k, v in PINS.items()) and
            all(digest(read(root/k)) == v for k, v in HELPERS.items()), "Different source or wrapper")
    for manifest in ("role71-source.sha256", "role71-helpers.sha256"):
        for line in read(root/manifest).decode().splitlines():
            h, path = line.split("  ")
            require(digest(read(root/path)) == h, "Unexpected staged copy")
    test = root/"role71-test"
    require(digest(read(test/"summary.json")) == TEST, "Wrong test stage")
    run.blind(read(test/"inputs/pages.jsonl"), run.PAGES)
    small.blind.decode(read(root/"role71-internal/pages.jsonl"), INTERNAL, 4032)
    trained = root/"role71-models"
    small.fit.restore(trained, STATE)
    record = small.fit.document(trained/"models.lock", STATE)
    require(utc(record["start"]) < utc(record["finished"]) < datetime.now(timezone.utc), "Unexpected fit dates")
    return dict(test=TEST, internal=INTERNAL, models=STATE, readers=small.model.READERS, fit=small.fit.PIN,
                fit_ended=record["finished"], files=procedures, env=run.runner.ENV, image=IMAGE,
                snapshots=run.runner.snapshot.CHECKPOINTS, preflight=preflight(folder), devices=GPU,
                software=SOFTWARE, order=MODELS, helpers=HELPERS, draws=5000, rng=7101)


def check_lock(root, pin):
    raw = read(root/"text71/lock.json")
    require(digest(raw) == pin, "Different inference lock")
    lock = strict(raw)
    require(raw == canonical(dict(plan(root), created=lock["created"])) and
            utc(lock["fit_ended"]) < utc(lock["created"]), "Study drift")
    return lock


def performance(rows, times, lengths):
    require(type(times) is list and len(rows) == len(lengths) == len(times)*4 == run.N
            and all(positive(v) for v in times), "Different schedule")
    for i, row in enumerate(rows):
        validate(row, i)
    spent = math.fsum(times)
    output = sum(row["tokens"] for row in rows)
    return dict(seconds=spent, batches=len(times), input_tokens=sum(lengths), output_tokens=output,
                requests_per_second=len(rows)/spent, output_tokens_per_second=output/spent,
                p50=sorted(times)[math.ceil(.50*len(times))-1], p95=sorted(times)[math.ceil(.95*len(times))-1])


def verify_gpu(folder, model, after, pre):
    path = folder/model
    private(path)
    hashes = {name:digest(read(path/name)) for name in FILES}
    require({p.name for p in path.iterdir()} == set(FILES) and read(folder/(model+".hashes")) ==
            "".join(f"{h}  {k}\n" for k, h in hashes.items()).encode(), "Transfer mismatch")
    expected = dict(rows=run.N, prompts=ENCODED, answers=hashes["answers.jsonl"], source=PINS["role71_run.py"])
    require(read(folder/(model+".replay")) == canonical(expected), "Missing CPU token replay")
    report = strict(read(path/"summary.json"))
    fixed = dict(pre, checkpoint=model, snapshot=run.runner.snapshot.CHECKPOINTS[model], gpu=GPU,
                 environment=run.runner.ENV, software=SOFTWARE, timestamp=report["timestamp"])
    require(read(path/"config.json") == canonical(fixed)
            and report.keys() == {*fixed, "answers_sha256", "ended", "batch_seconds", "load_seconds", "warmup"}
            and all(canonical(report[k]) == canonical(v) for k, v in fixed.items())
            and hashes["answers.jsonl"] == report["answers_sha256"], "Different recipe")
    start, end, warm = utc(report["timestamp"]), utc(report["ended"]), report["warmup"]
    require(after < start < end and positive(report["load_seconds"]) and type(warm) is dict
            and warm.keys() == {"schema"} and positive(warm["schema"]), "Invalid clock or warmup")
    rows = [strict(line) for line in read(path/"answers.jsonl").splitlines()]
    stats = performance(rows, report["batch_seconds"], pre["prompt_tokens"])
    duration = stats["seconds"] + report["load_seconds"] + warm["schema"]
    require(duration <= (end-start).total_seconds()+.1, "Bad timing")
    devices = memory(path, GPU)
    require(all(d["samples"] >= duration*3 for d in devices), "Incomplete sampler")
    return rows, dict(measured=stats, devices=devices, load_seconds=report["load_seconds"], warmup=warm,
                      hashes=hashes), end


def verify_cpu(root, lock, split, replay):
    import role71_predict as small
    internal = split == "internal"
    stage = root/("role71-internal" if internal else "role71-test/inputs")
    folder = root/("role71-internal/run" if internal else "text71/small")
    pin = INTERNAL if internal else run.PAGES
    small.fit.data.private(folder)
    require({p.name for p in folder.iterdir()} == {"choices.jsonl", "summary.json"}, "Unexpected CPU files")
    pages = small.blind.decode(read(stage/"pages.jsonl"), pin, small.COUNT[split])
    raw = read(folder/"choices.jsonl")
    result = read(folder/"summary.json")
    summary = strict(result)
    fixed = dict(answers=digest(raw), source=PINS["role71_predict.py"], inputs=pin, pin=STATE,
                 decoder=run.DECODER, fit=lock["files"]["role71_fit.py"], n=len(pages), split=split,
                 readers=small.model.READERS)
    phases = summary["phases"]
    require(result == canonical_cpu(fixed, summary) and
            set(phases) == {*small.model.MODELS, "parse", "encode", "rules_and_decisions"}
            and all(positive(t) for t in phases.values()) and positive(summary["load_seconds"])
            and utc(lock["created"]) < utc(summary["start"]) < utc(summary["finish"])
            and math.fsum(phases.values()) <= (utc(summary["finish"])-utc(summary["start"])).total_seconds()+.1,
            "CPU answer source or timing mismatch")
    rows = [strict(line) for line in raw.splitlines()]
    require([row["id"] for row in rows] == [key for key,_ in pages], "Wrong order or size")
    if replay:
        rebuilt, _ = small.answer(pages, small.fit.restore(root/"role71-models", STATE))
        require(rebuilt == raw, "CPU probability or decision replay failed")
    return rows, dict(summary=digest(result), answers=digest(raw), phases=phases, load_seconds=summary["load_seconds"])


def canonical_cpu(fixed, summary):
    from role71_model import encode
    return encode(dict(fixed, **{k: summary[k] for k in ("phases", "start", "finish", "load_seconds")}))


def evidence(root, pin, replay=False):
    lock = check_lock(root, pin)
    gpu, cpu, views = {}, {}, {}
    after = utc(lock["created"])
    for model in MODELS:
        views[model], gpu[model], after = verify_gpu(root/"text71", model, after, lock["preflight"])
    for split in ("transfer", "internal"):
        views[split], cpu[split] = verify_cpu(root, lock, split, replay)
    return views, dict(inference=pin, gpu=gpu, cpu=cpu)


def sealed(root, pin, receipt, replay=True):
    raw = read(root/"text71/answers.lock")
    require(digest(raw) == receipt, "Different answer lock")
    views, info = evidence(root, pin, replay)
    require(raw == canonical(info), "Changed inputs, procedure or answers")
    return views, info


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("mode", choices=("lock", "check", "seal"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--pin")
    args = cli.parse_args()
    folder = args.root/"text71"
    if args.mode == "lock":
        require({f.name for f in folder.iterdir()} == {m+".preflight" for m in MODELS}
                and not (args.root/"role71-internal/run").exists(), "Lock before inference")
        print(save(folder/"lock.json", dict(plan(args.root), created=datetime.now(timezone.utc).isoformat())))
    elif args.mode == "check":
        print(check_lock(args.root, args.pin)["created"])
    else:
        _, info = evidence(args.root, args.pin)
        print(save(folder/"answers.lock", info))
