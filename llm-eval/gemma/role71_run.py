"""Study 71. Paired offline receipt choices using the frozen revision B schema and instruction."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import line_guard_run as old
import role71_input as pages
from line_guard_run import prompts, runner, canonical, digest, require

PAGES = "2cbac8b5ca639375d0b6eb024a495a5a97aedf945edc6c4446118972e009f11f"
TEXTS = "4b8b336fc6020c87012ba1c7de66aff5d3d3a12f7712b477038a612fc4fffdb3"
N = 384
UPSTREAM = "79ad4695e7a0ac4b332324497ef1aacdde31507d9b29a930b7487108bca34774"
DECODER = "918aecf0842239d2f03df9b3465714be62e4a14537cfe3073b0f21277a51b94a"


def sources():
    manifest = old.sources()
    root = Path(old.__file__).resolve().parent
    for path in (Path(__file__), Path(pages.__file__)):
        require(not path.is_symlink() and path.resolve().parent == root, "Wrong runtime location")
        manifest[path.name] = digest(path.read_bytes())
    require(len(manifest) == 9 and manifest["line_guard_run.py"] == UPSTREAM
            and manifest["role71_input.py"] == DECODER, "Changed runtime")
    return manifest


def rules():
    require(N % prompts.BATCH == 0 and runner.RULES["batch"] == prompts.BATCH == 4
            and runner.RULES["max_new_tokens"] == 128, "Changed batch or cap")
    return dict({k: v for k, v in runner.RULES.items() if k not in ("guided", "extract_sha256")},
                documents=N, rows=N, prompt="precise", decoder="schema", schema=old.SCHEMA,
                schema_field_order=list(old.SCHEMA["properties"]), warmup=["schema"],
                prefix_sha256=digest(prompts.PREFIX["precise"].encode()))


def blind(raw, expected):
    require(expected == PAGES, "Wrong comparison")
    texts = [prompts.compose("precise", text) for _, text in pages.decode(raw, expected, N)]
    require(digest(canonical(texts)) == TEXTS, "Unexpected prompt stream")
    return texts


def decode(tokenizer, key, tokens):
    limit = runner.RULES["max_new_tokens"]
    require(type(tokens) is list and 0 < len(tokens) <= limit
            and all(type(i) is int and i >= 0 for i in tokens), "Invalid output token path")
    row = runner.inference.decode(tokenizer, key, tokens)
    require(row["tokens"] == len(tokens) and (row["stopped"] or len(tokens) == limit),
            "Inconsistent stop or cap")
    return dict(row, ids=tokens)


def generate(engine, tokenizer, encoded):
    b = prompts.BATCH
    require(len(encoded) == N, "Incomplete schedule")
    rows, times = [], []
    for start in range(0, N, b):
        tick = time.monotonic()
        replies = engine.request(encoded[start:start+b], runner.RULES["max_new_tokens"], "schema")
        times.append(time.monotonic()-tick)
        require(len(replies) == b, "Incomplete batch")
        for reply in replies:
            rows.append(decode(tokenizer, len(rows), reply))
    return rows, times


def replay(tokenizer, encoded, config, responses):
    inputs = digest(canonical(encoded))
    require(len(encoded) == N and config["input_ids_sha256"] == inputs
            and config["prompt_tokens"] == list(map(len, encoded))
            and config["inputs_sha256"] == PAGES and config["prompts_sha256"] == TEXTS
            and config["scripts"] == sources() and config["rules"] == rules(), "Different prompts or recipe")
    rows = [json.loads(line, object_pairs_hook=pages.unique) for line in responses.splitlines()]
    require(len(rows) == N and b"".join(canonical(decode(tokenizer, i, r["ids"])) for i, r in
            enumerate(rows)) == responses, "Different answer tokens")
    return dict(rows=N, prompts=inputs, answers=digest(responses), source=digest(Path(__file__).read_bytes()))


def run(args):
    from transformers import AutoTokenizer
    require(os.environ.get("HF_HUB_OFFLINE") == "1", "Missing offline flag")
    procedures = sources()
    stream = blind(args.prompts.read_bytes(), args.expected)
    if args.mode == "generate":
        require(all(os.environ.get(k) == v for k, v in runner.ENV.items()), "Missing isolated runtime flags")
        require(args.checkpoint and args.manifest and args.output and
                not args.output.exists() and not args.output.is_symlink(), "Missing inputs or stale output")
        runner.snapshot.verify(args.checkpoint, args.manifest, args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=False)
    require(tokenizer.pad_token_id == 0, "Unexpected padding token")
    encoded = [runner.tokens(tokenizer, text) for text in stream]
    inputs = dict(inputs_sha256=args.expected, prompts_sha256=digest(canonical(stream)), scripts=procedures,
                  prompt_tokens=list(map(len, encoded)), input_ids_sha256=digest(canonical(encoded)), rules=rules())
    if args.mode == "check":
        print(canonical(inputs).decode(), end="")
        return
    if args.mode == "replay":
        config = json.loads((args.output/"config.json").read_bytes(), object_pairs_hook=pages.unique)
        report = replay(tokenizer, encoded, config, (args.output/"answers.jsonl").read_bytes())
        print(canonical(report).decode(), end="")
        return

    import torch
    require(torch.cuda.device_count() == 2 and all(torch.cuda.get_device_name(i) == "NVIDIA L40S"
            for i in (0, 1)), "Use two reserved L40S cards")
    config = dict(inputs, checkpoint=args.checkpoint, snapshot=runner.snapshot.CHECKPOINTS[args.checkpoint],
                  timestamp=datetime.now(timezone.utc).isoformat(),
                  gpu=[str(torch.cuda.get_device_properties(i).uuid) for i in range(2)],
                  environment=runner.ENV, software=dict(cuda=torch.version.cuda, **{name: version(name) for name in
                      ("vllm", "torch", "transformers", "tokenizers", "compressed-tensors")}))
    args.output.mkdir(mode=0o700)
    (args.output/"config.json").write_bytes(canonical(config))
    tick = time.monotonic()
    engine = old.Engine(args.snapshot, 2, prompts.BATCH, memory_fraction=runner.RULES["memory_fraction"])
    load = time.monotonic()-tick
    tick = time.monotonic()
    engine.request([runner.tokens(tokenizer, old.WARM)], 8, "schema")
    warm = time.monotonic()-tick
    rows, times = generate(engine, tokenizer, encoded)
    raw = b"".join(map(canonical, rows))
    (args.output/"answers.jsonl").write_bytes(raw)
    summary = dict(config, load_seconds=load, warmup=dict(schema=warm), batch_seconds=times,
                   answers_sha256=digest(raw), ended=datetime.now(timezone.utc).isoformat())
    (args.output/"summary.json").write_bytes(canonical(summary))
    print("Completed", args.checkpoint, len(rows), "requests in", sum(times), "generation seconds")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("prompts", "snapshot", "manifest", "output"):
        cli.add_argument("--"+name, type=Path, required=name in ("prompts", "snapshot"))
    cli.add_argument("--checkpoint", choices=runner.snapshot.CHECKPOINTS)
    cli.add_argument("--mode", choices=("check", "replay", "generate"), required=True)
    cli.add_argument("--expected", required=True)
    run(cli.parse_args())
