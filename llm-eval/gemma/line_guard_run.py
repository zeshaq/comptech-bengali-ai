"""Offline, label-free comparison of unconstrained and schema-constrained line selection."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import os
from pathlib import Path
import time

import line_roles_run as prior
from line_roles_run import prompts, runner
from receipt_run import canonical, digest, require

PAGES = "e091c0da6e62b0cf645aecfbdbaceb2af54b5ed10b5c418f799dfff73b23d96d"
ORIGINAL = "4517964a47eba7feb09579fdc79f9f852321f9f0521cf7653b3a828e3f1f2e87"
TEXTS = "a03266e7ac7ede308b03cd8d25ecf7ccada04ea75b5cffff1d9dc00c089aedb6"
DECODERS = ("free", "schema")
MODES = tuple((prompt, decoder) for prompt in prompts.CONDITIONS for decoder in DECODERS)
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": list(prompts.FIELDS),
    "properties": {name: {"anyOf": [{"type": "integer", "enum": list(range(1, 9))},
                                    {"type": "null"}]} for name in prompts.FIELDS},
}
WARM = "বাংলায় অভিবাদন জানাও।"


def schedule():
    """Same pages and order within every batch. Balance positions and ordered adjacencies."""
    b = prompts.BATCH
    return [(MODES[mode], i)
            for start in range(0, prompts.N, b) for mode in ORDERS[(start//b) % 4]
            for i in range(start, start+b)]


def sources():
    manifest = prior.sources()
    path = Path(__file__)
    require(manifest["line_roles_run.py"] == "0d7a9cd9dcad75da4d22133e4538be3954a82f503170ec3ed0f544f222706e17"
            and not path.is_symlink() and path.resolve().parent == Path(prior.__file__).resolve().parent,
            "Changed upstream runner")
    return {**manifest, path.name: digest(path.read_bytes())}


def rules():
    return dict({k: v for k, v in prior.rules().items() if k != "guided"}, rows=len(schedule()),
                schema=SCHEMA, schema_field_order=list(SCHEMA["properties"]), modes=MODES,
                order=ORDERS, schedule_sha256=digest(canonical(schedule())), warmup=list(DECODERS))


def blind(raw, expected):
    require(digest(raw) == expected == PAGES, "Unexpected blind file")
    stream = prompts.build(raw)
    require(digest(canonical(stream)) == ORIGINAL, "Unrecognized original prompts")
    table = dict(zip(prompts.schedule(), stream, strict=True))
    texts = [table[p, i] for (p, _), i in schedule()]
    require(len(texts) == 960 and digest(canonical(texts)) == TEXTS, "Changed paired inputs")
    return texts


class Engine(runner.inference.Vllm):
    def request(self, ids, limit, decoder):
        require(decoder in DECODERS, "No matching decoder")
        options = {}
        if decoder == "schema":
            from vllm.sampling_params import StructuredOutputsParams
            options["structured_outputs"] = StructuredOutputsParams(json=SCHEMA)
        params = self.sampling(temperature=0, max_tokens=limit, stop_token_ids=runner.inference.EOS,
                               detokenize=False, **options)
        results = self.model.generate([{"prompt_token_ids": row} for row in ids], params, use_tqdm=False)
        require([r.prompt_token_ids for r in results] == ids and all(len(r.outputs) == 1 for r in results),
                "Generation did not preserve the batch")
        return [list(r.outputs[0].token_ids) for r in results]


def generate(engine, tokenizer, encoded):
    plan = schedule()
    rows, times = [], []
    b, limit = prompts.BATCH, runner.RULES["max_new_tokens"]
    require(len(encoded) == len(plan) == 960 and b == runner.RULES["batch"], "Incomplete schedule")
    for start in range(0, len(plan), b):
        mode = plan[start][0]
        require(all(m == mode for m, _ in plan[start:start+b]), "Mixed batch")
        begin = time.monotonic()
        replies = engine.request(encoded[start:start+b], limit, mode[1])
        times.append(time.monotonic()-begin)
        require(len(replies) == b, "Incomplete batch")
        for reply in replies:
            require(0 < len(reply) <= limit and all(type(i) is int and i >= 0 for i in reply),
                    "Unexpected output path")
            row = runner.inference.decode(tokenizer, len(rows), reply)
            require(row["tokens"] == len(reply) and (row["stopped"] or len(reply) == limit),
                    "Inconsistent stop or cap")
            rows.append(dict(row, ids=reply))
    return rows, times


def run(args):
    require(all(os.environ.get(k) == v for k, v in runner.ENV.items()), "Missing offline flags")
    import torch
    from transformers import AutoTokenizer

    require(torch.cuda.device_count() == 2 and not args.output.exists() and not args.output.is_symlink()
            and all(torch.cuda.get_device_name(i) == "NVIDIA L40S" for i in (0, 1)),
            "Use two reserved L40S cards and a fresh output")
    procedures = sources()
    stream = blind(args.prompts.read_bytes(), args.expected)
    runner.snapshot.verify(args.checkpoint, args.manifest, args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=False)
    require(tokenizer.pad_token_id == 0, "Unexpected padding token")
    encoded = [runner.tokens(tokenizer, text) for text in stream]
    config = dict(checkpoint=args.checkpoint, snapshot=runner.snapshot.CHECKPOINTS[args.checkpoint],
                  rules=rules(), inputs_sha256=args.expected, prompts_sha256=digest(canonical(stream)),
                  scripts=procedures, timestamp=datetime.now(timezone.utc).isoformat(),
                  gpu=[str(torch.cuda.get_device_properties(i).uuid) for i in range(2)],
                  environment=runner.ENV, software=dict(cuda=torch.version.cuda, **{name: version(name) for name in
                      ("vllm", "torch", "transformers", "tokenizers", "compressed-tensors")}),
                  prompt_tokens=[len(s) for s in encoded], input_ids_sha256=digest(canonical(encoded)))
    args.output.mkdir(mode=0o700)
    (args.output / "config.json").write_bytes(canonical(config))
    begin = time.monotonic()
    engine = Engine(args.snapshot, 2, prompts.BATCH, memory_fraction=runner.RULES["memory_fraction"])
    load = time.monotonic()-begin
    warm = {}
    for mode in DECODERS:
        begin = time.monotonic()
        engine.request([runner.tokens(tokenizer, WARM)], 8, mode)
        warm[mode] = time.monotonic()-begin
    rows, times = generate(engine, tokenizer, encoded)
    raw = b"".join(map(canonical, rows))
    (args.output / "answers.jsonl").write_bytes(raw)
    summary = dict(config, load_seconds=load, warmup=warm, batch_seconds=times, answers_sha256=digest(raw),
                   ended=datetime.now(timezone.utc).isoformat())
    (args.output / "summary.json").write_bytes(canonical(summary))
    print("Completed", args.checkpoint, len(rows), "requests in", sum(times), "generation seconds")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("prompts", "snapshot", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", choices=runner.snapshot.CHECKPOINTS, required=True)
    parser.add_argument("--expected", required=True)
    run(parser.parse_args())
