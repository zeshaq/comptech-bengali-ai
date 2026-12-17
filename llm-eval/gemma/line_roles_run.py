"""Evaluate both revision B selectors on a label-free snapshot in isolated vLLM."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import os
from pathlib import Path
import time

import receipt_run as runner
from receipt_run import canonical, digest, require
import line_roles_b_prompt as prompts

PAGES = "5c1022b317c6bcdc7f5baa91116d27c16e46757d054043ce359dad4cb98adb66"
TEXTS = "21362dacca0f172e756bbe4f441490c604821f689438f3c3aafedb4d91ced82a"


def sources():
    manifest = runner.sources()
    require(manifest["receipt_run.py"] == "4491ab7afb738a1a5073b56f7f967d2a80778744a5e0bcb04cacd99313e394f6",
            "Unreviewed runtime")
    for module in (Path(__file__), Path(prompts.__file__)):
        require(not module.is_symlink() and module.resolve().parent == Path(__file__).resolve().parent,
                "Unexpected script")
        manifest[module.name] = digest(module.read_bytes())
    require(manifest["line_roles_b_prompt.py"] == "76673e0417549c41389cbd7e4779259bed73ec4e3f23259b8f5e2b6b757ccd6b",
            "Changed instruction source")
    return manifest


def rules():
    require(prompts.BATCH == runner.RULES["batch"] and len(prompts.schedule()) == 480, "Changed design")
    return dict({k: v for k, v in runner.RULES.items() if k != "extract_sha256"},
                rows=len(prompts.schedule()), documents=prompts.N,
                prefix_sha256={mode: digest(p.encode()) for mode, p in prompts.PREFIX.items()})


def blind(raw, expected):
    require(digest(raw) == expected == PAGES, "Unexpected blind input file")
    texts = prompts.build(raw)
    require(len(texts) == rules()["rows"] and all(1 <= len(s) <= 8192 for s in texts),
            "Invalid text length")
    require(digest(canonical(texts)) == TEXTS, "Changed scheduled prompts")
    return texts


def run(args):
    require(all(os.environ.get(k) == v for k, v in runner.ENV.items()), "Missing offline runtime flags")
    import torch
    from transformers import AutoTokenizer

    require(torch.cuda.device_count() == 2 and not args.output.exists()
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
    engine = runner.inference.Vllm(args.snapshot, 2, prompts.BATCH, memory_fraction=runner.RULES["memory_fraction"])
    load = time.monotonic() - begin
    begin = time.monotonic()
    engine.generate([runner.tokens(tokenizer, "বাংলায় অভিবাদন জানাও।")], 8)
    warmup = time.monotonic() - begin
    rows, times = runner.generate(engine, tokenizer, encoded)
    raw = b"".join(map(canonical, rows))
    (args.output / "answers.jsonl").write_bytes(raw)
    summary = dict(config, load_seconds=load, warmup_seconds=warmup, batch_seconds=times,
                   answers_sha256=digest(raw), ended=datetime.now(timezone.utc).isoformat())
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
