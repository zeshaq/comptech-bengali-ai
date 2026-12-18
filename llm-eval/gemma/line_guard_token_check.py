"""Verify the exact stored prompt and answer tokens without GPU access or model inference."""
import argparse
import json
from pathlib import Path

import line_guard_run as run
from receipt_run import canonical, digest, require


def verify(tokenizer, texts, config, responses):
    ids = [run.runner.tokens(tokenizer, text) for text in texts]
    require(config["input_ids_sha256"] == digest(canonical(ids))
            and config["prompt_tokens"] == list(map(len, ids)), "Prompt tokens changed")
    rows = [json.loads(line) for line in responses.splitlines()]
    require(len(rows) == len(ids) == len(run.schedule()), "Incomplete records")
    checked = []
    for i, row in enumerate(rows):
        tokens = row["ids"]
        require(type(tokens) is list and 1 <= len(tokens) <= 128
                and all(type(x) is int and x >= 0 for x in tokens), "Invalid token")
        item = run.runner.inference.decode(tokenizer, i, tokens)
        require(len(tokens) == item["tokens"] and (item["stopped"] or len(tokens) == 128),
                "Mismatched termination")
        checked.append(canonical(dict(item, ids=tokens)))
    require(b"".join(checked) == responses, "Answer tokens changed")
    return dict(rows=len(rows), prompts=digest(canonical(ids)), answers=digest(responses),
                source=digest(Path(__file__).read_bytes()))


if __name__ == "__main__":
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model", "config", "answers", "inputs"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    texts = run.blind(args.inputs.read_bytes(), run.PAGES)
    report = verify(tokenizer, texts, json.loads(args.config.read_bytes()), args.answers.read_bytes())
    print(canonical(report).decode(), end="")
