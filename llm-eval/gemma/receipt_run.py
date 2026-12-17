"""Run the locked two-view prompt stream offline, with no reference fields or scripts from a model."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import cases
import inference
import snapshot

PINS = {
    "cases.py": "422bd81ab06ad992b02fae08b36bcf2347117eda39399bbc3902ecba93e7b593",
    "inference.py": "a86c6c549f329c177eb1183ec92f5d45bb7c922345e40e53cde3dbbf36100ab4",
    "snapshot.py": "b3c7c3ffcadeec72c713138d14dadaec14c37de1f1edededa95dd498aa6d1dca",
}
ENV = dict(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", VLLM_HOST_IP="127.0.0.1",
           GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="lo", OMP_NUM_THREADS="4")
RULES = dict(batch=4, devices=2, dtype="bfloat16", engine="vllm", eager=True, max_new_tokens=128,
             max_model_len=1024, memory_fraction=.90, guided=False, temperature=0, seed=42,
             prefix_cache=False, thinking=False, rows=192,
             extract_sha256="2a153768a5eca57b6042b92c5c67075c396af805f289d55941cd78328614f5e7")


def digest(raw):
    return sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(record):
    return (json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()


def sources():
    paths = [Path(m.__file__) for m in (inference, cases, snapshot)]
    require(all(not p.is_symlink() and p.resolve().parent == Path(__file__).resolve().parent for p in paths)
            and {p.name: digest(p.read_bytes()) for p in paths} == PINS
            and digest(cases.EXTRACT.encode()) == RULES["extract_sha256"], "Changed generation procedure")
    return {**PINS, "receipt_run.py": digest(Path(__file__).read_bytes())}


def read_stream(raw, expected):
    require(digest(raw) == expected, "Unexpected prompt stream")
    prompts = [json.loads(line) for line in raw.splitlines()]
    require(len(prompts) == RULES["rows"] and all(type(s) is str and 0 < len(s) <= 8192
                and s.startswith(cases.EXTRACT) for s in prompts)
            and b"".join(map(canonical, prompts)) == raw, "Expected exactly 192 canonical strings")
    return prompts


def tokens(tokenizer, text):
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, enable_thinking=False,
        add_generation_prompt=True, return_dict=True)
    ids = encoded["input_ids"]
    require(0 < len(ids) <= RULES["max_model_len"] - RULES["max_new_tokens"]
            and all(type(i) is int and i >= 0 for i in ids), "Unexpected or oversized prompt")
    return ids


def generate(engine, tokenizer, prompts):
    rows, times = [], []
    for start in range(0, len(prompts), RULES["batch"]):
        group = prompts[start:start + RULES["batch"]]
        begin = time.monotonic()
        answers = engine.generate(group, RULES["max_new_tokens"])
        duration = time.monotonic() - begin
        require(len(answers) == len(group) == RULES["batch"], "Incomplete batch")
        for answer in answers:
            require(0 < len(answer) <= RULES["max_new_tokens"], "Invalid length")
            row = inference.decode(tokenizer, len(rows), answer)
            require(row["tokens"] == len(answer) and (row["stopped"] or len(answer) == RULES["max_new_tokens"]),
                    "Inconsistent stop or cap")
            rows.append(row)
        times.append(duration)
    return rows, times


def run(args):
    require(all(os.environ.get(k) == v for k, v in ENV.items()), "Missing offline runtime flags")
    import torch
    from transformers import AutoTokenizer

    procedures = sources()
    require(torch.cuda.device_count() == 2 and not args.output.exists()
            and all(torch.cuda.get_device_name(i) == "NVIDIA L40S" for i in (0, 1)),
            "Use two reserved L40S cards and a fresh output")
    prompts = read_stream(args.prompts.read_bytes(), args.expected)
    snapshot.verify(args.checkpoint, args.manifest, args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=False)
    require(tokenizer.pad_token_id == 0, "Unexpected padding token")
    encoded = [tokens(tokenizer, text) for text in prompts]
    stamp = datetime.now(timezone.utc).isoformat()
    config = dict(checkpoint=args.checkpoint, snapshot=snapshot.CHECKPOINTS[args.checkpoint], rules=RULES,
                  prompts_sha256=args.expected, scripts=procedures, timestamp=stamp,
                  gpu=[str(torch.cuda.get_device_properties(i).uuid) for i in range(2)],
                  environment=ENV,
                  software=dict(cuda=torch.version.cuda, **{name: version(name) for name in
                                ("vllm", "torch", "transformers", "tokenizers", "compressed-tensors")}),
                  prompt_tokens=[len(s) for s in encoded], input_ids_sha256=digest(canonical(encoded)))
    args.output.mkdir(mode=0o700)
    (args.output / "config.json").write_bytes(canonical(config))
    begin = time.monotonic()
    engine = inference.Vllm(args.snapshot, 2, RULES["batch"], memory_fraction=RULES["memory_fraction"])
    load = time.monotonic() - begin
    begin = time.monotonic()
    engine.generate([tokens(tokenizer, "বাংলায় অভিবাদন জানাও।")], 8)
    warmup = time.monotonic() - begin
    rows, times = generate(engine, tokenizer, encoded)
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
    parser.add_argument("--checkpoint", choices=snapshot.CHECKPOINTS, required=True)
    parser.add_argument("--expected", required=True)
    run(parser.parse_args())
