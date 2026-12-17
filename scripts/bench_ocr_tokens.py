"""Observe probabilities for each unmodified greedy OCR answer. Development only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import bench_ocr as bench

LOADER = "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7"
MERGE = "7dbeb29802d3e68345a18f59c663e966a4a3106d125180be8ade765997867def"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def trace(ids, distributions, torch):
    """Normalize each generation score vector. Include EOS once and exclude all later pads."""
    if (ids.ndim != 2 or ids.shape[1] != len(distributions)
            or not 1 <= len(distributions) <= bench.DECODE["max_new_tokens"]):
        raise ValueError("Missing generation scores")
    top, probability = [], []
    for t, scores in enumerate(distributions):
        if scores.ndim != 2 or scores.shape[0] != ids.shape[0]:
            raise ValueError("Invalid step scores")
        values = torch.softmax(scores.float(), dim=-1)
        if t == 0:
            first_eos = values[:, 2].clone()
        top.append(scores.argmax(dim=1))
        probability.append(values.gather(1, ids[:, t:t+1]).squeeze(1))
    answers = []
    for tokens, chosen, probs, stop in zip(ids.tolist(), torch.stack(top, dim=1).tolist(),
                                           torch.stack(probability, dim=1).tolist(),
                                           first_eos.tolist(), strict=True):
        n = tokens.index(2) + 1 if 2 in tokens else bench.DECODE["max_new_tokens"]
        if (n > len(tokens) or tokens[:n] != chosen[:n] or any(tokens[n:])
                or not 0 <= stop <= probs[0] or not all(0 < p <= 1 for p in probs[:n])):
            raise ValueError("Non-greedy or inconsistent probability trace")
        answers.append(dict(token_probs=probs[:n], first_eos=stop))
    return answers


def attach(model, rows, out, torch):
    """Scope the observer to a fresh process. No changes to score values or decoding policy."""
    generate = model.generate
    warm = None
    cursor = 0
    path = out / "token_stats.jsonl"
    record = dict(script=digest(__file__), loader=LOADER)

    def observe(**kwargs):
        nonlocal cursor, warm
        result = generate(**kwargs, return_dict_in_generate=True, output_scores=True)
        width = kwargs["input_ids"].shape[1]
        if not torch.equal(result.sequences[:, :width], kwargs["input_ids"]):
            raise ValueError("Prefix changed")
        ids = result.sequences[:, width:]
        stats = trace(ids, result.scores, torch)
        if warm is None:
            warm = ids.clone(), stats
        else:
            if cursor == 0 and (not torch.equal(warm[0], ids) or stats != warm[1]):
                raise ValueError("Warmup drift")
            with path.open("x" if cursor == 0 else "a") as stream:
                for row, item in zip(rows[cursor:cursor + len(stats)], stats, strict=True):
                    print(json.dumps(dict(item, id=row["id"]), allow_nan=False), file=stream)
            cursor += len(stats)
            if cursor == len(rows):
                record.update(images=cursor, sha256=digest(path))
        return result.sequences

    model.generate = observe
    return record


def run(args):
    import torch

    rows = bench.load_records(args.input)
    if (digest(bench.__file__) != LOADER
            or any(r.keys() != {"id", "img", "image_sha256"}
                   or not re.fullmatch("[a-f0-9]{64}", r["id"])
                   or r["img"] not in (r["id"] + ".png", r["id"] + ".jpg") for r in rows)):
        raise ValueError("Require pinned runner and anonymous inputs")

    def instrument(model):
        info = {}
        if args.adapter:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune" / "ocr_adapter"))
            import adapter
            if digest(adapter.__file__) != MERGE:
                raise ValueError("Adapter code changed")
            info.update(adapter.merge(model, args.adapter, bench.MODELS[args.model].revision))
        info.update(token_probe=attach(model, rows, args.out, torch))
        if args.adapter:
            info["token_probe"]["merge"] = MERGE
        return info

    args.limit, args.batch_size = None, 8
    bench.run(args, adapt=instrument)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", choices=bench.MODELS, required=True)
    parser.add_argument("--adapter", type=Path)
    run(parser.parse_args())
