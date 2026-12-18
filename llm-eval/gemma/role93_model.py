"""Matched two-output supervision, checkpoint sealing and blind prediction for study 93."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import safetensors
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

import role71_model as base
import role93_data as data
from role93_data import check, encode, fingerprint, HERE


ARMS = ("direct", "separate")
TAGS = tuple(f"{arm}-{seed}" for seed in base.SEEDS for arm in ARMS)
READERS = ("null", "rules", *TAGS, *ARMS)


def environment():
    base.setup()
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    check(not torch.cuda.is_initialized() and torch.get_num_threads() == 1
          and torch.get_default_dtype() == torch.float32 and torch.are_deterministic_algorithms_enabled(),
          "Require single-thread deterministic CPU")
    return dict(torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                safetensors=safetensors.__version__, cpu_threads=1, interop=1, precision="float32")


def sources():
    check(Path(base.__file__).resolve() == HERE/"role71_model.py" and base.syntax is data.syntax
          and base.FIELD == data.FIELDS and base.SEEDS == (1217, 1218, 1219)
          and (base.BATCH, base.EPOCHS) == (32, 60), "Different encoder")
    return {**data.scripts(), "role93_model.py": fingerprint(Path(__file__))}


def table(records):
    check(len(records) == 4608 and records == sorted(records) and len({tuple(r[:2]) for r in records}) == 4608
          and all(type(k) is int and k in range(3) and isinstance(s, str) and s == s.casefold()
                  and 1 <= len(s) <= 128 and type(a) is type(b) is int and (a, b) in data.BITS
                  for k, s, a, b in records), "Expected the full training vocabulary")
    counts = data.Counter((k, a, b) for k, _, a, b in records)
    check(len(counts) == 12 and set(counts.values()) == {384}, "Wrong supervision balance")
    keys = [(k, s) for k, s, _, _ in records]
    targets = torch.tensor([[a, b] for _, _, a, b in records], dtype=torch.float32)
    alphabet = "".join(sorted(set("".join(s for k, s in keys))))
    return alphabet, base.symbols(keys, alphabet), targets


def terms(root, pin):
    data.private(root)
    meta = data.receipt(root/"summary.json", pin)
    expected = {**data.scripts(), "role93_train.py": fingerprint(HERE/"role93_train.py")}
    check(meta["split"] == "train" and meta["scripts"] == expected
          and meta["files"].keys() == {"terms.jsonl"} and
          {p.name for p in root.iterdir()} == {"terms.jsonl", "summary.json"}, "Wrong training archive")
    return table(data.lines(root/"terms.jsonl", meta["files"]["terms.jsonl"]))


def initial(seed, alphabet):
    check(seed in base.SEEDS and alphabet and "".join(sorted(set(alphabet))) == alphabet,
          "Invalid seed or training alphabet")
    torch.manual_seed(seed)
    net = base.Role(len(alphabet))
    net.head[1] = torch.nn.Linear(2 * 48 * len(base.WIDTHS), 2)
    return net


def state(net):
    h = sha256()
    for k, tensor in sorted(net.state_dict().items()):
        check(tensor.dtype == torch.float32 and tensor.device.type == "cpu"
              and torch.isfinite(tensor).all(), "Invalid state")
        h.update(k.encode() + b"\0")
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def labels(bits, arm):
    check(arm in ARMS, "Unknown method")
    return bits if arm == "separate" else bits.prod(1, keepdim=True).repeat(1, 2)


def schedule(seed, n, h):
    shuffled = torch.Generator().manual_seed(71000+seed)
    for _ in range(base.EPOCHS):
        p = torch.randperm(n, generator=shuffled)
        h.update(p.numpy().astype("<i8", copy=False).tobytes())
        yield p.split(base.BATCH)


def optimize(seed, net, ids, targets):
    check(len(ids) == len(targets) and len(ids) % base.BATCH == 0, "Partial training batch")
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01, foreach=False)
    order, losses = sha256(), []
    net.train()
    for batches in schedule(seed, len(ids), order):
        costs = []
        for take in batches:
            x = ids[take]
            x = x[:, :int((x != 0).sum(dim=1).max())]
            opt.zero_grad(set_to_none=True)
            cost = F.binary_cross_entropy_with_logits(net(x), targets[take])
            check(torch.isfinite(cost), "Nonfinite objective")
            cost.backward()
            opt.step()
            costs.append(cost.item())
        losses.append(math.fsum(costs)/len(costs))
    return losses, order.hexdigest()


def fit(root, pin, tag, out):
    cfg, code = environment(), sources()
    timestamp = datetime.now(timezone.utc).isoformat()
    data.private(out.parent)
    check(tag in TAGS, "Unknown run")
    arm, number = tag.split("-")
    seed = int(number)
    alphabet, ids, bits = terms(root, pin)
    out.mkdir(mode=0o700)
    net = initial(seed, alphabet)
    first = state(net)
    started = perf_counter()
    losses, order = optimize(seed, net, ids, labels(bits, arm))
    seconds = perf_counter() - started
    final = state(net)
    check(code == sources() and environment() == cfg and final != first, "Training drift or no update")
    again, inputs, targets = terms(root, pin)
    check(again == alphabet and torch.equal(inputs, ids) and torch.equal(targets, bits), "Inputs changed")
    path = out/"role.safetensors"
    save_file(net.state_dict(), path)
    meta = dict(tag=tag, alphabet=alphabet, environment=cfg, sources=code, train=pin, steps=8640,
                initial=first, final=final, parameters=sum(p.numel() for p in net.parameters()),
                weights=fingerprint(path), order=order, losses=losses, seconds=seconds, timestamp=timestamp)
    receipt = data.save(out/"summary.json", encode(meta))
    restore(out, tag, receipt, pin)
    return receipt


def restore(root, tag, receipt, pin):
    data.private(root)
    meta = data.receipt(root/"summary.json", receipt)
    path = root/"role.safetensors"
    data.private(path, False)
    check(tag in TAGS and meta["tag"] == tag and meta["train"] == pin and meta["weights"] == fingerprint(path)
          and meta["sources"] == sources() and meta["environment"] == environment()
          and {p.name for p in root.iterdir()} == {"summary.json", path.name}
          and meta["steps"] == 8640 and len(meta["losses"]) == 60 and min(meta["losses"]) >= 0,
          "Different or incomplete training")
    seed = int(tag.split("-")[1])
    net = initial(seed, meta["alphabet"])
    h = sha256()
    check(sum(len(b) for b in schedule(seed, 4608, h)) == 8640 and h.hexdigest() == meta["order"]
          and meta["initial"] == state(net) and sum(p.numel() for p in net.parameters()) == meta["parameters"],
          "Changed initial state or permutation")
    trained = load_file(path, device="cpu")
    check(all(x.dtype == torch.float32 for x in trained.values()), "Wrong checkpoint dtype")
    net.load_state_dict(trained, strict=True)
    check(state(net) == meta["final"] != meta["initial"], "Different weights")
    return net.eval().requires_grad_(False), meta


def models(root, pin, receipts):
    check(len(receipts) == len(set(receipts)) == len(TAGS), "Missing or duplicated state")
    loaded = {tag: restore(root/tag, tag, receipt, pin) for tag, receipt in zip(TAGS, receipts, strict=True)}
    info = {tag: v for tag, (_, v) in loaded.items()}
    check(len({v["alphabet"] for v in info.values()}) == 1
          and len({v["final"] for v in info.values()}) == 6, "Wrong alphabet or repeated model")
    for seed in base.SEEDS:
        left, right = (info[f"{arm}-{seed}"] for arm in ARMS)
        check(all(left[k] == right[k] for k in ("parameters", "initial", "order", "train", "alphabet")),
              "Unmatched training conditions")
    return {tag: net for tag, (net, _) in loaded.items()}, info


def decisions(text, candidates, probs):
    """No value, order, co-occurrence or confidence comparison enters either learned method."""
    check(set(probs) == set(TAGS) and all(len(values) == 6 and
          all(len(p) == 2 and all(type(z) is float and 0 <= z <= 1 for z in p) for p in values)
          for values in probs.values()), "Incomplete probability table")
    means = {arm: [[math.fsum(probs[f"{arm}-{s}"][i][j] for s in base.SEEDS)/3 for j in range(2)]
                   for i in range(6)] for arm in ARMS}
    decisions = dict(null=dict.fromkeys(data.syntax.FIELDS), rules=data.syntax.select(text))
    for method, scores in {**probs, **means}.items():
        selected = {key: [] for key in data.syntax.FIELDS}
        for (line, (k, _), _, _), (a, b) in zip(candidates, scores, strict=True):
            if a > .5 and b > .5:
                selected[data.syntax.FIELDS[k]].append(line)
        decisions[method] = {key: items[0] if len(items) == 1 else None for key, items in selected.items()}
    for result in decisions.values():
        data.syntax.bind(text, result)
    return decisions


@torch.inference_mode()
def predict(rows, nets, alphabet):
    candidates = [base.candidates(row["text"]) for row in rows]
    keys = [c[1] for page in candidates for c in page]
    ids = base.symbols(keys, alphabet)
    scores = {tag: torch.cat([net(batch).sigmoid() for batch in ids.split(32)]).tolist()
              for tag, net in nets.items()}
    records = []
    for i, (row, page) in enumerate(zip(rows, candidates, strict=True)):
        probabilities = {k: v[6*i:6*(i+1)] for k, v in scores.items()}
        answer = decisions(row["text"], page, probabilities)
        records.append(dict(id=row["id"], probabilities=probabilities, answers=answer))
    return records


def lock(root, train, receipts, verify=None):
    data.private(root)
    nets, details = models(root, train, receipts)
    doc = dict(sources=sources(), train=train, receipts=receipts, tags=list(TAGS),
               states={tag: details[tag]["final"] for tag in TAGS})
    path = root/"models.lock"
    if verify is None:
        alphabet, _, _ = terms(root/"train", train)
        check(all(v["alphabet"] == alphabet for v in details.values()), "Unexpected fitted alphabet")
        return data.save(path, encode(doc))
    check(data.load(path, verify) == encode(doc), "Wrong roster")
    return nets, next(iter(details.values()))["alphabet"]


def inference(root, model_pin, inputs, inputs_pin, out):
    code = sources()
    data.private(out.parent)
    states = data.receipt(root/"models.lock", model_pin)
    nets, alphabet = lock(root, states["train"], states["receipts"], model_pin)
    rows = data.blind(inputs, inputs_pin)
    started = perf_counter()
    records = predict(rows, nets, alphabet)
    seconds = perf_counter() - started
    check(code == sources() and rows == data.blind(inputs, inputs_pin)
          and {k: state(v) for k, v in nets.items()} == states["states"], "Prediction drift")
    out.mkdir(mode=0o700)
    pin = data.save(out/"decisions.jsonl", b"".join(map(encode, records)))
    return data.save(out/"summary.json", encode(dict(sources=code, models=model_pin, inputs=inputs_pin,
                                                    answers=pin, seconds=seconds, n=len(records))))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode in ("fit", "lock", "predict"):
        sub = modes.add_parser(mode, allow_abbrev=False)
        sub.add_argument("root", type=Path)
        sub.add_argument("pin")
        if mode == "fit":
            sub.add_argument("tag", choices=TAGS)
        elif mode == "lock":
            sub.add_argument("receipts", nargs=len(TAGS))
        else:
            sub.add_argument("inputs", type=Path)
            sub.add_argument("inputs_pin")
            sub.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.mode == "fit":
        print(fit(args.root/"train", args.pin, args.tag, args.root/args.tag))
    elif args.mode == "lock":
        print(lock(args.root, args.pin, args.receipts))
    else:
        print(inference(args.root, args.pin, args.inputs, args.inputs_pin, args.out))
