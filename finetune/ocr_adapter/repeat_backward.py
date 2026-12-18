"""Differentiate one retained graph repeatedly, then isolate one text attention operation."""
from collections import Counter
from contextlib import nullcontext
import json
import os
import random
from unittest.mock import patch

from projection_reuse import digest, identity
import replay_step
from train_inputs import Inputs, Prepared, tensor_digest


def operations(tensor):
    frontier = [tensor.grad_fn]
    seen = set()
    while frontier:
        op = frontier.pop()
        if op is not None and op not in seen:
            seen.add(op)
            frontier.extend(child for child, _ in op.next_functions)
    return dict(Counter(type(op).__name__ for op in seen))


def repeat(torch, output, targets, repeats, upstream=None):
    """Retain the identical graph, inputs and upstream cotangent for every comparison."""
    if repeats < 2 or not targets:
        raise ValueError("Require repeated observations and at least one tensor")
    fingerprints, changed = [], {}
    for i in range(repeats):
        grads = torch.autograd.grad(output, tuple(targets.values()), grad_outputs=upstream,
                                    retain_graph=True, allow_unused=False)
        fingerprints.append(replay_step.checksum(torch, zip(targets, grads)))
        if not i:
            first = {name: g.detach().clone() for name, g in zip(targets, grads)}
        if fingerprints[i] != fingerprints[0]:
            for name, g in zip(targets, grads):
                diff = first[name].float() - g.float()
                count = torch.count_nonzero(diff).item()
                if count:
                    row = changed.setdefault(name, dict(runs=0, max_count=0, max_abs=0.))
                    row.update(runs=row["runs"] + 1, max_count=max(row["max_count"], count),
                               max_abs=max(row["max_abs"], diff.abs().max().item()))
    return dict(first_sha256=fingerprints[0], distinct=len(set(fingerprints)),
                trials=repeats, same_as_first=fingerprints.count(fingerprints[0]),
                changed=changed), first


def one_graph(torch, loss, params, sample):
    result, first = repeat(torch, loss, {**params, "out": sample["out"]}, 8)
    result.update(loss=loss.item(), operations=operations(loss))
    grad = first["out"]
    leaves = {key: x.detach().requires_grad_(True)
              for key, x in zip(("q", "k", "v"), sample["args"], strict=True)}
    if sample["kw"].get("dropout_p", 0) != 0:
        raise ValueError("Expected zero dropout for isolated backward")
    output = torch.nn.functional.scaled_dot_product_attention(*leaves.values(), **sample["kw"])
    if not torch.equal(output, sample["out"]):
        raise ValueError("Could not reconstruct attention")
    isolated, _ = repeat(torch, output, leaves, 24, grad)
    isolated.update(shapes={k: list(x.shape) for k, x in leaves.items()},
                    upstream=replay_step.checksum(torch, [("grad", grad)]),
                    inputs=replay_step.checksum(torch, leaves.items()), operations=operations(output))
    result["attention"] = isolated
    return result


def evaluate(train, args):
    if not (args.model == "base" and args.rehearsal and args.full and args.fields):
        raise ValueError("Expected the fields11 full base recipe")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch")
    torch = train.torch
    report = dict(profile=identity(train), runner=digest(__file__),
                  helper=digest(replay_step.__file__), modes={})
    torch.manual_seed(train.SEED)
    rows, _, sources = train.partitions(args.data, True, True, True)
    folder = train.bench.verify_snapshot(args.lab, train.bench.MODELS["base"])
    processor, model = train.bench.load_model(folder, torch, train.tr)
    train.encode(processor, args.data, train.probes(rows, sources), verify_prefix=True)
    params = train.adapter.attach(model)
    optimizer = torch.optim.AdamW(params.values(), lr=train.LR, weight_decay=.01)
    random.Random(train.SEED).shuffle(rows)
    schedule = list(train.batches(rows))
    if len(schedule) != 1937 or len(schedule[-1]) != 4 or len(params) != 144:
        raise ValueError("Expected the original schedule and adapter")
    model.train()
    encode = lambda batch: train.encode(processor, args.data, batch)
    with Inputs("serial", torch) as inputs:
        for batch, item in inputs.stream(schedule[-2:-1], encode):
            replay_step.update(train, model, processor, params, optimizer, args.data, batch, item, 1936)
    initial = replay_step.capture(torch, params, optimizer)
    report.update(state=replay_step.state(torch, params, optimizer), sources=sources)
    func = torch.nn.functional
    attn = torch.nn.attention
    sdpa = func.scaled_dot_product_attention

    def capture(*pos, **kw):
        # Never modify the frozen visual encoder's algorithm in this probe.
        ctx = (attn.sdpa_kernel(attn.SDPBackend.MATH)
               if mode == "math" and any(x.requires_grad for x in pos) else nullcontext())
        with ctx:
            output = sdpa(*pos, **kw)
        if output.requires_grad:
            if sample["calls"] == args.layer:
                sample.update(args=pos, kw=kw, out=output)
            sample["calls"] += 1
        return output

    for mode in ("default", "strict", "math", "default_again"):
        replay_step.restore(torch, params, optimizer, initial)
        torch.use_deterministic_algorithms(mode == "strict")
        sample = dict(calls=0)
        try:
            with Inputs("serial", torch) as inputs, patch.object(func, "scaled_dot_product_attention", capture):
                for batch, item in inputs.stream(schedule[-1:], encode):
                    fingerprint = tensor_digest(torch, Prepared(item.values, 0., 0)).hex()
                    loss, n = train.loss(model, processor, args.data, batch, item)
            if sample["calls"] != 18 or "out" not in sample:
                raise ValueError("No text attention observed")
            ctx = attn.sdpa_kernel(attn.SDPBackend.MATH) if mode == "math" else nullcontext()
            with ctx:
                result = one_graph(torch, loss, params, sample)
            result.update(inputs=fingerprint, calls=sample["calls"], layer=args.layer, tokens=n)
        except RuntimeError as exc:
            if mode != "strict" or "determin" not in str(exc).lower():
                raise
            result = dict(unsupported=str(exc)[:300])
        finally:
            torch.use_deterministic_algorithms(False)
        if replay_step.state(torch, params, optimizer) != report["state"]:
            raise ValueError("Probe changed parameters or optimizer")
        report["modes"][mode] = result
        print(mode, result.get("distinct"), result.get("attention", {}).get("distinct"), flush=True)
        sample.clear()
    report["allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    with (args.out / "audit.json").open("x") as stream:
        print(json.dumps(report, allow_nan=False, indent=2), file=stream)


if __name__ == "__main__":
    import train

    parser = train.arguments(__doc__)
    parser.add_argument("--layer", type=int, choices=range(18), default=17)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, exist_ok=False, parents=True)
    evaluate(train, args)
