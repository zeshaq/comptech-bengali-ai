"""Check the final partial update of fields11 epoch one from the same saved in-memory state."""
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

from projection_reuse import identity, digest
from train_inputs import Inputs, Prepared, tensor_digest


def checksum(torch, items):
    """Bind tensor keys, types, dimensions and semantic values, independent of storage layout."""
    result = sha256()
    for key, x in sorted(items):
        if x is None:
            raise ValueError("Missing tensor in audit")
        result.update(json.dumps([key, list(x.shape), str(x.dtype)]).encode())
        result.update(x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return result.hexdigest()


def rate(step):
    return .0002 * min(step / 30, 1.) * (1 + math.cos(math.pi * step / 3874)) / 2


def state(torch, params, optimizer):
    return (checksum(torch, params.items()),
            checksum(torch, [(key + "." + name, v) for key, p in params.items()
                             for name, v in optimizer.state[p].items()]))


def capture(torch, params, optimizer):
    saved = {}
    for name, p in params.items():
        parts = optimizer.state[p]
        if parts.keys() != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Expected the original AdamW state")
        saved[name] = p.detach().clone(), {k: x.detach().clone() for k, x in parts.items()}
    return saved, torch.get_rng_state(), torch.cuda.get_rng_state()


def restore(torch, params, optimizer, saved):
    records, cpu, gpu = saved
    with torch.no_grad():
        for name, p in params.items():
            values, history = records[name]
            p.copy_(values)
            for k, x in history.items():
                optimizer.state[p][k].copy_(x)
    optimizer.zero_grad(set_to_none=True)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)


def update(train, model, processor, params, opt, directory, batch, prepared, step, log=None):
    torch = train.torch
    opt.param_groups[0]["lr"] = rate(step)
    opt.zero_grad(set_to_none=True)
    if log is not None:
        mirror = Prepared(prepared.values, 0., 0)
        log["inputs"] = tensor_digest(torch, mirror).hex()
        log["before"] = state(torch, params, opt)
        log["rng"] = checksum(torch, [("cpu", torch.get_rng_state()), ("gpu", torch.cuda.get_rng_state())])
        handle = model.lm_head.register_forward_hook(
            lambda m, args, out: log.update(logits=checksum(torch, [("logits", out)])))
    try:
        value, n = train.loss(model, processor, directory, batch, prepared)
    finally:
        if log is not None:
            handle.remove()
    value.backward()
    if log is not None:
        log["grad"] = checksum(torch, [(name, p.grad) for name, p in params.items()])
    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
    if log is not None:
        log["clipped"] = checksum(torch, [(name, p.grad) for name, p in params.items()])
    opt.step()
    if log is not None:
        log.update(loss=value.item(), norm=norm.item(), tokens=n, after=state(torch, params, opt))
    return value.item(), n


def check(args, train):
    torch = train.torch
    profile = identity(train)
    if not args.rehearsal or not args.full or not args.fields or args.model != "base":
        raise ValueError("Only the full base fields recipe is comparable")
    torch.manual_seed(train.SEED)
    rows, dev, sources = train.partitions(args.data, True, True, True)
    snapshot = train.bench.MODELS["base"]
    processor, model = train.bench.load_model(train.bench.verify_snapshot(args.lab, snapshot), torch, train.tr)
    train.encode(processor, args.data, train.probes(rows, sources), verify_prefix=True)
    params = train.adapter.attach(model)
    opt = torch.optim.AdamW(params.values(), lr=train.LR, weight_decay=.01)
    random.Random(train.SEED).shuffle(rows)
    schedule = list(train.batches(rows))
    if len(schedule) != 1937 or len(schedule[-1]) != 4:
        raise ValueError("Incomplete schedule")
    # The fast probe performs only one warm update. Its state is deliberately different.
    prefix = schedule[:-1] if args.prefix else schedule[-2:-1]
    report = dict(profile=profile, script=digest(__file__), prefix=args.prefix, steps=len(prefix),
                  sources=sources, checkpoints=[], replay=[])
    model.train()
    start = time.monotonic()
    encode = lambda batch: train.encode(processor, args.data, batch)
    total = count = 0
    with Inputs(args.mode, torch) as inputs:
        for step, (batch, item) in enumerate(inputs.stream(prefix, encode), start=1937 - len(prefix)):
            loss, n = update(train, model, processor, params, opt, args.data, batch, item, step)
            total += loss * n
            count += n
            if step % 250 == 0 or step >= 1925:
                report["checkpoints"].append([step, total / count, state(torch, params, opt)])
                print("prefix", step, "seconds", time.monotonic() - start, flush=True)
        report["prefix_order"] = inputs.order.hexdigest()
    checkpoint = capture(torch, params, opt)
    report["before"] = state(torch, params, opt)
    for mode in ("serial", "prefetch", "prefetch", "serial"):
        restore(torch, params, opt, checkpoint)
        model.train()
        log = dict(mode=mode)
        with Inputs(mode, torch) as inputs:
            for batch, item in inputs.stream([schedule[-1]], encode):
                loss, n = update(train, model, processor, params, opt, args.data, batch, item, 1937, log)
                if args.prefix:
                    log["epoch_one_nll"] = (total + loss * n) / (count + n)
            model.eval()
            with torch.inference_mode():
                for batch, item in inputs.stream([dev["bps"][:8]], encode):
                    log["validation_input"] = tensor_digest(torch, Prepared(item.values, 0., 0)).hex()
                    value, n = train.loss(model, processor, args.data, batch, item)
                    log["validation_nll"] = value.item()
        if log["before"] != report["before"]:
            raise ValueError("Incomplete state restoration")
        report["replay"].append(log)
    attempts = report["replay"]
    report["differences"] = [k for k in attempts[0] if k != "mode"
                             and any(a[k] != attempts[0][k] for a in attempts[1:])]
    report.update(mode=args.mode, seconds=time.monotonic() - start,
                  allocated=torch.cuda.max_memory_allocated()/2**20,
                  reserved=torch.cuda.max_memory_reserved()/2**20)
    with (args.out / "audit.json").open("x") as stream:
        print(json.dumps(report, allow_nan=False, indent=2), file=stream)
    print("Differing observations", report["differences"])


if __name__ == "__main__":
    import train

    parser = train.arguments(__doc__)
    parser.add_argument("--mode", required=True, choices=("serial", "prefetch"))
    parser.add_argument("--prefix", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, exist_ok=False, parents=True)
    check(args, train)
