"""Produce immutable blind CPU answers and claim scores without consulting the evaluation roster."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

if __package__:
    from . import role71_fit as fit, role71_input as blind
else:
    import role71_fit as fit, role71_input as blind

model, check, digest, write = fit.model, fit.check, fit.digest, fit.write
COUNT = {"internal": 4032, "transfer": 384}
DEV = "f7a3c3eef48a4d15d13cfc58e8abc86a50e676475fc2b9eb3ff77ac23987e07f"
TRAINER = "6acce33d00738ea63926b882dd5a75d04a7559bb5f05eb18d33e3160ff7666e6"


def internal(raw):
    """Strip development targets in a separate step. The reader accepts no supervision keys."""
    check(sha256(raw).hexdigest() == DEV, "Wrong development split")
    output = []
    for line in raw.splitlines():
        page = json.loads(line, object_pairs_hook=blind.unique)
        check(set(page) == {"id", "lines", "targets"}, "Changed source schema")
        del page["targets"]
        output.append(model.encode(page))
    data = b"".join(output)
    pin = sha256(data).hexdigest()
    blind.decode(data, pin, COUNT["internal"])
    return data, pin


def answer(pages, state):
    alphabet, linear, nets = state
    tick = perf_counter()
    rows, keys = [], []
    for _, text in pages:
        c = model.candidates(text)
        rows.append(c)
        keys.extend(k for _, k, _, _ in c)
    parsed = perf_counter()-tick
    # Score every occurrence, including both orders and repeated labels. No cross-page cache.
    tick = perf_counter()
    scores = {"logistic": model.linear_scores(linear, keys).tolist()}
    measured = dict(parse=parsed, logistic=perf_counter()-tick)
    tick = perf_counter()
    ids = model.symbols(keys, alphabet)
    measured["encode"] = perf_counter()-tick
    for name, net in nets.items():
        tick = perf_counter()
        scores[name] = model.neural_scores(net, ids)
        measured[name] = perf_counter()-tick
    check(set(scores) == set(model.MODELS) and all(len(x) == 6*len(pages) for x in scores.values()),
          "Changed score coverage")
    tick = perf_counter()
    output = []
    for i, ((key, text), items) in enumerate(zip(pages, rows, strict=True)):
        local, annotations = {}, []
        for j, (line, role, _, _) in enumerate(items):
            probs = {m: s[6*i+j] for m, s in scores.items()}
            check(local.setdefault(role, probs) == probs, "Unequal repeated-label probabilities")
            annotations.append(dict(line=line, field=role[0], scores=probs))
        decisions = model.decide(text, items, local)
        output.append(dict(id=key, answers=decisions, claims=annotations))
    measured["rules_and_decisions"] = perf_counter()-tick
    return b"".join(map(model.encode, output)), measured


def run(args):
    check(digest(Path(fit.__file__)) == TRAINER, "Different training procedure")
    fit.data.private(args.out.parent)
    check(not args.out.exists() and not args.out.is_symlink() and args.out.absolute() == args.out.resolve()
          and not args.out.resolve().is_relative_to(args.models.resolve()), "Use a fresh private output")
    pages = blind.decode(args.pages.read_bytes(), args.inputs, COUNT[args.split])
    tick = perf_counter()
    models = fit.restore(args.models, args.pin)
    load_s = perf_counter()-tick
    start = datetime.now(timezone.utc).isoformat()
    raw, times = answer(pages, models)
    args.out.mkdir(mode=0o700)
    with (args.out/"choices.jsonl").open("xb") as f:
        f.write(raw)
    return write(args.out/"summary.json", dict(source=digest(Path(__file__)), inputs=args.inputs, pin=args.pin,
        decoder=digest(Path(blind.__file__)), fit=TRAINER, n=len(pages), split=args.split,
        answers=sha256(raw).hexdigest(), start=start, finish=datetime.now(timezone.utc).isoformat(),
        readers=model.READERS, load_seconds=load_s, phases=times))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("pages", "models", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--inputs", required=True)
    cli.add_argument("--split", choices=COUNT, required=True)
    print(run(cli.parse_args()))
