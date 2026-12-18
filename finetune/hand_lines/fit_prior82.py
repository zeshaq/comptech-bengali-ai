"""Train or verify the three frozen CPU next-character models using only the original integer targets."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import safetensors
from safetensors.torch import load as deserialize, save as serialize
import torch

if __package__:
    from . import ctc_beam as beam, recurrent82 as net
else:
    import ctc_beam as beam
    import recurrent82 as net

check = beam.check
INITIAL = {
    1217: "ba23e3121f384fb28783c43d52452c2ceb872d9c215d8ae85905e19f64716235",
    1218: "a48946f59bd858c9a42726571f5c0bd9562ce3301de4f126d576ab30cf87216e",
    1219: "02e58cc611fe36701a5ada4cd0a42acea33a7bab292500e319bd20150f4ff4c4",
}
ORDERS = {
    1217: "67f95dba8483cf463095a8e4e376c5dccb68a47b001a9e231619eb64c6879390",
    1218: "b97ddcfe027937430a9311512d5290bbf8b8688aad4a111d81eb4bda19a903c5",
    1219: "47bfc9c701086b2f75fbf75f6d0b8303d040c84c8ac137201103c64d7d60ecd3",
}
CODE = {
    "RERANK82.md": "f8fa9ecc7ac0295568e9821e70d5354e64ac6f468409504cfa24344c92465e1c",
    "recurrent82.py": "4e5f39c007c8f2955f59e3e113a596b16e751477c952d606dbb0b931077525a0",
    "ctc_beam.py": "424d699c057a20008ba8b4cadb8b32c51f6ca9e3089143d5353e21d5e5648a2a",
}
ROWS = "a25eae5fe83d31c1ed2121120d17ce62f3c90e85285f37ca573b2ecd21d0c3b6"
WEIGHTS, SUMMARY = "final.safetensors", "summary.json"
ENV = dict(torch="2.6.0+cu124", numpy="2.5.1", safetensors="0.8.0", threads=4)


def dump(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False)+"\n").encode()


def sha(raw):
    return sha256(raw).hexdigest()


def local(folder):
    check(folder.is_dir() and folder.absolute() == folder.resolve() and folder.stat().st_uid == os.getuid()
          and not folder.stat().st_mode & 0o077 and not any((p/".git").exists()
          for p in (folder, *folder.resolve().parents)), "Use private local storage outside Git")


def write(path, data):
    with path.open("xb") as f:
        f.write(data)
    check(read(path, sha(data)) == data, "Incomplete write")
    return sha(data)


def read(path, pin):
    local(path.parent)
    check(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid()
          and path.stat().st_nlink == 1 and not path.stat().st_mode & 0o077, "Expected private regular file")
    return beam._pinned(path, pin)


def sources():
    here = Path(__file__).resolve()
    check(all(Path(m.__file__).resolve() == here.with_name(name)
              for m, name in ((beam, "ctc_beam.py"), (net, "recurrent82.py"))), "Wrong character modules")
    for name, pin in CODE.items():
        beam._pinned(here.with_name(name), pin)
    return {**CODE, here.name: sha(here.read_bytes())}


def runtime():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized() and
          torch.get_num_interop_threads() == 1 and torch.are_deterministic_algorithms_enabled() and
          torch.backends.mkldnn.enabled and torch.get_default_dtype() == torch.float32 and
          dict(torch=str(torch.__version__), numpy=np.__version__, safetensors=safetensors.__version__,
               threads=torch.get_num_threads()) == ENV, "Unexpected training environment")


def setup():
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    runtime()


def config(seed):
    check(type(seed) is int and seed in net.SEEDS, "Unexpected seed")
    return dict(seed=seed, initial=INITIAL[seed], order=ORDERS[seed], sources=sources(), fit=beam.FIT_PIN,
                rows=ROWS, n=11234, tokens=474874, steps=1840, batch=net.BATCH, epochs=net.EPOCHS,
                parameters=net.PARAMETERS, runtime=ENV)


def prepare(fit, seed):
    rows = list(beam._training_rows(fit))
    check(len(rows) == 11234 and sum(map(len, rows)) == 474874 and
          sha(b"".join(bytes([len(row)])+row for row in rows)) == ROWS, "Changed fit inventory")
    g = torch.Generator().manual_seed(seed+82000)
    schedule = [net.batches(rows, g) for _ in range(net.EPOCHS)]
    check(all(len(s) == 92 for s in schedule) and
          sha(json.dumps(schedule, separators=(",", ":")).encode()) == ORDERS[seed], "Changed schedule")
    return rows, schedule


def optimize(model, rows, schedule):
    opt = torch.optim.AdamW(model.parameters(), lr=net.rate(1), weight_decay=.01, foreach=False)
    history, steps = [], 0
    model.train()
    for epoch, batches in enumerate(schedule, 1):
        seen, total = 0, 0.
        for group in opt.param_groups:
            group["lr"] = net.rate(epoch)
        for ids in batches:
            batch = net.matrix([rows[j] for j in ids])
            count = int(batch.count_nonzero())
            opt.zero_grad(set_to_none=True)
            loss = net.objective(model(batch), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=False)
            opt.step()
            steps += 1
            seen += count
            total += count*loss.item()
        check(seen == 474874 and 0 < total < math.inf, "Invalid loss or exposure")
        history.append(total/seen)
    check(steps == 1840 and len(history) == net.EPOCHS, "Lost update")
    return history


def load(folder, seed, pin):
    """Verify and restore one model without accessing any training or observation data."""
    raw = read(folder/SUMMARY, pin)
    info = json.loads(raw)
    check(dump(info) == raw and dump(info["config"]) == dump(config(seed)) and
          {p.name for p in folder.iterdir()} == {SUMMARY, WEIGHTS} and info["final"] != INITIAL[seed] and
          len(info["losses"]) == net.EPOCHS and all(type(x) is float and 0 < x < math.inf
          for x in (info["seconds"], *info["losses"])), "Changed fit report")
    data = deserialize(read(folder/WEIGHTS, info["weights"]))
    model = net.Model()
    schema = model.state_dict()
    check(data.keys() == schema.keys() and all(t.shape == schema[k].shape and t.dtype == schema[k].dtype
          for k,t in data.items()), "Unexpected layer layout")
    model.load_state_dict(data, strict=True)
    check(net.state(model) == info["final"] and net.probe(model.eval()) == info["probe"],
          "Model or held synthetic probe changed")
    return model, info


def train(fit, folder, seed):
    local(folder.parent)
    check(not os.path.lexists(folder), "Reserve a fresh fit destination")
    settings = config(seed)
    rows, schedule = prepare(fit, seed)
    torch.manual_seed(seed)
    model = net.Model()
    check(net.state(model) == INITIAL[seed], "Unexpected initialization")
    folder.mkdir(mode=0o700)
    started = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    losses = optimize(model, rows, schedule)
    seconds = perf_counter()-begin
    runtime()
    check(settings == config(seed), "Sources changed during fitting")
    weights = write(folder/WEIGHTS, serialize(model.state_dict()))
    report = dict(config=settings, started=started, seconds=seconds, losses=losses, weights=weights,
                  final=net.state(model), probe=net.probe(model.eval()))
    pin = write(folder/SUMMARY, dump(report))
    _, verified = load(folder, seed, pin)
    check(verified == report, "Fit record did not round-trip")
    return pin


def verify(root, pins):
    local(root)
    check(len(pins) == len(set(pins)) == len(net.SEEDS), "Supply three fit pins")
    models, states = [], []
    for seed, pin in zip(net.SEEDS, pins, strict=True):
        model, info = load(root/str(seed), seed, pin)
        models.append(model)
        states.append(info["final"])
    check(len(set(states)) == len(net.SEEDS), "Duplicate training result")
    return models, dict(sources=sources(), pins=pins, states=states, seeds=list(net.SEEDS))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("folder", type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", type=int, choices=net.SEEDS)
    group.add_argument("--seal", nargs=3)
    cli.add_argument("--fit", type=Path)
    args = cli.parse_args()
    setup()
    if args.seed:
        check(args.fit is not None, "Supply private fit arrays")
        print(train(args.fit, args.folder/str(args.seed), args.seed))
    else:
        check(args.fit is None, "Model verification takes no array path")
        _, body = verify(args.folder, args.seal)
        print(write(args.folder/"models.lock", dump(body)))
