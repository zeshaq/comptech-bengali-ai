"""Blind five-way boundary comparison with each frozen mixed reader."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
from safetensors import safe_open

import ink
import observe_spacing as obs
import read_fields as fields
import tracking_lock as lock
from ink import digest, require
from observe_spacing import trial


def context(folder, state, device):
    model = obs.net.Network("context")
    schema = model.state_dict()
    with safe_open(folder/"context.safetensors", framework="pt", device="cpu") as source:
        require(source.metadata() == dict(config=digest(folder/"config.json"))
                and set(source.keys()) == set(schema), "Model metadata mismatch")
        tensors = {k: source.get_tensor(k) for k in schema}
    require(all(t.shape == schema[k].shape and t.dtype == schema[k].dtype and torch.isfinite(t).all()
                for k,t in tensors.items()), "Invalid context parameters")
    model.load_state_dict(tensors, strict=True)
    require(trial.fingerprint(model) == state, "Changed context model")
    return model.to(device).eval()


def setup(args, manifest):
    profile = argparse.Namespace(model=args.parent, weights=args.weights, head="narrow", mask="robust")
    narrow, dev, proof, robust = trial.initialize(profile)
    require(proof == manifest["narrow"] and trial.fingerprint(narrow) == manifest["frozen"]
            and sha256(str(torch.cuda.get_device_properties(0).uuid).encode()).hexdigest() == lock.GPU,
            "Unexpected extractor or device")
    mixed = manifest["models"][str(args.seed)]
    expected = fields.MODELS[f"numbers42-mixed-{args.seed}"]
    require(mixed["model_sha256"] == expected and digest(args.model/"config.json") == mixed["config_sha256"]
            and digest(args.model/"training.json") == mixed["training_sha256"], "Wrong reader fit")
    model, _ = obs.read.load(args.model, expected, dev)
    require(trial.fingerprint(model.cuts) == manifest["cuts"] == trial.INITIAL
            and trial.fingerprint(model.reader) == mixed["reader"], "Reader or parent cuts changed")
    heads = {k:context(getattr(args,k), v["state"], dev) for k,v in manifest["heads"].items()}
    return model, narrow, heads, robust, dev


def project(line, info):
    require(info["extent"] == list(line.extent) and [(a,b) for a,b,_ in info["gaps"]] == line.gaps,
            "Candidate geometry moved")
    cuts = [logit >= 0 for _,_,logit in info["gaps"]]
    require([w["box"] for w in info["words"]] == line.regions(cuts), "Word boundaries changed")
    return dict(extent=info["extent"], gaps=info["gaps"], boxes=[w["box"] for w in info["words"]])


@torch.inference_mode()
def process(folder, items, output, runtime):
    model, narrow, heads, robust, device = runtime
    all_rows = {a: [] for a in lock.METHODS}
    gaps = {a: sha256() for a in lock.METHODS}
    times = []
    for start in range(0, len(items), 32):
        tick = time.monotonic()
        batch = items[start:start+32]
        pixels = [ink.load_image(folder, item) for item in batch]
        original = [ink.Line.observe(p) for p in pixels]
        revised = [robust(p) for p in pixels]
        for method in lock.METHODS:
            lines = original if method == "original" else revised
            if method in ("original","parent"):
                trail = obs.observer.observe(model, lines, device)
            else:
                rule, extra = ("relative", model.cuts) if method == "relative" else ("context", heads[method])
                scores = obs.decisions(rule, narrow, extra, lines, device)
                trail = obs.read_regions(model, lines, scores, device)
            for item, line, info in zip(batch, lines, trail, strict=True):
                gaps[method].update(lock.dump(dict(id=item["id"], **project(line, info))))
                all_rows[method].append(dict(item, words=info["words"]))
        torch.cuda.synchronize()
        times.append(time.monotonic()-tick)
    output.mkdir(mode=0o700)
    receipts = {}
    for method,rows in all_rows.items():
        path = output/f"{method}.jsonl"
        fields.write(path,rows)
        receipts[method] = dict(sha256=digest(path), geometry=gaps[method].hexdigest(),
                                regions=sum(len(r["words"]) for r in rows), n=len(rows))
    return dict(receipts=receipts, batch_seconds=times)


def run(args):
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and not args.out.is_symlink() and not args.out.exists()
            and not any((p/".git").exists() for p in args.out.resolve().parents), "Fresh private offline run only")
    seal = lock.seal({k:getattr(args,k) for k in lock.FITS}, args.readers)
    require(not args.lock.is_symlink() and digest(args.lock) == args.pin and args.lock.read_bytes() == lock.dump(seal),
            "Incomplete or changed model lock")
    start = datetime.now(timezone.utc).isoformat()
    runtime = setup(args,seal)
    args.out.mkdir(mode=0o700)
    summaries = {}
    for k,pin in lock.INPUTS.items():
        root = getattr(args,k)
        items = ink.manifest(root,pin)
        require(len(items) == lock.SIZES[k], "Expected complete input set")
        summaries[k] = process(root, items, args.out/k, runtime)
    model, narrow, heads, _, _ = runtime
    require(trial.fingerprint(model.reader) == seal["models"][str(args.seed)]["reader"]
            and trial.fingerprint(model.cuts) == seal["cuts"] and trial.fingerprint(narrow) == seal["frozen"]
            and all(trial.fingerprint(h) == seal["heads"][k]["state"] for k,h in heads.items()), "State drift")
    report = dict(seed=args.seed, lock=args.pin, tag=f"numbers42-mixed-{args.seed}", panels=summaries,
                  timestamp=start, script=digest(Path(__file__)), gpu=lock.GPU, torch=torch.__version__,
                  cuda=torch.version.cuda, benchmark=torch.backends.cudnn.benchmark,
                  tf32=torch.backends.cuda.matmul.allow_tf32, conv_tf32=torch.backends.cudnn.allow_tf32,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    path = args.out/"summary.json"
    path.write_bytes(lock.dump(report))
    print(args.seed,digest(path))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("parent","weights","model","readers","lock","out",*lock.FITS,*lock.INPUTS):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--pin",required=True)
    parser.add_argument("--seed",type=int,choices=lock.SEEDS,required=True)
    run(parser.parse_args())
