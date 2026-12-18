"""Offline full-pass overlap benchmark. One GPU, three readers, a fixed four-thread CPU search."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

import decoder77 as cpu
import triple77 as gpu

core = gpu.core
net, cuda, check = core.net, core.cuda, core.check
GOLD = "ba4a1d1f1215aedc619a3faf08ec5a4a7f7b1f1b7350535f95f3e503e4ee21d7"
ARMS = ("serial","overlap")
PAIRS = (ARMS, ARMS[::-1])*6


def identities(args, gold):
    """Verify every state before opening any blind arrays."""
    check(gold["version"] == "combined77-v1" and list(gold["models"]) == list(gpu.TAGS)
          and gold["lock"] == args.pin == core.LOCK and gold["inputs"] == net.BLIND_PIN
          and all(net.digest(Path(m.__file__)) == gold["pins"][Path(m.__file__).name]
                  for m in (core,gpu,cpu)), "Unexpected protocol")
    result = {}
    for tag in gpu.TAGS:
        spec = SimpleNamespace(tag=tag, pin=args.pin, lock=args.lock, checkpoint=args.states/tag)
        doc = core.observer.verify(spec)
        check(doc["condition"] == "both" and doc["pins"]["weights"] == gold["models"][tag]["weights"]
              and doc["env"]["gpu"] == core.observer.GPU, "Wrong state or environment")
        result[tag] = doc
    return result


def verify(blocks, jobs, answers, models, gold):
    """Inspect every element of the pinned outputs outside the timed interval."""
    hashes, slot, joined = {}, 0, sha256()
    raw = sha256(json.dumps(answers, sort_keys=True, separators=(",",":")).encode()).hexdigest()
    logical = sha256()
    bad = 0
    for x,(w,i,n) in zip(blocks, jobs, strict=True):
        check(x.shape == (n,3,w//4,165) and x.flags.c_contiguous and x.dtype == np.float32
              and not x.flags.writeable and np.isfinite(x).all(), "Unfilled or unexpected host block")
        joined.update(repr((x.dtype.str,x.shape)).encode())
        joined.update(memoryview(x).cast("B"))
        for k,tag in enumerate(models):
            h = hashes.setdefault(tag,{}).setdefault(str(w),sha256())
            h.update(np.ascontiguousarray(x[:,k]))
        for j in range(i,i+n):
            check(slot < len(answers), "Missing path")
            ids, markers = core.order.logical(answers[slot])
            bad += markers
            check(len(ids) <= w//4, "Impossible path length")
            logical.update((json.dumps(dict(bucket=w,slot=j,ids=ids),sort_keys=True)+"\n").encode())
            slot += 1
    logits = {tag:{w:h.hexdigest() for w,h in values.items()} for tag,values in hashes.items()}
    proof = dict(triples=joined.hexdigest(), raw=raw, logical=logical.hexdigest())
    check(slot == len(answers) and all(proof[k] == gold[k] for k in proof)
          and logits == {tag:gold["models"][tag]["logits"] for tag in models},
          "Changed FP32 bytes, raw winners or logical outputs")
    return dict(proof, logits=logits, n=slot, malformed=bad)


def measure(runner, arm, consume):
    """Expose 24 ordered events in both arms. The sole difference is the early barrier."""
    check(arm in ("eager",*ARMS),"Expected one benchmark arm")
    serialized, use_graph = arm != "overlap", arm != "eager"
    outputs, stamps = [], []
    begin = perf_counter()
    count = runner.submit(graph=use_graph)
    submit = perf_counter()
    if serialized:
        runner.synchronize()
    ready = perf_counter()
    previous = ready
    for j in range(len(runner.jobs)):
        block = runner.wait(j)
        start = perf_counter()
        outputs.extend(consume(block))
        end = perf_counter()
        stamps.append((start-previous, end-start))
        previous = end
    runner.finish()
    stop = perf_counter()
    check(count == (len(runner.jobs) if use_graph else 0), "Unexpected graph replay count")
    row = dict(arm=arm, replays=count, seconds=stop-begin, submit=submit-begin, barrier=ready-submit,
               spans=stamps, drain=stop-previous)
    return row, outputs


def memory():
    available,total = cuda.mem_get_info()
    return dict(core.memory(), device_bytes=total, free_bytes=available)


def one(runner, lib, prior, gold, arm):
    def decode(x):
        return cpu.cpu.decode(lib,x,prior,4)
    tick = perf_counter()
    runner.poison()
    cuda.reset_peak_memory_stats()
    before = memory()
    cleared = perf_counter()-tick
    row, answers = measure(runner,arm,decode)
    after = memory()
    tick = perf_counter()
    proof = verify(runner.blocks,runner.jobs,answers,gpu.TAGS,gold)
    cpu.fingerprint(prior)
    return dict(row, before=before, after=after, checked=proof, clear_seconds=cleared,
                check_seconds=perf_counter()-tick)


@torch.inference_mode()
def run(args):
    check(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
          and args.out.resolve() == args.out.absolute() and not os.path.lexists(args.out)
          and not any((p/".git").exists() for p in args.out.absolute().parents)
          and all(not args.out.resolve().is_relative_to(p.resolve())
                  for p in (args.fit,args.blind,args.states,args.gold.parent,args.lock.parent)),
          "Expected a fresh isolated output and deterministic execution")
    torch.set_num_threads(1)
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source = net.digest(Path(__file__))
    start = core.stamp()
    tick = perf_counter()
    gold = core.observer._document(args.gold, GOLD)
    states = identities(args,gold)
    inputs = net.load(args.blind, False)
    models = {tag:core.observer.restore(args.states/tag, states[tag]["pins"]["weights"]) for tag in gpu.TAGS}
    cuda.synchronize()
    loaded = perf_counter()-tick
    load_mem = memory()
    tick = perf_counter()
    lib,prior,signature = cpu.decoder(args.fit)
    check(dict(signature,smoke=cpu.smoke(lib,prior)) == gold["cpu"], "Different CPU runtime")
    decoder = perf_counter()-tick
    cuda.reset_peak_memory_stats()
    tick = perf_counter()
    runner = gpu.Runner(models,inputs)
    cuda.synchronize()
    setup = dict(seconds=perf_counter()-tick,memory=memory(),sizes=runner.sizes())
    eager = one(runner,lib,prior,gold,"eager")
    cuda.reset_peak_memory_stats()
    tick = perf_counter()
    check(runner.capture(), "Capture failed")
    capture = dict(seconds=perf_counter()-tick,memory=memory(),sizes=runner.sizes(),shapes=list(runner.graphs))
    warmup = [one(runner,lib,prior,gold,arm) for arm in ARMS]
    pairs = [[one(runner,lib,prior,gold,arm) for arm in pair] for pair in PAIRS]
    check(source == net.digest(Path(__file__)) and identities(args,gold) == states, "State changed")
    gpu._precision()
    args.out.mkdir(mode=0o700)
    net.write(args.out/"summary.json",dict(version=gold["version"],source=source,gold=GOLD,states=states,
              cpu=signature,started=start,finished=core.stamp(),load_seconds=loaded,load_memory=load_mem,
              decoder_seconds=decoder,setup=setup,eager=eager,capture=capture,warmup=warmup,pairs=pairs,
              jobs=runner.jobs,torch_threads=torch.get_num_threads(),cpu_workers=4,tf32=False,
              dtype="float32",final_memory=memory()))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("blind","fit","states","lock","gold","out"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--pin", required=True)
    run(cli.parse_args())
