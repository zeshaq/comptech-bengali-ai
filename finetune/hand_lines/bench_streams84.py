"""Compare a single and two alternating CUDA streams through complete CPU decoding."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import torch
import bench_combined77 as old

gpu, core, cpu, net = old.gpu, old.core, old.cpu, old.net
cuda, check = old.cuda, old.check
PLAN = "aad979cfde909d6bcfdfda1f0f280d0b7f272151ce592f42bbf238ebfecd04e5"
INHERITED = "47949af31609c1a9e32e5c93ea7bb5b5ee55f52e832e424951d5d02b1c979cf6"
ARMS = ("single", "alternate")
PAIRS = (ARMS, ARMS[::-1])*6


def sources():
    check(net.digest(Path(old.__file__)) == INHERITED
          and net.digest(Path(__file__).with_name("STREAMS84.md")) == PLAN, "Changed timing or plan")
    return dict(source=net.digest(Path(__file__)), plan=PLAN, inherited=INHERITED)


class Runner(gpu.Runner):
    """Give each stream its own graph and input per shape. Reuse the host slabs and events."""

    @torch.inference_mode()
    def __init__(self, models, arrays):
        super().__init__(models, arrays)
        self._streams = (self._stream, cuda.Stream())
        check(self._streams[0] != self._streams[1], "Expected distinct streams")
        self._images = {(0,*key):x for key,x in self._images.items()}
        with cuda.stream(self._streams[1]):
            for w,n in dict.fromkeys(self._keys):
                self._images[1,w,n] = core.buffer((n,48,w), torch.uint8, "cuda")
        self._verified = []
        self._schedule = None
        cuda.synchronize()

    def select(self, arm):
        check(self._state == "idle" and self._schedule is None, "Unfinished pass")
        if not self.graphs:
            check(type(arm) is int and arm == len(self._verified) < 2, "Warm each stream in order")
            self._schedule = [arm]*len(self.jobs)
        else:
            check(arm in ARMS, "Unknown schedule")
            self._schedule = [0 if arm == "single" else j%2 for j in range(len(self.jobs))]

    @torch.inference_mode()
    def submit(self, graph):
        check(self._state == "ready" and self._schedule is not None and graph is bool(self.graphs),
              "Missing schedule, wrong mode or incomplete previous pass")
        check(not graph or tuple(self.graphs) == tuple(self._images), "Incomplete graph inventory")
        gpu._precision()
        self._state = "submitting"
        self._cursor, self._serial = 0, False
        self._issued = []
        replays = 0
        for j, lane in enumerate(self._schedule):
            key = (lane, *self._keys[j])
            # The context switch, copy order and event work are identical in both arms.
            with cuda.stream(self._streams[lane]):
                host, images = self._host[j], self._images[key]
                host.copy_(self._sources[j])
                images.copy_(host, non_blocking=True)
                if graph:
                    captured, triples = self.graphs[key]
                    captured.replay()
                    replays += 1
                else:
                    triples = gpu.forward(self.models, images)
                    self._pending.append(triples)
                self._sink[j].copy_(triples, non_blocking=True)
                self._events[j].record()
                self._issued.append(lane)
        self._state = "queued"
        return replays

    def one(self, lib, prior, gold, arm):
        self.select(arm)
        eager = not self.graphs
        row = old.one(self, lib, prior, gold, "eager" if eager else "overlap")
        check(self._state == "idle" and self._issued == self._schedule, "Incomplete dispatch")
        if eager:
            self._verified.append(arm)
        self._schedule = None
        return dict(row, lanes=self._issued)

    @torch.inference_mode()
    def capture(self):
        check(self._state == "idle" and self._schedule is None and self._warmed
              and self._verified == [0,1] and not self.graphs, "Require two verified eager passes")
        gpu._ready(self.models)
        self._state = "capturing"
        # Clearing the second eager pass invalidated stream zero's GPU inputs.
        # Every pinned slice still contains exactly its most recent eager input.
        last = {shape:j for j,shape in enumerate(self._keys)}
        for (lane,w,n),images in self._images.items():
            with cuda.stream(self._streams[lane]):
                images.copy_(self._host[last[w,n]], non_blocking=True)
        cuda.synchronize()
        for key,images in self._images.items():
            graph = cuda.CUDAGraph()
            # No shared graph memory pool. Replays on different lanes may overlap.
            with cuda.graph(graph, stream=self._streams[key[0]]):
                triples = gpu.forward(self.models, images)
            self.graphs[key] = graph, triples
        check(not cuda.is_current_stream_capturing(), "CUDA capture still active")
        for stream in self._streams:
            with cuda.stream(stream):
                check(not cuda.is_current_stream_capturing(), "Runner stream still capturing")
        cuda.synchronize()
        self._state = "idle"
        return True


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
    pins = sources()
    start = core.stamp()
    tick = perf_counter()
    gold = core.observer._document(args.gold, old.GOLD)
    states = old.identities(args,gold)
    inputs = net.load(args.blind, False)
    models = {tag:core.observer.restore(args.states/tag, states[tag]["pins"]["weights"]) for tag in gpu.TAGS}
    cuda.synchronize()
    loaded = perf_counter()-tick
    load_mem = old.memory()
    tick = perf_counter()
    lib,prior,signature = cpu.decoder(args.fit)
    check(dict(signature,smoke=cpu.smoke(lib,prior)) == gold["cpu"], "Different CPU runtime")
    decoder = perf_counter()-tick
    cuda.reset_peak_memory_stats()
    tick = perf_counter()
    runner = Runner(models,inputs)
    cuda.synchronize()
    setup = dict(seconds=perf_counter()-tick,memory=old.memory(),sizes=runner.sizes())

    def trial(arm):
        return runner.one(lib,prior,gold,arm)

    eager = [trial(lane) for lane in (0,1)]
    cuda.reset_peak_memory_stats()
    tick = perf_counter()
    check(runner.capture(), "Capture failed")
    capture = dict(seconds=perf_counter()-tick,memory=old.memory(),sizes=runner.sizes(),shapes=list(runner.graphs))
    warmup = [trial(arm) for arm in ARMS]
    pairs = [[trial(arm) for arm in pair] for pair in PAIRS]
    check(pins == sources() and old.identities(args,gold) == states, "State changed")
    gpu._precision()
    args.out.mkdir(mode=0o700)
    net.write(args.out/"summary.json",dict(version="streams84-v1",**pins,gold=old.GOLD,states=states,
              cpu=signature,started=start,finished=core.stamp(),load_seconds=loaded,load_memory=load_mem,
              decoder_seconds=decoder,setup=setup,eager=eager,capture=capture,warmup=warmup,pairs=pairs,
              jobs=runner.jobs,torch_threads=torch.get_num_threads(),cpu_workers=4,tf32=False,
              dtype="float32",final_memory=old.memory()))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("blind","fit","states","lock","gold","out"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--pin", required=True)
    run(cli.parse_args())
