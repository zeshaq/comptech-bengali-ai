"""Study 87. Bound pinned memory, consuming FP32 outputs completely before reusing their slots."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import numpy as np
import bench_streams84 as prior_run

old = prior_run.old
gpu, core, cpu, net = old.gpu, old.core, old.cpu, old.net
cuda, check = old.cuda, old.check
PLAN = "e7ef3ba8a7099fb46e9a47412da15773f43bd96910cd4de0d3476739729689e0"
BASE = "ae1e36132f62ebf2f75f83d8e87651bac5bf4811ce3f12516e9f377141c566ee"
ARMS = ("full","four")
SCHEDULE = (ARMS,ARMS[::-1])*4


def sources():
    check(net.digest(Path(prior_run.__file__)) == BASE
          and net.digest(Path(__file__).with_name("RING87.md")) == PLAN, "Changed plan or prior runner")
    return dict(plan=PLAN,base=BASE,source=net.digest(Path(__file__)),inherited=prior_run.sources())


def slots(jobs,mode):
    check(mode in ARMS and jobs and all(0 < n <= 32 and w in (512,768,1024) for w,_,n in jobs),
          "Unexpected schedule")
    cells = [n*w for w,_,n in jobs]
    return cells if mode == "full" else [32*1024]*4


class Staging:
    """Two nonoverlapping slabs. Only the active prefix of any slot is transferred."""
    def __init__(self,jobs,mode,pin=True):
        self.jobs = jobs
        self.cells = slots(jobs,mode)
        whole = sum(self.cells)
        self.inputs = core.buffer(whole*48,torch.uint8,"cpu",pin)
        self.outputs = core.buffer(whole*3*165//4,torch.float32,"cpu",pin)
        self.host = self.inputs.split([n*48 for n in self.cells])
        self.sink = self.outputs.split([n*3*165//4 for n in self.cells])
        self.sizes = dict(pinned_input=self.inputs.untyped_storage().nbytes(),
                          pinned_output=self.outputs.untyped_storage().nbytes())
        check(self.sizes == dict(pinned_input=whole*48,pinned_output=whole*495),"Unexpected host space")

    def views(self,j):
        w,_,n = self.jobs[j]
        slot = j%len(self.cells)
        x = self.host[slot][:n*w*48].view(n,48,w)
        y = self.sink[slot][:n*3*(w//4)*165].view(n,3,w//4,165)
        return slot,x,y


def window(length,capacity,submit,consume):
    """The reader releases each slot only after its entire synchronous consumer returns."""
    check(type(length) is type(capacity) is int and length >= capacity > 0,"Invalid window")
    live = [None]*capacity
    for j in range(length+capacity):
        k = j%capacity
        if j >= capacity:
            owner = j-capacity
            check(live[k] == owner,"Unissued or stale host slot")
            consume(owner,k)
            live[k] = None
        if j < length:
            check(live[k] is None,"Outstanding reader")
            submit(j,k)
            live[k] = j
    check(live == [None]*capacity,"Unfinished slot")


class Proof:
    """Fold the exact ordered stack with the same metadata framing as the archived eager pass."""
    def __init__(self,jobs):
        self.jobs = jobs
        self.index = 0
        self.hasher = sha256()

    def block(self,j,x):
        check(j == self.index < len(self.jobs),"Wrong block order")
        w,_,n = self.jobs[j]
        check(x.dtype == np.dtype("<f4") and x.shape == (n,3,w//4,165) and x.flags.c_contiguous
              and not x.flags.writeable and x.flags.aligned and np.isfinite(x).all(), "Invalid FP32 result")
        self.hasher.update(repr((x.dtype.str,x.shape)).encode())
        self.hasher.update(memoryview(x).cast("B"))
        self.index += 1

    def finish(self,answers,gold):
        check(self.index == len(self.jobs) and self.hasher.hexdigest() == gold["triples"],"FP32 disagreement")
        logical = sha256()
        raw = sha256(json.dumps(answers,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        check(raw == gold["raw"], "Changed raw path")
        bad = slot = 0
        for w,i,n in self.jobs:
            for j in range(i,i+n):
                ids,markers = core.order.logical(answers[slot])
                check(len(ids) <= w//4,"Overlong result")
                logical.update((json.dumps(dict(bucket=w,slot=j,ids=ids),sort_keys=True)+"\n").encode())
                slot += 1
                bad += markers
        check(slot == len(answers) and bad == 0 and logical.hexdigest() == gold["logical"],
              "Changed logical paths or malformed markers")
        return dict(triples=self.hasher.hexdigest(),raw=raw,logical=logical.hexdigest(),n=slot,malformed=bad)


class Runner:
    def __init__(self,models,arrays,mode):
        self.jobs = gpu.batches()
        gpu._layout(models,arrays,self.jobs)
        self.models = tuple(models.values())
        gpu._ready(self.models)
        self.sources = [arrays[w][i:i+n] for w,i,n in self.jobs]
        self.staging = Staging(self.jobs,mode)
        self.events = [cuda.Event() for _ in self.jobs]
        self.streams = (cuda.Stream(),cuda.Stream())
        check(self.streams[0] != self.streams[1],"Duplicate lanes")
        self.images,self.graphs = {},{}
        for k,stream in enumerate(self.streams):
            with cuda.stream(stream):
                for w,n in dict.fromkeys((w,n) for w,_,n in self.jobs):
                    self.images[k,w,n] = core.buffer((n,48,w),torch.uint8,"cuda")
        self.verified = []
        self.busy = False
        cuda.synchronize()

    def sizes(self):
        return dict(self.staging.sizes, slots=self.staging.cells,
                    pageable_h2d=sum(x.numel() for x in self.sources),
                    device_input=sum(x.numel() for x in self.images.values()),
                    graph_output=sum(x.numel()*x.element_size() for _,x in self.graphs.values()))

    def capture(self):
        check(not self.busy and self.verified == [0,1] and not self.graphs, "Require verified eager runs")
        gpu._ready(self.models)
        self.busy = True
        last = {(w,n):j for j,(w,_,n) in enumerate(self.jobs)}
        for (k,w,n),image in self.images.items():
            with cuda.stream(self.streams[k]):
                image.copy_(self.sources[last[w,n]])
        cuda.synchronize()
        for key,image in self.images.items():
            graph = cuda.CUDAGraph()
            with cuda.graph(graph,stream=self.streams[key[0]]):
                triple = gpu.forward(self.models,image)
            self.graphs[key] = graph,triple
        cuda.synchronize()
        check(not cuda.is_current_stream_capturing() and len(self.graphs) == 12,"Incomplete capture")
        for stream in self.streams:
            with cuda.stream(stream):
                check(not cuda.is_current_stream_capturing(),"Open capture")
        self.busy = False

    def clear(self):
        gpu._ready(self.models)
        self.staging.inputs.zero_()
        self.staging.outputs.fill_(float("nan"))
        for key,x in self.images.items():
            with cuda.stream(self.streams[key[0]]):
                x.zero_()
                if self.graphs:
                    self.graphs[key][1].fill_(float("nan"))
        cuda.synchronize()

    def one(self,lib,prior,gold,lane=None):
        eager = lane is not None
        check(not self.busy and ((eager and type(lane) is int and lane == len(self.verified) < 2
                                  and not self.graphs) or (not eager and len(self.graphs) == 12)),
              "Require eager then captured execution")
        self.busy = True
        tick = perf_counter()
        self.clear()
        cuda.reset_peak_memory_stats()
        before = old.memory()
        pending,answers,events = {},[],[]
        proof = Proof(self.jobs)

        def submit(j,slot):
            w,_,n = self.jobs[j]
            stream_id = lane if eager else j%2
            key = stream_id,w,n
            k,x,y = self.staging.views(j)
            check(k == slot and k not in pending,"Live destination alias")
            y.fill_(float("nan"))
            x.copy_(self.sources[j])
            with cuda.stream(self.streams[stream_id]):
                images = self.images[key]
                images.copy_(x,non_blocking=True)
                if eager:
                    triple = gpu.forward(self.models,images)
                else:
                    graph,triple = self.graphs[key]
                    graph.replay()
                y.copy_(triple,non_blocking=True)
                self.events[j].record()
                pending[k] = j,x,y,triple
            events.append([j,k,stream_id,perf_counter()-start])

        def consume(j,k):
            owner,_,y,_triple = pending[k]
            check(owner == j and events[j][:2] == [j,k],"Wrong transfer")
            self.events[j].synchronize()
            ready = perf_counter()
            block = y.numpy()
            block.setflags(write=False)
            check(block.ctypes.data == y.data_ptr(),"Unexpected staging copy")
            proof.block(j,block)
            hashed = perf_counter()
            rows = cpu.cpu.decode(lib,block,prior,4)
            check(len(rows) == self.jobs[j][2],"Lost CPU results")
            answers.extend(rows)
            del pending[k]
            events[j].extend([ready-start,hashed-start,perf_counter()-start])

        start = perf_counter()
        window(len(self.jobs),len(self.staging.cells),submit,consume)
        cuda.synchronize()
        elapsed = perf_counter()-start
        after = old.memory()
        stamp = perf_counter()
        check(not pending and len(events) == len(self.jobs),"Undrained transfers")
        checked = proof.finish(answers,gold)
        cpu.fingerprint(prior)
        if eager:
            self.verified.append(lane)
        self.busy = False
        return dict(lane=lane,clear=start-tick,seconds=elapsed,events=events,checked=checked,
                    verification=perf_counter()-stamp,before=before,after=after)


@torch.inference_mode()
def run(args):
    check(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
          and args.out.resolve() == args.out.absolute() and not os.path.lexists(args.out)
          and not any((p/".git").exists() for p in args.out.absolute().parents)
          and all(not args.out.resolve().is_relative_to(p.resolve())
                  for p in (args.fit,args.blind,args.states,args.gold.parent,args.lock.parent)),
          "Expected isolated benchmark and fresh output")
    mode = SCHEDULE[args.pair-1][args.position-1]
    torch.set_num_threads(1)
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    pins = sources()
    start = core.stamp()
    tick = perf_counter()
    gold = core.observer._document(args.gold,old.GOLD)
    states = old.identities(args,gold)
    inputs = net.load(args.blind,False)
    models = {tag:core.observer.restore(args.states/tag,states[tag]["pins"]["weights"]) for tag in gpu.TAGS}
    cuda.synchronize()
    loaded,load_mem = perf_counter()-tick,old.memory()
    tick = perf_counter()
    lib,prior,signature = cpu.decoder(args.fit)
    check(dict(signature,smoke=cpu.smoke(lib,prior)) == gold["cpu"],"Different CPU code or prior")
    decoder = perf_counter()-tick
    cuda.reset_peak_memory_stats()
    tick = perf_counter()
    runner = Runner(models,inputs,mode)
    setup = dict(seconds=perf_counter()-tick,memory=old.memory(),sizes=runner.sizes())
    eager = [runner.one(lib,prior,gold,i) for i in (0,1)]
    cuda.reset_peak_memory_stats()
    tick = perf_counter()
    runner.capture()
    capture = dict(seconds=perf_counter()-tick,memory=old.memory(),sizes=runner.sizes(),shapes=list(runner.graphs))
    warmup = runner.one(lib,prior,gold)
    trials = [runner.one(lib,prior,gold) for _ in range(5)]
    check(pins == sources() and old.identities(args,gold) == states,"State drift")
    gpu._precision()
    args.out.mkdir(mode=0o700)
    net.write(args.out/"summary.json",dict(version="ring87-v1",**pins,gold=old.GOLD,states=states,
              mode=mode,pair=args.pair,position=args.position,cpu=signature,started=start,finished=core.stamp(),
              load_seconds=loaded,load_memory=load_mem,decoder_seconds=decoder,setup=setup,eager=eager,
              capture=capture,warmup=warmup,trials=trials,jobs=runner.jobs,torch_threads=torch.get_num_threads(),
              cpu_workers=4,tf32=False,dtype="float32",final_memory=old.memory()))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for k in ("blind","fit","states","lock","gold","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--pin",required=True)
    cli.add_argument("--pair",type=int,choices=range(1,9),required=True)
    cli.add_argument("--position",type=int,choices=(1,2),required=True)
    run(cli.parse_args())
