"""Offline study 77. One GPU stream, three frozen Both readers, one complete host sink.

The caller authenticates and restores each model with emit_variation, using
the #61 lock and the corresponding checkpoint. It loads net.load(blind, False)
once. Pass ordered dictionaries of models (TAGS) and ordinary width tensors.
Use #70 precision settings and one Torch host thread. Methods that operate on
tensors enter inference_mode internally. An enclosing context is also fine.

    r = Runner(models, arrays)
    r.poison()                           # outside timing
    replays = r.submit(graph=False)      # start timing just before submit
    r.synchronize()                      # omit this line in overlap mode
    for j, job in enumerate(r.jobs):      # (width, offset, n), including tails
        consume(job, r.wait(j))          # read-only NumPy [n,3,width//4,165]
    r.finish()                           # stop timing after drain

Outside timing, verify ALL blocks against the original three raw-logit
receipts after every pass. After at least one verified eager warmup, call
r.capture() once. Repeat the same sequence with graph=True in both arms.
Any capture or device error aborts the experiment. There is no fallback.

A single caller drives the queue. Do not read a block before wait(j).
Finish all CPU consumers and verification before the next poison(). That
call invalidates the previous results. Keep the source tables and states
unchanged for the entire experiment. The surrounding harness times all steps from
submission through CPU decoding and drain. Keep file I/O outside that timer.
"""
from math import prod
from pathlib import Path

import numpy as np
import torch

import bench_crnn as core

cuda, check, net = torch.cuda, core.check, core.net
TAGS = ("both-1217", "both-1218", "both-1219")
BENCH = "09978fcec1e2eec7b3bb2b75628c5aebea82278f88a62bdba791bb9ab4440a62"


def batches():
    """Keep the original, unpadded width and slot order."""
    check(net.digest(Path(core.__file__)) == BENCH
          and net.digest(Path(core.observer.__file__)) == core.OBSERVER
          and tuple(t for t in core.observer.TAGS if t.startswith("both-")) == TAGS
          and list(net.BLIND.items()) == [(512, 242), (768, 394), (1024, 66)]
          and core.reader.BATCH == 32 and core.order.CLASSES == 165, "Changed observer or batch schedule")
    return core.batches()


def _layout(models, arrays, jobs):
    check(tuple(models) == TAGS and len({id(m) for m in models.values()}) == 3,
          "Expected three distinct Both states in seed order")
    widths = dict.fromkeys((w for w, _, _ in jobs), 0)
    for w, i, n in jobs:
        check(i == widths[w] and 1 <= n <= 32, "Nonconsecutive batches")
        widths[w] += n
    check(all(type(w) is int for w in arrays) and list(arrays) == list(widths) and all(
        x.device.type == "cpu" and x.dtype == torch.uint8 and x.is_contiguous() and not x.is_pinned()
        and x.shape == (widths[w], 48, w) for w, x in arrays.items()), "Unexpected input layout")


def _precision():
    check(torch.get_num_threads() == 1 and not torch.is_autocast_enabled("cuda")
          and not torch.backends.cudnn.allow_tf32 and not torch.backends.cudnn.benchmark
          and not torch.backends.cuda.matmul.allow_tf32, "Changed FP32 settings or host thread count")


def _device(models):
    _precision()
    check(cuda.device_count() == 1 and all(type(m) is net.LineReader and
          all(x.device.type == "cuda" and x.dtype == torch.float32 for x in m.parameters()) and
          all(x.device.type == "cuda" and x.dtype in (torch.float32, torch.int64) for x in m.buffers())
          for m in models), "Expected restored FP32 readers on one GPU")


def _ready(models):
    check(not any(child.training for m in models for child in m.modules()), "Expected evaluation mode")
    _device(models)


def forward(models, images):
    """All three unmodified readers take the same transformed input and preserve seed order."""
    pixels = net.transform(images)
    outputs = [model(pixels) for model in models]
    check(len(outputs) == 3 and all(
        x.shape == (len(images), images.shape[-1]//4, 165) and x.dtype == torch.float32
        and x.device == images.device for x in outputs), "Unexpected reader output")
    triples = torch.stack(outputs, dim=1)
    check(triples.is_contiguous(), "Noncontiguous triples")
    return triples


def _pinned(shapes, dtype):
    """Partition one stable allocation into disjoint exact-size slices."""
    sizes = [prod(shape) for shape in shapes]
    slab = core.buffer(sum(sizes), dtype, "cpu", True)
    return [part.view(shape) for part, shape in zip(slab.split(sizes), shapes, strict=True)]


class Runner:
    """Submit a pass, then expose read-only arrays in transfer order."""

    @torch.inference_mode()
    def __init__(self, models, arrays):
        self.jobs = batches()
        _layout(models, arrays, self.jobs)
        self.models = tuple(models.values())
        _ready(self.models)
        self._sources = [arrays[w][i:i+n] for w, i, n in self.jobs]
        self._host = _pinned([x.shape for x in self._sources], torch.uint8)
        self._sink = _pinned([(n, 3, w//4, 165) for w, _, n in self.jobs], torch.float32)
        self.blocks = [x.numpy() for x in self._sink]
        for block, x in zip(self.blocks, self._sink, strict=True):
            check(block.dtype == np.dtype("<f4") and block.ctypes.data == x.data_ptr()
                  and block.flags.c_contiguous and block.flags.aligned, "Unexpected NumPy sink")
            block.setflags(write=False)
        self._stream = cuda.Stream()
        self._events = [cuda.Event() for _ in self.jobs]
        self._keys = [(w, n) for w, _, n in self.jobs]
        with cuda.stream(self._stream):
            self._images = {key: core.buffer((key[1], 48, key[0]), torch.uint8, "cuda")
                            for key in dict.fromkeys(self._keys)}
        self.graphs = {}
        self._pending = []
        self._warmed = False
        self._state = "idle"

    def sizes(self):
        """Persistent payload bytes. Eager stacks contribute to allocator peaks until finish."""
        def total(arrays):
            return sum(x.numel()*x.element_size() for x in arrays)
        return dict(pageable_h2d=total(self._sources), pinned_input=total(self._host),
                    pinned_output=total(self._sink), device_input=total(self._images.values()),
                    graph_output=total(x for _, x in self.graphs.values()))

    @torch.inference_mode()
    def poison(self):
        check(self._state == "idle" and not self._pending, "Incomplete previous pass")
        _ready(self.models)
        self._state = "clearing"
        for host, sink in zip(self._host, self._sink, strict=True):
            host.zero_()
            sink.fill_(float("nan"))
        with cuda.stream(self._stream):
            for images in self._images.values():
                images.zero_()
            for _, triples in self.graphs.values():
                triples.fill_(float("nan"))
        cuda.synchronize()
        self._state = "ready"

    @torch.inference_mode()
    def capture(self):
        check(self._state == "idle" and self._warmed and not self.graphs, "Require completed eager warmup")
        _ready(self.models)
        self._state = "capturing"
        # Each input still holds its final eager batch of the exact captured shape.
        for key, images in self._images.items():
            graph = cuda.CUDAGraph()
            with cuda.graph(graph, stream=self._stream):
                triples = forward(self.models, images)
            self.graphs[key] = graph, triples
        check(not cuda.is_current_stream_capturing(), "CUDA capture still active")
        with cuda.stream(self._stream):
            check(not cuda.is_current_stream_capturing(), "Runner stream still capturing")
        cuda.synchronize()
        self._state = "idle"
        return True

    @torch.inference_mode()
    def submit(self, graph):
        """Issue one whole pass without host waits. Return the number of graph replays."""
        check(self._state == "ready" and type(graph) is bool, "Require poison and explicit execution mode")
        check(not graph or tuple(self.graphs) == tuple(self._images), "Incomplete graph inventory")
        _precision()
        self._state = "submitting"
        self._cursor, self._serial = 0, False
        replays = 0
        with cuda.stream(self._stream):
            for j, key in enumerate(self._keys):
                # One distinct host slice per job. Device storage can repeat because the
                # same stream orders H2D, kernels, D2H and the next use of either buffer.
                host, images = self._host[j], self._images[key]
                host.copy_(self._sources[j])
                images.copy_(host, non_blocking=True)
                if graph:
                    captured, triples = self.graphs[key]
                    captured.replay()
                    replays += 1
                else:
                    triples = forward(self.models, images)
                    self._pending.append(triples)
                self._sink[j].copy_(triples, non_blocking=True)
                self._events[j].record()
        self._state = "queued"
        return replays

    def synchronize(self):
        """Optional barrier before any CPU decoding, for the serialized control only."""
        check(self._state == "queued" and not self._serial and self._cursor == 0, "Out-of-order barrier")
        self._state = "syncing"
        cuda.synchronize()
        self._serial, self._state = True, "queued"

    def wait(self, j):
        check(self._state == "queued" and type(j) is int and j == self._cursor < len(self._events),
              "Wait exactly once for each job in order")
        self._state = "waiting"
        self._events[j].synchronize()
        self._cursor += 1
        self._state = "queued"
        return self.blocks[j]

    def finish(self):
        check(self._state == "queued" and self._cursor == len(self._events), "Unconsumed batches")
        self._state = "draining"
        cuda.synchronize()
        self._pending.clear()
        self._warmed, self._state = True, "idle"
