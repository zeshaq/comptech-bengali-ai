"""Fixed #61 original-1217 FP32 transfer and inference comparison. Offline GPU only."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
from statistics import median
from time import perf_counter

import numpy as np
import torch

import emit_variation as observer
from emit_variation import archive, check, net, order, reader

cuda = torch.cuda
VERSION = "crnn70-v1"
TAG = "original-1217"
LOCK = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
WEIGHTS = "2b9ce166431951e5a7bc9ecd5ca37b4d032d8cf03451190fd7b03c7a5804e982"
OBSERVER = "2222471ab143f1b7c42c1408673f443187a1c4c20372d334ccdd894dc31f54bf"
PLAN = ((0, 1), (1, 0))*4


def batches():
    return [(w, i, min(reader.BATCH, n-i)) for w, n in net.BLIND.items() for i in range(0, n, reader.BATCH)]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def memory():
    return dict(allocated=cuda.memory_allocated(), reserved=cuda.memory_reserved(),
                peak_allocated=cuda.max_memory_allocated(), peak_reserved=cuda.max_memory_reserved(),
                process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def golden(args, identity):
    doc = observer._document(args.gold, args.gold_pin)
    check(set(doc) == {"version", "lock", "tag", "weights", "inputs", "summary", "logits", "predictions", "paths"}
          and doc["version"] == VERSION and doc["lock"] == identity["lock"] == LOCK
          and doc["tag"] == identity["tag"] == TAG and doc["inputs"] == identity["inputs"] == net.BLIND_PIN
          and doc["weights"] == identity["pins"]["weights"] == WEIGHTS
          and type(doc["logits"]) is dict and set(doc["logits"]) == set(map(str, net.BLIND)),
          "Wrong observer anchor or roster")
    hashes = [doc["summary"], doc["predictions"], doc["paths"], *doc["logits"].values()]
    check(all(type(k) is str and re.fullmatch("[0-9a-f]{64}", k) for k in hashes)
          and len(set(hashes)) == len(hashes), "Invalid expected hashes")
    return doc


def validate(sink, gold):
    """Recreate #61's raw per-width hashes and two canonical JSON streams, never persist them."""
    check(list(sink) == list(net.BLIND), "Missing or reordered bucket")
    logits, paths, predictions = {}, sha256(), sha256()
    malformed = 0
    for width, tensor in sink.items():
        check(tensor.device.type == "cpu" and tensor.is_contiguous() and not tensor.is_pinned(),
              "Non-pageable output")
        x = tensor.numpy()
        archive.verify(x, width, net.BLIND[width])
        logits[str(width)] = sha256(memoryview(x).cast("B")).hexdigest()
        for offset in range(0, len(x), reader.BATCH):
            raw = x[offset:offset+reader.BATCH].argmax(axis=-1).tolist()
            for pred, path in reader.rows(width, offset, raw, "logical"):
                predictions.update((json.dumps(pred, sort_keys=True)+"\n").encode())
                paths.update((json.dumps(path, sort_keys=True)+"\n").encode())
                malformed += path["malformed"]
    observed = dict(logits=logits, predictions=predictions.hexdigest(), paths=paths.hexdigest())
    check(all(observed[k] == gold[k] for k in observed), "Changed FP32 bytes or logical trace")
    return dict(**observed, malformed=malformed)


def forward(model, images):
    values = model(net.transform(images))
    check(values.device == images.device and values.dtype == torch.float32 and
          values.shape == (len(images), images.shape[-1]//4, order.CLASSES), "Wrong model output")
    return values


def buffer(size, dtype, device, pin=False):
    x = torch.empty(size, dtype=dtype, device=device, pin_memory=pin)
    check(x.device.type == device and (device != "cpu" or x.is_pinned() == pin), "Unexpected buffer placement")
    return x


class Slot:
    """No pinned or device slot is reused until its D2H event has completed."""
    def __init__(self):
        pixels = reader.BATCH*48*max(net.BLIND)
        logits = reader.BATCH*(max(net.BLIND)//4)*order.CLASSES
        self.host = buffer(pixels, torch.uint8, "cpu", True)
        self.device = buffer(pixels, torch.uint8, "cuda")
        self.result = buffer(logits, torch.float32, "cpu", True)
        self.ready, self.computed, self.done = cuda.Event(), cuda.Event(), cuda.Event()
        self.pending = None

    def input(self, n, w):
        return self.device[:n*48*w].view(n, 48, w)

    def drain(self):
        if self.pending is not None:
            self.done.synchronize()
            target, host, _ = self.pending
            target.copy_(host)
            self.pending = None


def unsupported(error):
    """Only recognize explicit capture incompatibility, including chained invalidations."""
    messages = []
    while error is not None and len(messages) < 6:
        messages.append(str(error).lower())
        error = error.__cause__ or error.__context__
    text = " ".join(messages)
    return (any(k in text for k in ("cudaerrorstreamcaptureunsupported",
                                   "operation not permitted when stream is capturing",
                                   "cuda graph capture is not supported", "cuda graph capture not supported"))
            and not any(k in text for k in ("device-side assert", "illegal memory", "out of memory",
                                            "launch failure", "misaligned address", "illegal address")))


class Runner:
    def __init__(self, model, arrays):
        check(not any(m.training for m in model.modules()) and list(arrays) == list(net.BLIND)
              and all(x.device.type == "cpu" and x.is_contiguous() and not x.is_pinned()
                      and x.dtype == torch.uint8 and x.shape == (net.BLIND[w], 48, w)
                      for w, x in arrays.items()), "Unexpected model mode or input layout")
        self.model, self.arrays = model, arrays
        self.sink = {w: buffer((n, w//4, order.CLASSES), torch.float32, "cpu") for w, n in net.BLIND.items()}
        self.upload, self.compute, self.download = cuda.Stream(), cuda.Stream(), cuda.Stream()
        self.slots = [Slot(), Slot()]
        self.graphs = {}
        self.checked_async = 0
        self.jobs = batches()

    def sizes(self):
        def total(arrays):
            return sum(x.numel()*x.element_size() for x in arrays)
        return dict(pageable_h2d=total(self.arrays.values()), pageable_d2h=total(self.sink.values()),
                    pinned_input=total(s.host for s in self.slots), pinned_output=total(s.result for s in self.slots),
                    device_input=total(s.device for s in self.slots))

    def run(self, arm):
        check(arm in ("eager", "async", "graph"), "Unexpected comparison arm")
        replays = 0
        for j, (w, offset, n) in enumerate(self.jobs):
            src, dst = self.arrays[w][offset:offset+n], self.sink[w][offset:offset+n]
            if arm == "eager":
                dst.copy_(forward(self.model, src.cuda()))
                cuda.synchronize()
                continue
            slot = self.slots[j % 2]
            slot.drain()
            host = slot.host[:src.numel()].view_as(src)
            host.copy_(src)
            x = slot.input(n, w)
            with cuda.stream(self.upload):
                x.copy_(host, non_blocking=True)
                slot.ready.record()
            with cuda.stream(self.compute):
                self.compute.wait_event(slot.ready)
                if arm == "graph":
                    graph, y = self.graphs[w, n, j % 2]
                    graph.replay()
                    replays += 1
                else:
                    y = forward(self.model, x)
                slot.computed.record()
            result = slot.result[:dst.numel()].view_as(dst)
            with cuda.stream(self.download):
                self.download.wait_event(slot.computed)
                result.copy_(y, non_blocking=True)
                slot.done.record()
            # Keep the device output alive across streams until drain has waited.
            slot.pending = dst, result, y
        for slot in self.slots:
            slot.drain()
        return replays

    def capture(self):
        """Reuse the verified transfer phase warmups on the same stream and input slots."""
        check(self.checked_async > 0, "Missing verified asynchronous warmup")
        for j, (w, offset, n) in enumerate(self.jobs):
            key = w, n, j % 2
            if key in self.graphs:
                continue
            x = self.slots[j % 2].input(n, w)
            with cuda.stream(self.compute):
                x.copy_(self.arrays[w][offset:offset+n])
            cuda.synchronize()
            try:
                graph = cuda.CUDAGraph()
                with cuda.graph(graph, stream=self.compute):
                    y = forward(self.model, x)
            except RuntimeError as error:
                if not unsupported(error):
                    raise
                return False
            self.graphs[key] = graph, y
        return True

    def measure(self, arm, gold):
        # Poison outside timing so skipped copies cannot reuse any previous result.
        for value in self.sink.values():
            value.fill_(float("nan"))
        for slot in self.slots:
            check(slot.pending is None, "Outstanding work from previous pass")
            slot.host.zero_()
            slot.device.zero_()
            slot.result.fill_(float("nan"))
        for _, value in self.graphs.values():
            value.fill_(float("nan"))
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        before = memory()
        start = stamp()
        t0 = perf_counter()
        replays = self.run(arm)
        cuda.synchronize()
        seconds = perf_counter()-t0
        peak = memory()
        check(replays == (len(self.jobs) if arm == "graph" else 0) and seconds > 0,
              "Incomplete or invalid pass")
        t0 = perf_counter()
        observed = validate(self.sink, gold)
        self.checked_async += int(arm == "async")
        return dict(arm=arm, start=start, seconds=seconds, before=before, after=peak, replays=replays,
                    observed=observed, verify_seconds=perf_counter()-t0)


def phase(runner, arms, gold):
    warm = [runner.measure(arm, gold) for arm in arms]
    pairs, ratios = [], []
    for order_ in PLAN:
        pair = [runner.measure(arms[i], gold) for i in order_]
        seconds = {item["arm"]: item["seconds"] for item in pair}
        pairs.append(pair)
        ratios.append(seconds[arms[0]]/seconds[arms[1]])
    times = {}
    for arm in arms:
        values = [r["seconds"] for p in pairs for r in p if r["arm"] == arm]
        times[arm] = dict(minimum=min(values), median=median(values), maximum=max(values))
    rates = {a: sum(net.BLIND.values())/times[a]["median"] for a in arms}
    return dict(arms=arms, warm=warm, pairs=pairs, seconds=times, lines_per_second=rates, ratios=ratios,
                minimum=min(ratios), median=median(ratios), maximum=max(ratios))


def graphs(runner, gold):
    """Never downgrade a replay error, a failed recovery, or damaged CUDA state."""
    original = cuda.current_stream()
    cuda.reset_peak_memory_stats()
    before = memory()
    start = perf_counter()
    supported = runner.capture()
    check(not cuda.is_current_stream_capturing(), "CUDA capture still active")
    cuda.set_stream(original)
    with cuda.stream(runner.compute):
        check(not cuda.is_current_stream_capturing(), "Compute stream remains in capture")
    cuda.synchronize()
    report = dict(status="captured" if supported else "unsupported", shapes=list(runner.graphs),
                  warm_passes=runner.checked_async, seconds=perf_counter()-start, before=before, after=memory())
    if supported:
        check(set(runner.graphs) == {(w, n, j % 2) for j, (w, _, n) in enumerate(runner.jobs)},
              "Missing graph shape")
        report["phase"] = phase(runner, ("async", "graph"), gold)
    else:
        report["failed_shape"] = next((w, n, j % 2) for j, (w, _, n) in enumerate(runner.jobs)
                                      if (w, n, j % 2) not in runner.graphs)
        runner.graphs.clear()
        cuda.empty_cache()
        cuda.synchronize()
        report["recovery"] = [runner.measure(arm, gold) for arm in ("eager", "async")]
    return report


@torch.inference_mode()
def run(args):
    check(os.environ.get("HF_HUB_OFFLINE") == "1" and args.tag == TAG and args.pin == LOCK
          and net.digest(Path(observer.__file__)) == OBSERVER, "Wrong #61 protocol")
    out = args.out
    check(not out.exists() and not out.is_symlink() and out.absolute() == out.resolve()
          and not any((d/".git").exists() for d in out.resolve().parents)
          and all(not out.resolve().is_relative_to(p.resolve()) for p in (args.blind, args.checkpoint)),
          "Expected a fresh private output outside Git")
    start = stamp()
    t0 = perf_counter()
    source = net.digest(Path(__file__))
    torch.set_num_threads(1)
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = observer.verify(args)
    gold = golden(args, identity)
    t1 = perf_counter()
    arrays = net.load(args.blind, False)
    prep = perf_counter()-t1
    model = observer.restore(args.checkpoint, WEIGHTS)
    cuda.synchronize()
    loaded = perf_counter()-t0-prep
    load_memory = memory()
    cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    runner = Runner(model, arrays)
    cuda.synchronize()
    setup = dict(seconds=perf_counter()-t0, memory=memory(), sizes=runner.sizes())
    transfer = phase(runner, ("eager", "async"), gold)
    check(runner.checked_async == 1+len(PLAN), "Incomplete transfer phase")
    capture = graphs(runner, gold)
    check(source == net.digest(Path(__file__)) and not torch.backends.cudnn.allow_tf32
          and not torch.backends.cudnn.benchmark and not torch.backends.cuda.matmul.allow_tf32,
          "Changed source or precision")
    out.mkdir(mode=0o700)
    net.write(out/"summary.json", dict(version=VERSION, source=source, start=start, final_memory=memory(),
              finished=stamp(), numpy=np.__version__, identity=identity, gold_pin=args.gold_pin, gold=gold, load_seconds=loaded,
              prep_seconds=prep, load_memory=load_memory, setup=setup, batch=reader.BATCH, batches=runner.jobs,
              n=sum(net.BLIND.values()), dtype="float32", tf32=False, torch_threads=torch.get_num_threads(),
              transfer=transfer, graph=capture))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("blind", "checkpoint", "lock", "gold", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--tag", choices=[TAG], required=True)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--gold-pin", required=True)
    run(cli.parse_args())
