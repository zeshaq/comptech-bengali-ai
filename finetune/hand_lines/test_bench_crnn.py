"""CPU-only event doubles and invented bytes. No model, blind directory or CUDA device."""
from argparse import Namespace
from contextlib import contextmanager
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

READY = all(find_spec(name) for name in ("torch", "numpy", "safetensors"))
if READY:
    import torch
    import bench_crnn as b


def digest(raw):
    return sha256(raw).hexdigest()


class Event:
    """Defer nonblocking copies until an event is consumed, using weak source references."""
    def __init__(self, runtime):
        self.runtime, self.waiting = runtime, False

    def record(self):
        assert not self.waiting
        self.waiting = True
        self.work, self.runtime.deferred = self.runtime.deferred, None

    def consume(self):
        assert self.waiting
        if self.work:
            target, value = self.work
            assert value() is not None, "device data released early"
            target.copy_(value())
        self.waiting = False

    def synchronize(self):
        self.consume()
        self.runtime.drains += 1


class Runtime:
    """Three streams with nonblocking copy completion tied to explicit dependencies."""
    def __init__(self):
        self.deferred = self.recording = self.failure = None
        self.active = object()
        self.drains = self.waits = self.replays = 0
        self.events = []

    def Stream(self):
        def wait(event):
            event.consume()
            self.waits += 1
        return Namespace(wait_event=wait)

    def Event(self):
        self.events.append(Event(self))
        return self.events[-1]

    def current_stream(self):
        return self.active

    def set_stream(self, stream):
        self.active = stream

    @contextmanager
    def stream(self, stream):
        old, self.active = self.active, stream
        try:
            yield
        finally:
            self.active = old

    CUDAGraph = Namespace

    @contextmanager
    def graph(self, graph, stream):
        if self.failure:
            raise self.failure
        with self.stream(stream):
            self.recording = graph
            try:
                yield
            finally:
                self.recording = None

    def is_current_stream_capturing(self):
        return self.recording is not None

    def synchronize(self):
        assert not self.deferred and not any(e.waiting for e in self.events), "unconsumed event"

    def memory_allocated(self):
        return 123

    memory_reserved = max_memory_allocated = max_memory_reserved = memory_allocated
    reset_peak_memory_stats = empty_cache = synchronize

    @staticmethod
    def output(x):
        v = torch.full((len(x), x.shape[-1]//4, 165), -.5)
        v[:, :, 0] = 0
        v[:, 0, 162] = 1
        v[:, 2:4, 4:6] = 1
        v[:, 5, 4] = 1
        v[:, -1, 164] = 1
        v[:, 8, 17] = x[:, 9, 21].float()/1024-.5
        return v

    def compute(self, model, x):
        y = self.output(x)
        if self.recording:
            def replay():
                self.replays += 1
                y.copy_(self.output(x))
            self.recording.replay = replay
        return y


@unittest.skipUnless(READY, "Torch, safetensors and NumPy required")
class Protocol(unittest.TestCase):
    def test_exact_plan(self):
        jobs = b.batches()
        self.assertEqual(len(jobs), 24)
        self.assertEqual(sum(n for _, _, n in jobs), 702)
        self.assertEqual([(w,n) for w,_,n in jobs if n != 32], [(512,18),(768,10),(1024,2)])
        self.assertEqual(len({(w,n,j%2) for j,(w,_,n) in enumerate(jobs)}), 9)
        self.assertEqual(sum(w*n*48 for w,_,n in jobs), 23715840)
        self.assertEqual(sum(w*n*165 for w,_,n in jobs), 81523200)
        self.assertEqual(b.PLAN, ((0,1),(1,0))*4)
        self.assertEqual(b.OBSERVER, b.net.digest(Path(b.observer.__file__)))

    def test_no_partial_capture_fallback(self):
        for error in ("illegal memory access", "operation failed due to a previous error during capture",
                      "CUDNN_STATUS_NOT_SUPPORTED", "CUDA out of memory", "invalid shape"):
            self.assertFalse(b.unsupported(RuntimeError(error)))
        cause = RuntimeError("CUDA error: operation not permitted when stream is capturing")
        later = RuntimeError("operation failed due to a previous error during capture")
        later.__cause__ = cause
        self.assertTrue(b.unsupported(later))
        later.__cause__.__cause__ = RuntimeError("device-side assert triggered")
        self.assertFalse(b.unsupported(later))

    def test_forward_requires_no_cast(self):
        x = torch.full((2,48,128),255,dtype=torch.uint8)
        x[:,7,17] = 0
        def model(v):
            self.assertEqual(v.shape, (2,1,48,128))
            self.assertEqual(v.dtype, torch.float32)
            self.assertEqual(v[:,0,7,17].tolist(), [1.,1.])
            self.assertEqual(v[:,0,7,11].tolist(), [0.,0.])
            return torch.zeros((2,32,165))
        b.forward(model,x)
        for y in (torch.zeros((2,32,165),dtype=torch.float16), torch.zeros((2,33,165))):
            with self.assertRaises(ValueError):
                b.forward(lambda _:y,x)


@unittest.skipUnless(READY, "Torch, safetensors and NumPy required")
class Transfers(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.args = Namespace(tag=b.TAG, lock=self.home/"lock", pin=b.LOCK, checkpoint=self.home/"model",
                              blind=self.home/"blind", out=self.home/"out", gold=self.home/"gold.json")
        self.identity = dict(lock=b.LOCK, tag=b.TAG, pins=dict(weights=b.WEIGHTS), inputs=b.net.BLIND_PIN)
        self.runtime = runtime = Runtime()
        self.enterContext(patch.object(b,"cuda",runtime))
        self.enterContext(patch.object(b.net,"BLIND",{64:30,96:49,128:10}))
        self.enterContext(patch.object(b.reader,"BATCH",4))
        self.enterContext(patch.object(b,"forward",runtime.compute))
        self.enterContext(patch.object(b,"buffer",lambda size,dtype,*args:torch.empty(size,dtype=dtype)))
        self.enterContext(patch.object(torch.Tensor,"cuda",lambda x:x))
        copy = torch.Tensor.copy_

        def copy_(target, source, non_blocking=False):
            if not non_blocking:
                return copy(target, source)
            assert runtime.deferred is None
            runtime.deferred = target, weakref.ref(source)
            return target
        self.enterContext(patch.object(torch.Tensor,"copy_",copy_))

        arrays, hashes = {}, {}
        paths, preds = sha256(), sha256()
        for w, n in b.net.BLIND.items():
            arrays[w] = torch.full((n,48,w),255,dtype=torch.uint8)
            arrays[w][:,9,21] = torch.arange(n).byte()
            hashes[str(w)] = digest(runtime.output(arrays[w]).numpy().tobytes())
            for i in range(n):
                path = [162,0,4,4,0,4]+[0]*(w//4-7)+[164]
                paths.update((json.dumps(dict(bucket=w,slot=i,path=path,malformed=2),sort_keys=True)+"\n").encode())
                preds.update((json.dumps(dict(bucket=w,slot=i,ids=[131,4,4,137]),sort_keys=True)+"\n").encode())
        self.model = torch.nn.Identity().eval()
        self.arrays = arrays
        self.gold = dict(version=b.VERSION, lock=b.LOCK, tag=b.TAG, inputs=b.net.BLIND_PIN,
                         weights=b.WEIGHTS, summary=digest(b"made up"), logits=hashes,
                         paths=paths.hexdigest(), predictions=preds.hexdigest())
        self.write(self.gold)

    def write(self, doc):
        raw = json.dumps(doc).encode()
        self.args.gold.write_bytes(raw)
        self.args.gold_pin = digest(raw)

    def test_golden_evidence(self):
        self.assertEqual(b.golden(self.args,self.identity), self.gold)
        for changes in (dict(weights="c"*64),dict(inputs="b"*64),dict(version="changed"),
                        dict(tag="shape-1217"),dict(lock="4"*64),dict(extra=1),dict(summary="bad"),
                        dict(logits={"100":"d"*64}),dict(predictions=self.gold["paths"])):
            self.write(dict(self.gold,**changes))
            with self.assertRaises(ValueError):
                b.golden(self.args,self.identity)
        self.args.gold_pin = "9"*64
        with self.assertRaisesRegex(ValueError,"digest"):
            b.golden(self.args,self.identity)

    def test_all_buffers_and_tails(self):
        runner = b.Runner(self.model,self.arrays)
        self.assertEqual(len(runner.jobs), 24)
        self.assertEqual(runner.sizes()["pinned_output"],2*4*32*165*4)
        for arm in ("eager", "async"):
            r = runner.measure(arm,self.gold)
            self.assertEqual(r["observed"]["logits"],self.gold["logits"])
            self.assertEqual(r["observed"]["malformed"],178)
        self.assertTrue(runner.capture())
        self.assertEqual(len(runner.graphs),9)
        for _ in range(2):
            self.assertEqual(runner.measure("graph",self.gold)["replays"],24)
        self.assertEqual(self.runtime.drains,72)
        self.assertEqual(self.runtime.waits,144)
        self.assertEqual(self.runtime.replays,48)

    def test_one_bit_change_or_incomplete_write(self):
        runner = b.Runner(self.model,self.arrays)
        runner.run("async")
        original = runner.sink[64]
        original.numpy().view("<u4")[0,0,3] ^= 1
        with self.assertRaisesRegex(ValueError,"FP32"):
            b.validate(runner.sink,self.gold)
        original.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError,"emissions"):
            b.validate(runner.sink,self.gold)
        runner.jobs.pop()
        with self.assertRaisesRegex(ValueError,"emissions"):
            runner.measure("eager",self.gold)
        with self.assertRaisesRegex(ValueError,"reordered"):
            b.validate(dict(reversed(list(runner.sink.items()))),self.gold)

    def test_no_bad_replay_or_cuda_fallback(self):
        runner = b.Runner(self.model,self.arrays)
        with self.assertRaisesRegex(ValueError, "warmup"):
            runner.capture()
        runner.measure("async", self.gold)
        self.runtime.failure = RuntimeError("out of memory")
        with self.assertRaisesRegex(RuntimeError,"out of memory"):
            b.graphs(runner,self.gold)
        self.runtime.failure = RuntimeError("cudaErrorStreamCaptureUnsupported")
        msg = b.graphs(runner,self.gold)
        self.assertEqual(msg["status"],"unsupported")
        self.assertEqual(msg["failed_shape"],(64,4,0))
        self.assertEqual([m["arm"] for m in msg["recovery"]],["eager","async"])
        self.assertNotIn("phase",msg)
        with patch.object(self.runtime,"synchronize",side_effect=RuntimeError("lost device")):
            with self.assertRaisesRegex(RuntimeError,"lost device"):
                b.graphs(runner,self.gold)
        with patch.object(self.runtime,"is_current_stream_capturing",return_value=True):
            with self.assertRaisesRegex(ValueError,"capture"):
                b.graphs(runner,self.gold)
        self.runtime.failure = None
        self.assertTrue(runner.capture())
        runner.graphs[64,4,0][0].replay = lambda:None
        with self.assertRaisesRegex(ValueError,"emissions"):
            runner.measure("graph",self.gold)

    def test_partial_capture_and_replay_failures(self):
        runner = b.Runner(self.model, self.arrays)
        runner.measure("async", self.gold)
        capture = self.runtime.graph

        @contextmanager
        def fail_after_two(graph, stream):
            if len(runner.graphs) == 2:
                raise RuntimeError("CUDA graph capture is not supported")
            with capture(graph, stream):
                yield

        with patch.object(self.runtime, "graph", fail_after_two):
            result = b.graphs(runner, self.gold)
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(len(result["shapes"]), 2)
        self.assertEqual(result["failed_shape"], (64, 2, 1))
        self.assertFalse(runner.graphs)
        self.assertEqual(len(result["recovery"]), 2)
        self.assertTrue(runner.capture())
        def fail():
            raise RuntimeError("cudaErrorStreamCaptureUnsupported")
        runner.graphs[64, 4, 0][0].replay = fail
        with self.assertRaisesRegex(RuntimeError, "cudaErrorStreamCaptureUnsupported"):
            b.graphs(runner, self.gold)

    def test_model_mode_input_integrity_and_pending(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            b.Runner(self.model.train(), self.arrays)
        self.model.eval()
        for data in (dict(reversed(list(self.arrays.items()))), {**self.arrays, 64:self.arrays[64][:-1]},
                     {**self.arrays, 64:self.arrays[64].float()}):
            with self.assertRaisesRegex(ValueError, "layout"):
                b.Runner(self.model, data)
        runner = b.Runner(self.model, self.arrays)
        runner.slots[1].pending = ("not drained",)
        with self.assertRaisesRegex(ValueError, "Outstanding"):
            runner.measure("eager", self.gold)

    def test_run_and_no_partial_output(self):
        args=self.args
        self.enterContext(patch.dict("os.environ",HF_HUB_OFFLINE="1"))
        for name in ("manual_seed", "set_num_threads"):
            self.enterContext(patch.object(torch,name))
        self.enterContext(patch.object(torch,"backends",Namespace(
            cuda=Namespace(matmul=Namespace()),cudnn=Namespace())))
        self.enterContext(patch.object(b,"PLAN",((0,1),(1,0))))
        verify=self.enterContext(patch.object(b.observer,"verify",return_value=self.identity))
        self.enterContext(patch.object(b.observer,"restore",return_value=self.model))
        inputs=self.enterContext(patch.object(b.net,"load",return_value=self.arrays))
        for change in (dict(tag="original-1219"),dict(pin="x"*64),dict(out=args.checkpoint/"nested")):
            with self.assertRaises(ValueError):
                b.run(Namespace(**dict(vars(args),**change)))
        verify.assert_not_called()
        self.write(dict(self.gold,weights="b"*64))
        with self.assertRaises(ValueError):
            b.run(args)
        inputs.assert_not_called()
        self.write(dict(self.gold,paths="0"*64))
        with self.assertRaisesRegex(ValueError,"FP32"):
            b.run(args)
        self.assertFalse(args.out.exists())
        self.write(self.gold)
        b.run(args)
        self.assertEqual([p.name for p in args.out.iterdir()],["summary.json"])
        report=json.loads((args.out/"summary.json").read_bytes())
        self.assertEqual(report["graph"]["status"],"captured")
        self.assertEqual(report["graph"]["warm_passes"],3)
        self.assertEqual(len(report["graph"]["shapes"]),9)
        self.assertEqual(report["gold_pin"],args.gold_pin)
        for phase in (report["transfer"],report["graph"]["phase"]):
            self.assertEqual(len(phase["warm"]),2)
            self.assertEqual([[r["arm"] for r in pair] for pair in phase["pairs"]],
                             [phase["arms"],phase["arms"][::-1]])
            a,b_ = phase["arms"]
            for pair,ratio in zip(phase["pairs"],phase["ratios"],strict=True):
                times={r["arm"]:r["seconds"] for r in pair}
                self.assertEqual(ratio,times[a]/times[b_])
                self.assertTrue(all(r["observed"]["logits"]==self.gold["logits"] for r in pair))
            self.assertEqual(phase["median"],sum(phase["ratios"])/2)
        with self.assertRaises(ValueError):
            b.run(args)
