"""Drive two independent deferred FIFOs, deliberately completing the second stream first."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_triple77 as base

if base.READY:
    import torch
    import bench_streams84 as trial


class Queues:
    CUDAGraph = SimpleNamespace

    def __init__(self):
        self.queues = []
        self.active = None
        self.traces = []
        self.copy = torch.Tensor.copy_

    def Stream(self):
        q = base.Queue()
        self.queues.append(q)
        return q

    @contextmanager
    def stream(self, q):
        prev, self.active = self.active, q
        try:
            with q.stream(q.stream_id):
                yield
        finally:
            self.active = prev

    @contextmanager
    def graph(self, graph, stream):
        with self.stream(stream), stream.graph(graph, stream.stream_id):
            yield

    def is_current_stream_capturing(self):
        return any(q.is_current_stream_capturing() for q in self.queues)

    def synchronize(self):
        for q in reversed(self.queues):
            q.synchronize()

    def Event(self):
        fence = None

        def record():
            nonlocal fence
            assert fence is None
            self.traces.append(self.queues.index(self.active))
            fence = self.active.Event()
            fence.record()

        def wait():
            nonlocal fence
            # Model out-of-order completion without out-of-order consumption.
            second = self.queues[1]
            second.drain(second.issued)
            fence.synchronize()
            fence = None
        return SimpleNamespace(record=record, synchronize=wait)


@unittest.skipUnless(base.READY, "Requires torch, numpy and safetensors")
class Study(unittest.TestCase):
    def setUp(self):
        self.q = q = Queues()
        self.enterContext(patch.object(trial, "cuda", q))
        self.enterContext(patch.object(trial.gpu, "cuda", q))
        self.enterContext(patch.object(trial.gpu, "_device", lambda models:None))
        self.enterContext(patch.object(trial.gpu, "_precision", lambda:None))
        self.enterContext(patch.object(trial.gpu, "forward", lambda *args:q.active.kernel(*args)))
        self.enterContext(patch.object(trial.core, "buffer", lambda size,dtype,*args:torch.empty(size,dtype=dtype)))

        def copy(dst, src, non_blocking=False):
            if not non_blocking:
                return q.copy(dst, src)
            q.active.transfer(dst, src)
            return dst
        self.enterContext(patch.object(torch.Tensor, "copy_", copy))
        models = {tag:torch.nn.Identity().eval() for tag in trial.gpu.TAGS}
        arrays = {}
        self.jobs = []
        for w,n in [(32,7),(64,8),(96,4)]:
            arrays[w] = torch.full((n,48,w), 255, dtype=torch.uint8)
            arrays[w][:,7,9] = torch.arange(n)+w
            self.jobs.extend((w,i,min(n-i,3)) for i in range(0,n,3))
        self.enterContext(patch.object(trial.gpu, "batches", lambda:self.jobs.copy()))
        self.r = trial.Runner(models, arrays)
        self.enterContext(patch.object(trial.old, "one", self.one))

    def one(self, r, lib, prior, gold, arm):
        r.poison()
        self.assertTrue(all(base.np.isnan(x).all() for x in r.blocks))
        row, _ = trial.old.measure(r,arm,lambda block:[])
        for (w,i,n),x in zip(self.jobs,r.blocks,strict=True):
            values = (base.np.arange(i,i+n)[:,None]+w+256*base.np.arange(3)).astype("float32")
            self.assertTrue((values[:,:,None,None] == x).all())
        return row

    def run_arm(self, arm):
        return self.r.one(None,None,None,arm)

    def prepare(self):
        for lane in (0,1):
            row = self.run_arm(lane)
            self.assertEqual((row["arm"],row["replays"],row["lanes"]),("eager",0,[lane]*8))
        self.r.capture()

    def test_full_order_and_independent_storage(self):
        self.assertEqual(len(trial.PAIRS),12)
        self.assertEqual(trial.PAIRS,(("single","alternate"),("alternate","single"))*6)
        trial.sources()
        self.prepare()
        r = self.r
        self.assertEqual(len(r.graphs),12)
        self.assertEqual(len({x.data_ptr() for x in r._images.values()}),12)
        self.assertEqual(len({x.data_ptr() for _,x in r.graphs.values()}),12)
        self.assertEqual([q.captures for q in self.q.queues],[6,6])
        for arm in ("single","alternate","alternate","single"):
            row = self.run_arm(arm)
            want = [0]*8 if arm == "single" else [0,1]*4
            self.assertEqual((row["arm"],row["lanes"],row["replays"]),("overlap",want,8))
            self.assertEqual(self.q.traces[-8:],want)
        self.assertEqual([q.replays for q in self.q.queues],[24,8])

    def test_verified_order_required(self):
        for bad in ("single",1,0.,False):
            with self.assertRaises(ValueError):
                self.r.select(bad)
        self.run_arm(0)
        with self.assertRaises(ValueError):
            self.r.capture()
        with self.assertRaises(ValueError):
            self.run_arm(0)
        self.run_arm(1)
        self.r.capture()
        for bad in ("unknown",0,1):
            with self.assertRaises(ValueError):
                self.r.select(bad)

    def test_failed_verification_is_terminal(self):
        self.run_arm(0)
        with patch.object(trial.old, "one", side_effect=ValueError("mismatch")):
            with self.assertRaisesRegex(ValueError,"mismatch"):
                self.run_arm(1)
        self.assertEqual(self.r._verified,[0])
        with self.assertRaises(ValueError):
            self.r.capture()
        with self.assertRaises(ValueError):
            self.run_arm(1)

    def test_cross_lane_capture_failure_is_terminal(self):
        self.run_arm(0)
        self.run_arm(1)
        self.q.queues[1].capture_error = True
        with self.assertRaisesRegex(RuntimeError,"unsupported capture"):
            self.r.capture()
        self.assertEqual(len(self.r.graphs),8)
        with self.assertRaises(ValueError):
            self.run_arm("single")

    def test_no_implicit_fallback(self):
        self.prepare()
        self.r.select("alternate")
        self.r.poison()
        with self.assertRaises(ValueError):
            self.r.submit(False)
        self.r.submit(True)
        with self.assertRaises(ValueError):
            self.r.wait(1)
        self.q.queues[1].fail_wait = True
        with self.assertRaisesRegex(RuntimeError,"device error"):
            self.r.wait(0)
        with self.assertRaises(ValueError):
            self.r.poison()


if __name__ == "__main__":
    unittest.main()
