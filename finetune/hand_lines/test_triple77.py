"""CPU-only tests with invented rasters, fake states and a deferred FIFO stream."""
from collections import deque
from contextlib import contextmanager
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import ref


READY = all(find_spec(k) for k in ("torch", "numpy", "safetensors"))
if READY:
    import numpy as np
    import torch
    import triple77 as gpu


class Event:
    def __init__(self, queue):
        self.queue = queue
        self.target = None

    def record(self):
        assert self.target is None and self.queue.active is self.queue.stream_id
        self.target = self.queue.issued

    def synchronize(self):
        assert self.target is not None
        self.queue.drain(self.target)
        self.queue.waits += 1
        self.target = None


class Queue:
    """Queue weak references to copies AND kernels. Replay reads the live static input."""

    def __init__(self):
        self.stream_id = object()
        self.work = deque()
        self.issued = self.done = self.waits = self.captures = self.replays = self.barriers = 0
        self.capture_error = self.fail_wait = False
        self.active = self.recording = None
        self.omit_transfer = None
        self.copy = torch.Tensor.copy_

    def Stream(self):
        return self.stream_id

    def Event(self):
        return Event(self)

    @contextmanager
    def stream(self, stream):
        assert stream is self.stream_id
        prev, self.active = self.active, stream
        try:
            yield
        finally:
            self.active = prev

    def append(self, op):
        assert self.active is self.stream_id and self.recording is None
        self.work.append(op)
        self.issued += 1

    def drain(self, through):
        if self.fail_wait:
            raise RuntimeError("device error")
        with torch.inference_mode():
            while self.done < through:
                self.work.popleft()()
                self.done += 1

    def synchronize(self):
        self.barriers += 1
        self.drain(self.issued)

    CUDAGraph = SimpleNamespace

    def is_current_stream_capturing(self):
        return self.recording is not None

    @contextmanager
    def graph(self, graph, stream):
        assert not self.work
        if self.capture_error and self.captures == 2:
            raise RuntimeError("unsupported capture")
        with self.stream(stream):
            self.recording = graph
            try:
                yield
                self.captures += 1
            finally:
                self.recording = None

    def transfer(self, dst, src):
        target, source = ref(dst), ref(src)
        omit = self.issued == self.omit_transfer

        def run():
            assert target() is not None and source() is not None, "released a transfer too early"
            if not omit:
                self.copy(target(), source())
        self.append(run)

    def kernel(self, models, images):
        assert torch.is_inference_mode_enabled()
        assert len(models) == 3 and self.active is self.stream_id
        values = torch.empty((len(images),3,images.shape[2]//4,165))
        x, y = ref(images), ref(values)

        def compute():
            assert x() is not None and y() is not None, "released device memory too early"
            y().copy_(x()[:, 7, 9].float().view(-1,1,1,1))
            for k in range(3):
                y()[:,k].add_(k*256)

        def replay():
            self.replays += 1
            self.append(compute)
        if self.recording is None:
            self.append(compute)
        else:
            self.recording.replay = replay
        return values


@unittest.skipUnless(READY, "Requires torch, numpy and safetensors")
class Plan(unittest.TestCase):
    def test_schedule_and_sizes(self):
        self.assertEqual(gpu.TAGS, ("both-1217","both-1218","both-1219"))
        jobs = gpu.batches()
        plan = [(w,i,min(32,n-i)) for w,n in [(512,242),(768,394),(1024,66)] for i in range(0,n,32)]
        self.assertEqual(jobs, plan)
        self.assertEqual(len(jobs), 24)
        keys = list(dict.fromkeys((w,n) for w,_,n in plan))
        self.assertEqual(keys, [(512,32),(512,18),(768,32),(768,10),(1024,32),(1024,2)])
        self.assertEqual(sum(n for w,i,n in plan), 702)
        self.assertEqual(sum(48*w*n for w,i,n in plan), 23715840)
        self.assertEqual(sum(3*165*w*n for w,i,n in plan), 244569600)
        self.assertEqual(sum(48*w*n for w,n in keys), 4448256)
        self.assertEqual(sum(3*165*w*n for w,n in keys), 45872640)

    def test_precision_guard(self):
        stub = SimpleNamespace(get_num_threads=lambda:1, is_autocast_enabled=lambda _:False,
                               backends=SimpleNamespace(
                                   cudnn=SimpleNamespace(allow_tf32=False, benchmark=False),
                                   cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))))
        with patch.object(gpu, "torch", stub):
            gpu._precision()
            for obj, name, value in ((stub, "get_num_threads", lambda:2),
                                     (stub, "is_autocast_enabled", lambda _:True),
                                     (stub.backends.cuda.matmul, "allow_tf32", True),
                                     (stub.backends.cudnn, "allow_tf32", True),
                                     (stub.backends.cudnn, "benchmark", True)):
                with patch.object(obj, name, value), self.assertRaises(ValueError):
                    gpu._precision()

    def test_one_unchanged_transform_and_order(self):
        images = torch.full((2,48,128), 255, dtype=torch.uint8)
        images[:,4,9] = torch.tensor([0,137])
        seen = []

        def reader(seed):
            def run(x):
                seen.append(x)
                return (x[:,0,4,9]+seed).reshape(2,1,1).expand(-1,32,165)
            return run
        got = gpu.forward([reader(k) for k in range(3)], images)
        self.assertTrue(seen[0] is seen[1] is seen[2])
        self.assertTrue(got.is_contiguous())
        want = torch.stack([reader(k)(gpu.net.transform(images)) for k in range(3)], 1)
        self.assertEqual(got.numpy().tobytes(), want.numpy().tobytes())
        for bad in (want[:,0].half(), want[:,0,:-1], want[:,0,:,:-1]):
            with self.assertRaises(ValueError):
                gpu.forward([reader(0), reader(1), lambda x:bad], images)


@unittest.skipUnless(READY, "Requires torch, numpy and safetensors")
class Pipeline(unittest.TestCase):
    def setUp(self):
        self.q = q = Queue()
        self.enterContext(patch.object(gpu, "cuda", q))
        self.enterContext(patch.object(gpu, "_device", lambda models:None))
        self.enterContext(patch.object(gpu, "_precision", lambda:None))
        self.enterContext(patch.object(gpu, "forward", q.kernel))
        self.enterContext(patch.object(gpu.core, "buffer", lambda size,dtype,*args:torch.empty(size,dtype=dtype)))

        def copy(dst, src, non_blocking=False):
            if not non_blocking:
                return q.copy(dst, src)
            q.transfer(dst, src)
            return dst
        self.enterContext(patch.object(torch.Tensor, "copy_", copy))
        self.models = {tag:torch.nn.Identity().eval() for tag in gpu.TAGS}
        self.arrays = {}
        self.jobs = []
        for w, n in [(32,7),(64,8),(96,4)]:
            self.arrays[w] = torch.full((n,48,w), 255, dtype=torch.uint8)
            self.arrays[w][:,7,9] = torch.arange(n)+w
            self.jobs.extend((w,i,min(n-i,3)) for i in range(0,n,3))
        self.enterContext(patch.object(gpu, "batches", lambda:self.jobs.copy()))

    def run_pass(self, r, graph, serial):
        r.poison()
        self.assertTrue(all(np.isnan(x).all() for x in r.blocks))
        before, issued, barriers = self.q.waits, self.q.issued, self.q.barriers
        self.assertEqual(r.submit(graph=graph), len(r.jobs) if graph else 0)
        self.assertEqual(self.q.barriers, barriers)
        self.assertEqual(self.q.done, issued)
        self.assertEqual(self.q.issued-issued, 3*len(r.jobs))
        if serial:
            r.synchronize()
            self.assertEqual(self.q.done, self.q.issued)
        for j, (w,i,n) in enumerate(r.jobs):
            block = r.wait(j)
            self.assertIs(block, r.blocks[j])
            self.assertEqual(block.shape, (n,3,w//4,165))
            self.assertEqual(block.dtype, np.float32)
            self.assertTrue(block.flags.c_contiguous and not block.flags.writeable)
            self.assertEqual(self.q.done, self.q.issued if serial else issued+3*(j+1))
            self.assertEqual(self.q.waits, before+j+1)
        r.finish()
        for (w,i,n), a in zip(self.jobs, r.blocks, strict=True):
            ids = np.arange(i, i+n) + w
            expected = (ids[:,None]+np.arange(3)*256).astype(np.float32)
            self.assertTrue((a == expected[:,:,None,None]).all())

    def test_serial_and_overlap_identical_and_disjoint(self):
        r = gpu.Runner(self.models, self.arrays)
        t = sum(w*n for w,i,n in r.jobs)
        static = sum(w*n for w,n in {(w,n) for w,i,n in r.jobs})
        expected = dict(pageable_h2d=t*48, pinned_input=t*48, pinned_output=t*3*165,
                        device_input=static*48, graph_output=0)
        self.assertEqual(r.sizes(), expected)
        for a, b in zip(r.blocks, r.blocks[1:]):
            self.assertEqual(a.ctypes.data+a.nbytes, b.ctypes.data)
        self.run_pass(r, graph=False, serial=True)
        golden = [a.tobytes() for a in r.blocks]
        self.assertTrue(r.capture())
        expected["graph_output"] = static*3*165
        self.assertEqual(r.sizes(), expected)
        self.assertEqual(self.q.captures, 6)
        for serial in (True, False, False, True):
            self.run_pass(r, graph=True, serial=serial)
            self.assertEqual([a.tobytes() for a in r.blocks], golden)
        self.assertEqual(self.q.replays, 4*len(self.jobs))

    def test_invalid_states_and_inputs(self):
        a, b, _ = gpu.TAGS
        models = self.models
        for invalid in (dict(reversed(list(models.items()))), {**models,b:models[a]}, {a:models[a]}):
            with self.assertRaises(ValueError):
                gpu.Runner(invalid, self.arrays)
        for invalid in ({}, dict(reversed(list(self.arrays.items()))), {float(k):v for k,v in self.arrays.items()},
                        {**self.arrays, 32:self.arrays[32][1:]}, {**self.arrays, 96:self.arrays[96].float()}):
            with self.assertRaises(ValueError):
                gpu.Runner(models, invalid)
        r = gpu.Runner(models, self.arrays)
        models[a].train()
        with self.assertRaises(ValueError):
            r.poison()

    def test_wait_order_and_reuse_guards(self):
        r = gpu.Runner(self.models, self.arrays)
        for op in (r.capture, r.finish, r.synchronize, lambda:r.submit(False), lambda:r.wait(0)):
            with self.assertRaises(ValueError):
                op()
        r.poison()
        for op in (r.poison, lambda:r.submit(True), lambda:r.submit(0)):
            with self.assertRaises(ValueError):
                op()
        r.submit(False)
        for op in (r.finish, lambda:r.wait(1), lambda:r.wait(False), r.poison, lambda:r.submit(False)):
            with self.assertRaises(ValueError):
                op()
        r.wait(0)
        for op in (lambda:r.wait(0), r.synchronize, r.finish, r.capture):
            with self.assertRaises(ValueError):
                op()
        for j in range(1,len(r.jobs)):
            r.wait(j)
        r.finish()
        with self.assertRaises(ValueError):
            r.finish()

    def test_poison_exposes_missing_writes(self):
        r = gpu.Runner(self.models, self.arrays)
        self.run_pass(r, graph=False, serial=False)
        r.capture()
        self.run_pass(r, graph=True, serial=True)
        first = next(iter(r.graphs))
        r.graphs[first][0].replay = lambda:None
        self.q.omit_transfer = self.q.issued+6  # Third job D2H after two omitted replays
        r.poison()
        r.submit(True)
        for j in range(len(r.jobs)):
            r.wait(j)
        r.finish()
        self.assertTrue(all(np.isnan(x).all() for x in r.blocks[:3]))
        self.assertTrue(all(np.isfinite(x).all() for x in r.blocks[3:]))

    def test_replay_error_cannot_resume_with_eager(self):
        r = gpu.Runner(self.models, self.arrays)
        self.run_pass(r, graph=False, serial=False)
        r.capture()
        r.poison()

        def fail():
            raise RuntimeError("replay failed")

        r.graphs[list(r.graphs)[2]][0].replay = fail
        with self.assertRaisesRegex(RuntimeError, "replay failed"):
            r.submit(True)
        for op in (r.poison, lambda:r.submit(False), lambda:r.wait(0), r.finish):
            with self.assertRaises(ValueError):
                op()

    def test_partial_capture_and_device_errors_abort(self):
        r = gpu.Runner(self.models, self.arrays)
        self.run_pass(r, graph=False, serial=True)
        self.q.capture_error = True
        with self.assertRaisesRegex(RuntimeError, "unsupported capture"):
            r.capture()
        self.assertEqual(len(r.graphs), 2)
        for op in (r.capture, r.poison, lambda:r.submit(False), lambda:r.submit(True)):
            with self.assertRaises(ValueError):
                op()
        other = gpu.Runner(self.models, self.arrays)
        other.poison()
        other.submit(False)
        self.q.fail_wait = True
        with self.assertRaisesRegex(RuntimeError, "device error"):
            other.wait(0)
        with self.assertRaises(ValueError):
            other.poison()


if __name__ == "__main__":
    unittest.main()
