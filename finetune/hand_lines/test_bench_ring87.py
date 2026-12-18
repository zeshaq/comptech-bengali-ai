"""Exercise slot lifetimes and exact-byte checks with delayed copies on CPU."""
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import test_bench_streams84 as fake

if fake.base.READY:
    import numpy as np
    import torch
    import bench_ring87 as r


@unittest.skipUnless(fake.base.READY,"Torch and NumPy are required")
class Ring(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(r.sources()["base"],r.BASE)
        self.assertEqual(r.SCHEDULE,(("full","four"),("four","full"))*4)
        jobs = r.gpu.batches()
        self.assertEqual(len(jobs),24)
        self.assertEqual(sum(r.slots(jobs,"full"))*543,268285440)
        self.assertEqual(sum(r.slots(jobs,"four"))*543,71172096)
        for mode in ("single",None,1):
            with self.assertRaises(ValueError):
                r.slots(jobs,mode)

    def test_window(self):
        for size in (1,4,9,24):
            queue = {}
            queue_trace = []
            def submit(j,k):
                self.assertNotIn(k,queue)
                self.assertEqual(k,j%size)
                queue[k] = j
                queue_trace.append(len(queue))
            def consume(j,k):
                self.assertEqual(queue.pop(k),j)
            r.window(24,size,submit,consume)
            self.assertFalse(queue)
            self.assertEqual(queue_trace,list(range(1,size+1))+[size]*(24-size))
        with self.assertRaises(ValueError):
            r.window(3,4,None,None)
        issued = []
        def fail(j,k):
            raise RuntimeError("decode failed")
        with self.assertRaises(RuntimeError):
            r.window(9,4,lambda j,k:issued.append(j),fail)
        self.assertEqual(issued,list(range(4)))

    def test_proof(self):
        v = np.zeros((1,3,128,165),np.float32)
        p = r.Proof([(512,0,1)])
        with self.assertRaises(ValueError):
            p.block(0,v)
        v.setflags(write=False)
        with self.assertRaises(ValueError):
            p.block(1,v)
        p.block(0,v)
        with self.assertRaises(ValueError):
            p.block(0,v)
        with self.assertRaises(ValueError):
            p.finish([],{"triples":"f"*64})

    def runner(self,mode):
        q = fake.Queues()
        q.reset_peak_memory_stats = lambda:None
        def copy(dst,src,non_blocking=False):
            if non_blocking:
                q.active.transfer(dst,src)
                return dst
            return q.copy(dst,src)

        def override(module,key,value):
            self.enterContext(patch.object(module,key,value))
        override(r,"cuda",q)
        override(r.gpu,"_device",lambda models:None)
        override(r.gpu,"forward",lambda *args:q.active.kernel(*args))
        override(r.core,"buffer",lambda size,dtype,*args:torch.empty(size,dtype=dtype))
        override(torch.Tensor,"copy_",copy)
        override(r.old,"memory",lambda:{})
        override(r.cpu,"fingerprint",lambda prior:None)
        override(r.cpu.cpu,"decode",lambda lib,x,prior,n:[[int(v)] for v in x[:,0,0,0]])
        models = {tag:torch.nn.Identity().eval() for tag in r.gpu.TAGS}
        arrays,jobs = {},[]
        triples,logical = sha256(),sha256()
        paths = []
        for w,n in ((512,7),(768,8),(1024,5)):
            inp = arrays[w] = torch.zeros((n,48,w),dtype=torch.uint8)
            inp[:,7,9] = torch.arange(n)+w//16
            for j in range(0,n,3):
                take = min(n-j,3)
                jobs.append((w,j,take))
                expected = np.zeros((take,3,w//4,165),np.float32)
                for k in range(take):
                    value = w//16+j+k
                    for c in range(3):
                        expected[k,c] = value+256*c
                    paths.append([value])
                    logical.update((json.dumps(dict(bucket=w,slot=j+k,ids=[value]),sort_keys=True)+"\n").encode())
                triples.update(repr((expected.dtype.str,expected.shape)).encode())
                triples.update(expected)
        gold = dict(triples=triples.hexdigest(),logical=logical.hexdigest(),
                    raw=sha256(json.dumps(paths,separators=(",",":")).encode()).hexdigest())
        override(r.gpu,"batches",lambda:jobs)
        return r.Runner(models,arrays,mode),gold,q

    def simulate(self,mode):
        runner,gold,q = self.runner(mode)
        with self.assertRaises(ValueError):
            runner.capture()
        for k in (0,1):
            runner.one(None,None,gold,k)
        runner.capture()
        result = runner.one(None,None,gold)
        self.assertEqual(result["checked"],dict(gold,n=20,malformed=0))
        self.assertEqual(q.traces,[0]*8+[1]*8+[0,1]*4)
        self.assertEqual(len(runner.graphs),12)
        cap = len(runner.staging.cells)
        self.assertEqual([row[:3] for row in result["events"]],[[j,j%cap,j%2] for j in range(8)])
        for k,stream in enumerate(q.queues):
            self.assertEqual(stream.replays,4)
            self.assertEqual(stream.issued,stream.done)
        q.queues[0].omit_transfer = q.queues[0].issued+2
        with self.assertRaisesRegex(ValueError,"FP32"):
            runner.one(None,None,gold)
        self.assertTrue(runner.busy)
        with self.assertRaises(ValueError):
            runner.one(None,None,gold)

    def test_ring(self):
        with torch.inference_mode():
            self.simulate("four")

    def test_full(self):
        with torch.inference_mode():
            self.simulate("full")
