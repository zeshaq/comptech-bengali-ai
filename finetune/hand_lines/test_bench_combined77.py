"""Synthetic pass and output checks. No model data or accelerator required."""
from hashlib import sha256
from importlib.util import find_spec
import json
from unittest import TestCase, skipUnless

READY = all(find_spec(k) for k in ("torch","numpy","safetensors"))
if READY:
    import numpy as np
    import bench_combined77 as timing


class Fake:
    jobs = ((512,0,2), (768,0,1))

    def __init__(self):
        self.calls = []

    def submit(self,graph):
        self.calls.append(("graph",graph))
        return len(self.jobs) if graph else 0

    def synchronize(self):
        self.calls.append("barrier")

    def wait(self,j):
        self.calls.append(("wait",j))
        return j

    def finish(self):
        self.calls.append("finish")

    def decode(self,block):
        self.calls.append(("cpu",block))
        return [[block+1]]*self.jobs[block][-1]


@skipUnless(READY,"Use the inference environment")
class Execution(TestCase):
    def test_only_barrier_changes(self):
        for arm in ("eager","serial","overlap"):
            f = Fake()
            row,output = timing.measure(f,arm,f.decode)
            barrier = [] if arm == "overlap" else ["barrier"]
            self.assertEqual(f.calls,[("graph",arm!="eager"),*barrier,("wait",0),("cpu",0),
                                      ("wait",1),("cpu",1),"finish"])
            self.assertEqual(row["replays"], 0 if arm=="eager" else 2)
            self.assertEqual(output,[[1],[1],[2]])
            self.assertAlmostEqual(row["seconds"], row["barrier"]+row["drain"]+row["submit"]
                                   +sum(a+b for a,b in row["spans"]), places=9)

    def test_plan(self):
        self.assertEqual(timing.PAIRS,(("serial","overlap"),("overlap","serial"))*6)
        with self.assertRaises(ValueError):
            timing.measure(Fake(),"unknown",None)
        f = Fake()
        f.submit = lambda graph: 1
        with self.assertRaises(ValueError):
            timing.measure(f,"overlap",f.decode)

    def gold(self):
        rng = np.random.default_rng(77)
        full = rng.normal(size=(3,3,128,165)).astype("<f4")
        full.setflags(write=False)
        views = [full[:2],full[2:]]
        codes = [[5,162],[8],[]]
        mirror = [[5,131],[8],[]]
        ids = b"".join((json.dumps({"bucket":512, "ids":r, "slot":i})+"\n").encode()
                       for i,r in enumerate(mirror))
        expected = b"".join(repr(("<f4",tuple(a.shape))).encode()+a.tobytes() for a in views)
        raw = json.dumps(codes,separators=(",",":")).encode()
        tags = timing.gpu.TAGS
        models = {tag:dict(logits={"512":sha256(full[:,j].tobytes()).hexdigest()})
                  for j,tag in enumerate(tags)}
        proof = dict(models=models, logical=sha256(ids).hexdigest(), triples=sha256(expected).hexdigest(),
                     raw=sha256(raw).hexdigest())
        return views,[(512,0,2),(512,2,1)],codes,tags,proof

    def test_raw_and_logical(self):
        args = self.gold()
        report = timing.verify(*args)
        self.assertEqual(report["malformed"],1)
        self.assertEqual(report["n"],3)
        # This modification is invisible after logical marker substitution.
        args[2][0][1] = 131
        with self.assertRaises(ValueError):
            timing.verify(*args)

    def test_incomplete_or_nonfinite(self):
        for field in ("bytes","nan","write","missing","seed","start","tail","answer","model"):
            views,jobs,answers,tags,gold = self.gold()
            if field in ("bytes","nan","write","seed"):
                scratch = views[1].copy()
                if field in ("bytes","nan"):
                    scratch[0,1,-1,-1] = np.nan if field=="nan" else 7.75
                if field=="seed":
                    scratch = scratch[:,::-1].copy()
                scratch.setflags(write=(field=="write"))
                views[1] = scratch
            if field=="missing":
                views.pop()
            if field=="start":
                jobs[1] = (512,3,1)
            if field=="tail":
                jobs[1] = (512,2,2)
            if field=="answer":
                answers.pop()
            if field=="model":
                gold["models"][tags[-1]]["logits"]["512"] = "b"*64
            with self.subTest(field=field), self.assertRaises(ValueError):
                timing.verify(views,jobs,answers,tags,gold)
