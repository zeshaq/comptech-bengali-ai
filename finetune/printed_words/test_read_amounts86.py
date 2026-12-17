"""CPU-only blind ordering, projected boxes and lock tests."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import read_amounts86 as r


class Blind(unittest.TestCase):
    def setUp(self):
        self.x = np.full((80,512),240,dtype=np.uint8)
        self.x[20:55,36:52] = self.x[25:52,93:150] = 44
        self.items = [dict(id=f"{j:064x}",width=512,height=80) for j in range(32)]
        self.enterContext(patch.object(r,"COUNT",32))
        self.enterContext(patch.object(r.ink,"load_image",lambda p,k:self.x))

    def test_effect(self):
        baseline = r.ink.Line.observe(self.x)
        self.assertEqual(len(baseline.gaps),1)
        new = r.field(self.x)
        self.assertFalse(new.gaps)
        self.assertEqual(new.regions([]),baseline.regions([False]))
        self.assertTrue(np.array_equal(new.ink,baseline.ink))
        self.assertEqual(r.field(np.full_like(self.x,251)).regions([]),[])

    def test_observation(self):
        def match(lines):
            return [[dict(box=b,text="০",score=.8) for b in l.regions([])] for l in lines]
        sync = []
        rows,times,proof = r.collect(None,self.items,match,lambda:sync.append(True))
        self.assertEqual((len(rows),len(times),len(sync),len(proof)),(32,1,1,64))
        self.assertEqual([k["id"] for k in rows],[k["id"] for k in self.items])
        for bad in (self.items[:-1],self.items[::-1],self.items[:1]*32):
            with self.assertRaises(ValueError):
                r.collect(None,bad,match,lambda:None)
        with self.assertRaises(ValueError):
            r.collect(None,self.items,lambda lines:[[]]*32,lambda:None)

    def test_sources(self):
        self.assertEqual(len(r.FITS),len(set(r.FITS)))
        self.assertEqual(len(r.FITS),12)
        self.assertEqual(r.digest(Path(r.__file__).with_name("train_amounts86.py")),r.TRAIN)
        self.assertNotIn("robust_ink.py",r.sources())
        self.assertIn("ink.py",r.sources())

    def test_seal(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        folder = root/"model"
        folder.mkdir()
        tag = r.FITS[0]
        (folder/r.FILES[0]).write_bytes(b"fake")
        cfg = dict(arm="digits",seed=1217,gpu=r.GPU,supplement="a"*64,pair_order="b"*64,
                   scripts={"train_amounts86.py":r.TRAIN},steps=2688,frozen_cuts="c"*64)
        (folder/"config.json").write_bytes(r.encoded(cfg))
        (folder/"training.json").write_bytes(r.encoded(dict(cfg,model_sha256=r.digest(folder/r.FILES[0]))))
        states = {k:{f:sha256((k+f).encode()).hexdigest() for f in r.FILES} for k in r.FITS}
        states[tag] = r.old.bundle(folder)
        lock = dict(states=states,schedule=r.FITS,inputs="d"*64,panel="e"*64,sources=r.sources(),trainer=r.TRAIN,
                    seal="f"*64,order=cfg["pair_order"],supplement=cfg["supplement"])
        path = root/"lock"
        def test():
            path.write_bytes(r.encoded(lock))
            return r.verify(path,r.digest(path),tag,folder)
        self.assertEqual(test(),(states[tag][r.FILES[0]],lock["inputs"]))
        lock["schedule"] = lock["schedule"][::-1]
        with self.assertRaises(ValueError):
            test()
        lock["schedule"] = r.FITS
        lock["order"] = "a"*64
        with self.assertRaises(ValueError):
            test()


if __name__ == "__main__":
    unittest.main()
