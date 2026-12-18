import copy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import tracking_lock as lock


class Control(unittest.TestCase):
    def test_fits(self):
        before = dict(config=dict(arm="compact", seed=1217), metrics=dict(losses=[.3], steps=99),
                      evidence=dict(index="a", valid="v"), final="x", timestamp="1")
        after = copy.deepcopy(before)
        after["config"]["arm"] = "expanded"
        after["evidence"]["index"] = "b"
        after.update(final="y", timestamp="2")
        lock.paired(before, after)
        for key,field,value in (("metrics","steps",98), ("config","seed",0),
                                ("evidence","valid","a"), ("evidence","index","a")):
            corrupted = copy.deepcopy(after)
            corrupted[key][field] = value
            with self.assertRaises(ValueError):
                lock.paired(before, corrupted)

    def test_no_indirect(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"file").write_bytes(b"unchanged")
            (d/"alias").symlink_to(d/"file")
            self.assertIn(b"  file\n", lock.record(d,("file",)))
            with self.assertRaises(ValueError):
                lock.record(d,("alias",))

    @unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "CPU Torch required")
    def test_unreachable(self):
        import ink
        import read_tracking as observer
        pixels = np.full((40,80),231,np.uint8)
        pixels[6:20,3:13] = 22
        pixels[12:30,17:29] = 18
        line = ink.Line.observe(pixels)
        point = dict(extent=list(line.extent), gaps=[[13,17,0.0]],
                     words=[dict(box=b) for b in line.regions([True])])
        self.assertEqual(len(observer.project(line,point)["boxes"]),2)
        for gaps in ([],[[12,17,0]], [[13,17,-.01]]):
            with self.assertRaises(ValueError):
                observer.project(line,dict(point,gaps=gaps))


if __name__ == "__main__":
    unittest.main()
