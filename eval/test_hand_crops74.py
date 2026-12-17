from collections import defaultdict
from importlib.util import find_spec
from io import BytesIO
import json
import unittest

READY = all(find_spec(k) for k in ("cv2","PIL","numpy"))
if READY:
    import numpy as np
    if __package__:
        from . import hand_crops74 as c
    else:
        import hand_crops74 as c


@unittest.skipUnless(READY,"Image stack required")
class Staging(unittest.TestCase):
    def test_hashes(self):
        rng = np.random.default_rng(74)
        img = rng.integers(0,256,size=(128,1024),dtype=np.uint8)
        boxes = [[0,0,52,51],[50,10,121,60],[0,0,52,51],[0,0,999,80],[0,0,1024,4]]
        pool = defaultdict(dict)
        route = c.layout(pool,img,boxes)
        self.assertTrue(route["crops"][-1]["unsupported"])
        self.assertIsNone(route["crops"][-1]["bucket"])
        originals = [dict(routes=dict(learnt=route))]
        data,pin = c.seal_inputs(originals,pool)
        self.assertEqual(pin,c.digest(data["hashes.json"]))
        doc = json.loads(data["hashes.json"])
        self.assertEqual(doc["n"],3)
        self.assertEqual([r["width"] for r in doc["buckets"]],[512,768])
        self.assertEqual(route["crops"][0]["slot"],route["crops"][2]["slot"])
        for b in doc["buckets"]:
            blob = data[f"images_{b['width']}.npy"]
            self.assertEqual(c.digest(blob),b["sha256"])
            array = np.load(BytesIO(blob),allow_pickle=False)
            self.assertEqual(array.shape,(b["n"],48,b["width"]))
            self.assertTrue((array[:,:,:8]==255).all() and (array[:,:,-8:]==255).all())
            keys = [c.digest(x) for x in array]
            self.assertEqual(sorted(set(keys)),keys)

    def test_no_inputs(self):
        pool = defaultdict(dict)
        img = np.zeros((100,120),dtype=np.uint8)
        self.assertFalse(c.layout(pool,img,[])["crops"])
        with self.assertRaises(ValueError):
            c.seal_inputs([],pool)
        for box in ([0,0,0,1],[-1,0,1,1],[False,0,1,1],[1,2,3,180]):
            with self.assertRaises(ValueError):
                c.layout(pool,img,[box])

    def test_bind(self):
        self.assertEqual(c.recipe()["observer"],c.OBSERVER)
