from importlib.util import find_spec
import os
import unittest

READY = all(find_spec(n) for n in ("torch","numpy","safetensors")) and (
    bool(find_spec("cv2")) or bool(os.environ.get("BENCH74")))
if READY:
    import numpy as np
    from eval import hand_select74 as s


@unittest.skipUnless(READY,"CPU training stack and OpenCV required")
class Selection(unittest.TestCase):
    def test_oracle(self):
        ref = dict(width=128,height=768,folder_group=2,boxes=[[0,60,128,96],[1,74,128,110]])
        versions = s.oracle([ref])
        self.assertEqual(versions["vote"]["ordered"],0)
        self.assertEqual(versions["peaks"]["ordered"],1)

    def test_invalid(self):
        row = np.full((768,5),-9.,dtype=np.float32)
        self.assertEqual(s.alt.candidates(row,5,6),[])
        with self.assertRaises(ValueError):
            s.alt.candidates(row,-1,6)
        row[0,0] = np.nan
        with self.assertRaises(ValueError):
            s.alt.candidates(row,5,6)
        self.assertIsNone(s.alt.edges(100.,27.,.9999,1.,128,768))
        self.assertEqual(s.alt.edges(100.,30.,-.2,1.2,128,768),[0,85,128,115])

    def test_means(self):
        arrays = {tag:np.full((2,768,5),i,dtype=np.float32) for i,tag in enumerate(s.TRIALS)}
        for name,mean in (("fixed",1.),("warp",4.),("combined",2.5)):
            result = s.combine(arrays,s.POOLS[name])
            self.assertTrue((result == mean).all())
            self.assertEqual(result.dtype,np.float32)
        with self.assertRaises(ValueError):
            s.combine(arrays,[s.TRIALS[0]]*2)

    def test_priority(self):
        def entry(pool,ordered=10,f50=.8,f75=.5,threshold=.2):
            return dict(pool=pool,best=dict(ordered=ordered,f50=f50,f75=f75,threshold=threshold))
        fields = [entry("fixed",ordered=9),entry("fixed",f50=.7),entry("fixed",f75=.4),
                  entry("combined",threshold=.06),entry("fixed",threshold=.3),entry("fixed")]
        self.assertEqual(sorted(fields[::-1],key=s.ranking),fields)

    def test_weighted_rates(self):
        a = np.array([[2,0,6,3,16]]*25)
        b = np.array([[2,1,7,4,16]]*25)
        d = s.compare(a,b)
        self.assertTrue(d["advance"])
        for k,x in (("ordered",50.),("f50",12.5),("f75",12.5)):
            self.assertEqual(set(d[k].values()),{x})
        b[:,3] = 2
        self.assertFalse(s.compare(a,b)["advance"])
        with self.assertRaises(ValueError):
            s.compare(b,b[:-1])

    def test_nonuniform(self):
        refs = [dict(width=100,height=500,folder_group=i,boxes=[[0,0,10,10]]) for i in range(25)]
        labels = [r["boxes"] for r in refs]
        same = s.group_counts(refs,labels)
        one = s.group_counts(refs,[[]]+labels[1:])
        d = s.compare(one,same)
        self.assertAlmostEqual(d["ordered"]["delta_pp"],4)
        self.assertAlmostEqual(d["f50"]["delta_pp"],100*(1-48/49))
        self.assertEqual(d["ordered"]["lower_pp"],0.)
        self.assertFalse(d["advance"])
