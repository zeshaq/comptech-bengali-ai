"""CPU-only model invariants on artificial edge neighborhoods."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"),"CPU Torch dependency")
class Edges(unittest.TestCase):
    def setUp(self):
        from finetune.hand_lines import edge79 as e
        self.e = e
        t = e.torch
        t.manual_seed(1217)
        self.p = t.full((3,4,48,128),255,dtype=t.uint8)
        self.p[:,0,0,15] = 0
        self.f = e.summarize(self.p)

    def test_structure(self):
        self.assertEqual(tuple(self.f.shape),(3,4,21,48))
        self.assertEqual(float(self.f[0,0,0,0]),1/16)
        self.assertEqual(float(self.f[0,0,8,0]),1.)
        self.assertEqual(float(self.f[0,0,9,0]),0.)
        self.assertEqual(float(self.f[0,1,16,-1]),1.)
        self.assertEqual(self.f[2,:,17:,2].tolist(),self.e.torch.eye(4).tolist())

    def test_identity_and_direction(self):
        t = self.e.torch
        head = self.e.Regressor().eval()
        self.assertEqual(head(self.f).count_nonzero().item(),0)
        with t.no_grad():
            head.trunk[-1].bias.fill_(100.)
            z = head(self.f)
            self.assertEqual(z.tolist(),[[.5,.25,-.5,-.25]]*3)
        self.assertEqual(self.e.rate(1),.002)
        self.assertEqual(self.e.rate(24),.0001)
        self.assertTrue(all(self.e.rate(i)>self.e.rate(i+1) for i in range(1,24)))
