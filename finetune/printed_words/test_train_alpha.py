from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("PIL","torch","safetensors","numpy")), "CPU Torch required")
class PairedTraining(unittest.TestCase):
    def setUp(self):
        global tr, torch, np
        import train_alpha as tr
        import torch
        import numpy as np

    def test_lexical_weight(self):
        ids = torch.tensor([[1,2],[2,0],[3,1],[2,1],[1,0],[1,1]])
        w,n = tr.weights(ids, "A১b", 3)
        self.assertEqual(n,2)
        torch.testing.assert_close(w,torch.tensor([2.,.5,2.,.5,.5,.5]))
        self.assertEqual(w.mean().item(),1.)

    def test_malformed_target(self):
        x = dict(frames=np.array([15]),sizes=np.array([7]),
                 targets=np.array([[1]*7+[0]*17]))
        tr.validate(x,"১A",False)
        with self.assertRaises(ValueError):
            tr.validate(x,"১A",True)
        x["targets"][0,0] = 2
        tr.validate(x,"১A",True)
        with self.assertRaises(ValueError):
            tr.validate(x,"১A",False)
        x["frames"][0] = 9
        with self.assertRaises(ValueError):
            tr.validate(x,"১A",True)
        x["targets"][0,9] = 2
        with self.assertRaises(ValueError):
            tr.validate(x,"১A",True)
