"""Invented examples of paired presentation indices."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(p) for p in ("torch","safetensors","PIL","numpy")),"CPU Torch runtime")
class MatchedSpacing(unittest.TestCase):
    def setUp(self):
        global torch, train
        import torch
        import train_spacing59 as train
        self.offsets = torch.tensor([0,2,4,6,8,11,14,17,20])
        self.truth = torch.tensor([1,0]*4+[0,0,1]*4)

    def test_blocks(self):
        (control,a),(varied,b) = [train.indices(self.offsets,self.truth,4,k) for k in train.ARMS]
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.equal(self.truth[control],self.truth[varied]))
        self.assertEqual(control[a].tolist(),[0,1]*4+[8,9,10]*4)
        self.assertEqual(varied[b].tolist(),list(range(20)))
        self.assertTrue(not control[~a].any() and not varied[~b].any())

    def test_all_locations(self):
        for t in range(len(self.truth)):
            mutated = self.truth.clone()
            mutated[t] ^= 1
            for arm in train.ARMS:
                with self.assertRaises(ValueError):
                    train.indices(self.offsets,mutated,5,arm)

    def test_integrity(self):
        off = self.offsets
        wrong = off.clone()
        wrong[3] += 1
        for offsets, width, arm in ((off,2,"varied"), (off,4,"expanded"), (wrong,4,"control"),
                                    (off[:1],4,"control"), (off[:-1],4,"varied")):
            with self.assertRaises(ValueError):
                train.indices(offsets,self.truth,width,arm)
