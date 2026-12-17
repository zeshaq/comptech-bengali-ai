from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("torch","numpy"))
if READY:
    import torch
    import numpy as np
    if __package__:
        from . import row74 as m
    else:
        import row74 as m


@unittest.skipUnless(READY,"CPU torch required")
class LineDetector(unittest.TestCase):
    def setUp(self):
        self.page = dict(width=1280,height=1536,boxes=[[0,0,1100,68], [32,75,825,152], [100,1464,1280,1536]])
        self.rect = m.project(self.page)

    def test_target_roundtrip(self):
        values = m.targets(self.rect)
        active = values[:,0] >= .5
        values[:,0] = np.where(active,8.,-8.)
        candidates = m.proposals(values)
        self.assertEqual(m.boxes(candidates,1280,1536,.3),self.page["boxes"])

    def test_cold_and_empty(self):
        blank = np.zeros((768,5),np.float32)
        blank[:,0] = -9
        self.assertEqual(m.proposals(blank), [])
        blank[7,2] = np.nan
        with self.assertRaises(ValueError):
            m.proposals(blank)
        with self.assertRaises(ValueError):
            m.boxes([],True,3,.5)

    def test_augment_determinism_and_edges(self):
        original = self.rect.copy()
        for seed in range(100):
            a,b = (m.augment(self.rect,np.random.default_rng(seed)) for _ in range(2))
            np.testing.assert_array_equal(a[0],b[0])
            np.testing.assert_array_equal(a[1],b[1])
            self.assertTrue(0 < a[1][:,0].sum() < 100)
        np.testing.assert_array_equal(self.rect,original)

    def test_without_or_with_warp(self):
        torch.set_num_threads(1)
        tensor = m.inputs(np.ones((2,2,768,128),np.uint8))
        copy = tensor.clone()
        net = m.Lines()
        for warped in (False, True):
            x,y = m.training_batch(tensor,[self.rect]*2,np.arange(2),np.random.default_rng(7),warped)
            z = net(x)
            self.assertEqual(z.shape,(2,768,5))
            loss = m.loss(z,y)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            self.assertTrue(torch.equal(tensor,copy))
        self.assertEqual(m.predict(net,tensor).shape,(2,768,5))

    def test_bad_shapes(self):
        with self.assertRaises(ValueError):
            m.inputs(np.zeros((1,2,128,768),np.uint8))
        with self.assertRaises(ValueError):
            m.targets(np.array([[1.,0.,1.,2.]]))
