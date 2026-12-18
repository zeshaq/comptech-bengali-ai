from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "safetensors", "PIL", "numpy")), "CPU Torch runtime")
class IndexTest(unittest.TestCase):
    def setUp(self):
        global torch, tr
        import torch
        import train_tracking as tr
        self.offsets = torch.tensor([0, 2, 4, 6, 8, 11, 14, 17, 20])
        self.labels = torch.tensor([1, 0, 1, 1]*2 + [0, 1, 0, 1, 1, 0]*2)

    def test_schedule(self):
        a, b = [tr.new_indices(self.offsets, self.labels, 5, arm) for arm in tr.ARMS]
        self.assertTrue(torch.equal(a[1], b[1]))
        self.assertEqual(b[0][b[1]].tolist(), list(range(20)))
        self.assertEqual(a[0][a[1]].tolist(), list(range(4))*2+list(range(8, 14))*2)
        self.assertFalse(a[0][~a[1]].any())
        self.assertTrue(torch.equal(self.labels[a[0]], self.labels[b[0]]))

    def test_drift(self):
        for i in (0, 1, 7, 12):
            targets = self.labels.clone()
            targets[i] ^= 1
            with self.assertRaises(ValueError):
                tr.new_indices(self.offsets, targets, 5, "compact")
        with self.assertRaises(ValueError):
            tr.new_indices(self.offsets, self.labels, 2, "expanded")
        for wrong in ("blind", "local"):
            with self.assertRaises(ValueError):
                tr.new_indices(self.offsets, self.labels, 5, wrong)
        off = self.offsets.clone()
        off[2] -= 1
        with self.assertRaises(ValueError):
            tr.new_indices(off, self.labels, 5, "expanded")
