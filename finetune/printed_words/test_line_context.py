"""CPU controls for per-line context, padding and constrained optimization."""
from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("torch", "safetensors", "numpy", "PIL"))


@unittest.skipUnless(READY, "CPU Torch runtime needed")
class ContextTest(unittest.TestCase):
    def setUp(self):
        global torch, net, train
        import torch
        import line_context as net
        import train_context as train
        torch.manual_seed(1217)

    def test_offsets_and_unequal_lengths(self):
        offsets = torch.tensor([0, 2, 2, 5])
        seq = torch.tensor([0, 2, 5, 8, 11])
        key, valid = train.indices(offsets, seq)
        self.assertEqual(key.tolist(), [[0, 1, 0], [2, 3, 4], [7, 8, 9], [12, 13, 14], [17, 18, 19]])
        self.assertEqual(int(valid.sum()), 14)
        self.assertFalse(valid[0, 2])
        for ids in [[1, 2], [0, -1], [11, 12]]:
            with self.assertRaises(ValueError):
                train.indices(offsets, torch.tensor(ids))

    def test_no_neighbor_effect_in_local_and_no_cross_line_effect(self):
        x = torch.randn(3, 5, net.FEATURES)
        valid = torch.arange(5) < torch.tensor([[4], [5], [2]])
        for arm in net.ARMS:
            model = net.Network(arm).eval()
            y = model(x, valid)
            altered = x.clone()
            altered[0, 1] += 1
            altered[~valid] = 40000
            z = model(altered, valid)
            self.assertTrue(torch.equal(y[1:], z[1:]))
            self.assertEqual(y[~valid].abs().sum().item(), 0)
            self.assertEqual(torch.equal(y[0, 0], z[0, 0]), arm == "local")
            torch.testing.assert_close(y[2, :2], model(x[2:, :2], valid[2:, :2])[0])
            with self.assertRaises(ValueError):
                model(x, valid.float())
        with self.assertRaises(ValueError):
            net.Network("typo")

    def test_fixed_masks_and_unchanged_feature_extractor(self):
        from scratch_net import Cuts
        head = Cuts().eval()
        images = torch.randn(9, 1, 32, 64)
        geometry = torch.rand(9, 5)
        with self.assertRaises(ValueError):
            net.encode(head, images, geometry)
        with torch.no_grad():
            data = net.encode(head, images, geometry)
            self.assertEqual(tuple(data.shape), (9, net.FEATURES))
            torch.testing.assert_close(data[:, 128]*5, head(images, geometry[:, 0]))
            torch.testing.assert_close(data[:, 129]/4, geometry[:, 0])
            head.train()
            with self.assertRaises(ValueError):
                net.encode(head, images, geometry)

    def test_pairing_and_replay(self):
        truth = torch.tensor([1, 0, 0, 1, 1])
        key, valid = train.indices(torch.tensor([0, 2, 5]), torch.tensor([0, 1, 3, 5, 7]))
        features = torch.randn(20, net.FEATURES)
        history = []
        for arm in ("local", "context", "context"):
            torch.manual_seed(1217)
            model = net.Network(arm)
            initial = train.trial.fingerprint(model)
            result = train.optimize(model, features, truth, key, valid, epochs=3, batch=2)
            final = train.trial.fingerprint(model)
            self.assertNotEqual(initial, final)
            self.assertEqual(result["steps"], 9)
            self.assertEqual(result["positives_per_epoch"], 9)
            self.assertEqual(result["tokens_per_epoch"], 14)
            history.append((initial, final, result))
        self.assertEqual(history[1], history[2])
        self.assertEqual(history[0][0], history[1][0])
        self.assertEqual(history[0][2]["order"], history[1][2]["order"])
        self.assertNotEqual(history[0][1], history[1][1])
