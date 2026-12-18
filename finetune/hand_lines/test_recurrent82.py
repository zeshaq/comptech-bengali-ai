"""Synthetic character paths and random weights only."""
from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") and find_spec("safetensors"):
    import torch
    if __package__:
        from . import fit_prior82 as fit
    else:
        import fit_prior82 as fit
    net = fit.net
else:
    fit = None


@unittest.skipUnless(fit, "Needs CPU PyTorch and safetensors")
class Causal(unittest.TestCase):
    def setUp(self):
        self.old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old)
        torch.manual_seed(1217)

    def test_matrix_and_invalid_paths(self):
        self.assertEqual(net.matrix([b"", b""]).tolist(), [[0], [0]])
        self.assertEqual(net.matrix([bytes([164, 8]), b"\3"]).tolist(), [[164,8],[3,0]])
        for rows in ([], [b"\0"], [b"\1\2\0"], [bytes([165])], [b"\2"*385], [[1]]):
            with self.assertRaises(ValueError):
                net.matrix(rows)

    def test_history(self):
        m = net.Model().eval()
        self.assertEqual(net.state(m), fit.INITIAL[1217])
        labels = net.matrix([b"\2\3\4\5", b"\2\3\5\1", b"\3"])
        scores = m(labels)
        self.assertTrue(torch.equal(scores[0,:3], scores[1,:3]))
        self.assertTrue(torch.equal(scores[0,0], scores[2,0]))
        self.assertFalse(torch.equal(scores[0,3], scores[1,3]))
        with torch.no_grad():
            m.embedding.weight[0,0] = 1
        with self.assertRaises(ValueError):
            net.state(m)

    def test_loss_and_gradient_at_padding(self):
        x = net.matrix([b"\1", bytes([164, 11])])
        scores = torch.randn(2, 2, 164, requires_grad=True)
        logs = torch.log_softmax(scores, -1)
        expected = -(logs[0,0,0]+logs[1,0,163]+logs[1,1,10])/3
        loss = net.objective(scores, x)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(int(scores.grad[0,1].count_nonzero()), 0)
        self.assertLess(float(scores.grad[1,0,163]), 0.)

    def test_mixture_of_probabilities(self):
        m = [net.Model().eval() for _ in range(3)]
        x = net.matrix([b"", bytes([164, 2]), b"\1"])
        got = net.log_probabilities(m, x)
        # Use the same CPU LSTM inference kernel, then average in probability space.
        with torch.inference_mode():
            expect = torch.stack([torch.softmax(t(x).double(), -1) for t in m]).mean(0)
        for i in range(len(x)):
            for j, t in enumerate(x[i]):
                score = math.log(float(expect[i,j,t-1].detach())) if t else 0.
                self.assertAlmostEqual(got[i,j].item(), score, places=13)
        m[2].train()
        with self.assertRaises(ValueError):
            net.log_probabilities(m, x)

    def test_shuffle_coverage_tails_and_lr(self):
        rows = [b"\1"*n for n in (1, 2, 15, 16, 17, 31, 32, 33, 128)]*33
        def draw(seed):
            return net.batches(rows, torch.Generator().manual_seed(seed))
        order = draw(2)
        self.assertNotEqual(order, draw(3))
        self.assertEqual(order, draw(2))
        self.assertEqual(sorted(i for b in order for i in b), list(range(len(rows))))
        self.assertEqual(sorted(map(len, order)), [4, 33, 33, 99, 128])
        for batch in order:
            self.assertEqual(len({(len(rows[i])-1)//16 for i in batch}), 1)
        self.assertAlmostEqual(net.rate(1), .003)
        self.assertAlmostEqual(net.rate(20), .0003)
        self.assertTrue(all(net.rate(i) > net.rate(i+1) for i in range(1,20)))
        for wrong in (True, 0, 21):
            with self.assertRaises(ValueError):
                net.rate(wrong)

    def test_frozen_load(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            m = net.Model().eval()
            with torch.no_grad():
                m.head.bias[0] += .25
            data = fit.serialize(m.state_dict())
            report = fit.dump(dict(config=fit.config(1217), weights=fit.sha(data), final=net.state(m),
                                   probe=net.probe(m), seconds=1., losses=[1.0]*20))
            for leaf, raw in ((fit.WEIGHTS, data), (fit.SUMMARY, report)):
                (folder/leaf).touch(mode=0o600)
                (folder/leaf).write_bytes(raw)
            pin = fit.sha(report)
            model, _ = fit.load(folder, 1217, pin)
            self.assertEqual(net.state(m), net.state(model))
            for seed, digest in ((1217, "0"*64), (1218, pin)):
                with self.assertRaises(ValueError):
                    fit.load(folder, seed, digest)
            (folder/fit.WEIGHTS).write_bytes(data+b"x")
            with self.assertRaises(ValueError):
                fit.load(folder, 1217, pin)
