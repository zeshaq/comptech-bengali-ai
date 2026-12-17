"""CPU tests on invented data for the paired vertical weighting study."""
from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("torch","numpy","safetensors"))
if READY:
    import torch
    import check_height85 as probe
    import height85 as h
    import fit_height85 as fit


@unittest.skipUnless(READY,"Requires Torch and safetensors")
class Tests(unittest.TestCase):
    def test_probe(self):
        for bf16 in (False,True):
            proof = probe.compare("cpu",bf16)
            self.assertEqual(proof["gradients"]["uniform"],0.)
            self.assertGreater(proof["gradients"]["adaptive"],0.)

    def test_extremes(self):
        layer = h.Height("adaptive")
        with torch.no_grad():
            layer.weight.fill_(100.)
        for w in (128,192,256,320,384):
            inputs = torch.linspace(-1.,1.,6).reshape(1,1,6,1).expand(2,128,6,w)
            a = layer.gains(inputs)
            self.assertEqual(tuple(a.shape),(2,8,6,w))
            self.assertEqual(a.max().item(),3.5)
            self.assertEqual(a.min().item(),.5)
            self.assertTrue((a.sum(2) == 6.).all())
            self.assertTrue(layer(inputs).is_contiguous(memory_format=torch.channels_last))

    def test_training_signal(self):
        for mode in h.MODES:
            torch.manual_seed(1218)
            net = h.attach(h.base.LineReader(),mode)
            opt = torch.optim.AdamW(net.parameters(),lr=.0012)
            pred = net(torch.randn(3,1,48,128))
            loss = h.base.loss(pred,torch.tensor([[1,2,0],[3,3,4],[6,4,0]]),torch.tensor([2,3,2]))
            loss.backward()
            grad = net.vision.height.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            opt.step()
            self.assertEqual(bool(net.vision.height.weight.count_nonzero()),mode=="adaptive")

    def test_training_receipt(self):
        self.assertEqual(set(fit.sources()),{"fit_variation.py","writer_variation.py","fit_line.py",
                         "line_crnn.py","order.py","height85.py","check_height85.py","fit_height85.py"})
        state = {h.GATE:torch.zeros((8,128,1,1))}
        self.assertEqual(fit.final_norm(state,"uniform"),0.)
        with self.assertRaises(ValueError):
            fit.final_norm(state,"adaptive")
        state[h.GATE][7,66] = 2.
        self.assertEqual(fit.final_norm(state,"adaptive"),2.)
        with self.assertRaises(ValueError):
            fit.final_norm(state,"uniform")
        state[h.GATE][1,10] = float("nan")
        with self.assertRaises(ValueError):
            fit.final_norm(state,"adaptive")

    def test_guards(self):
        with self.assertRaises(ValueError):
            h.Height("unknown")
        net = h.attach(h.base.LineReader(),"uniform")
        with self.assertRaises(ValueError):
            h.attach(net,"adaptive")
        for x in ((2,128,5,4),(3,256,6,23),(2,128,6)):
            with self.assertRaises(ValueError):
                net.vision.height(torch.zeros(x))


if __name__ == "__main__":
    unittest.main()
