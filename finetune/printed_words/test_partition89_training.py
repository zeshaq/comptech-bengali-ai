"""Matched optimizer and replay integrity tests using invented CPU arrays."""
from importlib.util import find_spec
from unittest.mock import patch
import unittest

READY = all(find_spec(k) for k in ("torch","numpy","PIL","safetensors"))
if READY:
    import torch
    import train_partition89 as fit
    from test_spacing78_training import toy


@unittest.skipUnless(READY, "Requires the printed training environment")
class Training(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.use_deterministic_algorithms,torch.are_deterministic_algorithms_enabled())
        torch.use_deterministic_algorithms(True)

    def test_identity(self):
        original = fit.replay.original_config({},"test")
        torch.manual_seed(1217)
        common = fit.old.net.Network("context")
        score = fit.replay.initial_probe(common)
        self.assertEqual(fit.trial.fingerprint(common),original["initial"])
        for arm in fit.net.ARMS:
            torch.manual_seed(1217)
            model = fit.net.Network(arm)
            config = fit.config_for(model,original)
            self.assertEqual(config["trainable"],159335)
            self.assertEqual(config["rank"],16)
            self.assertEqual(config["initial"],fit.INITIAL)
            self.assertEqual(config["arm"],arm)
            self.assertEqual(fit.initial_probe(model),score)
            for key,tensor in common.state_dict().items():
                self.assertTrue(tensor.equal(model.state_dict()[key]))
            with self.assertRaises(ValueError):
                fit.config_for(model,dict(original,initial="wrong"))
            with torch.no_grad():
                model.width.weight.fill_(2.)
            with self.assertRaises(ValueError):
                fit.initial_probe(model)
            with self.assertRaises(ValueError):
                fit.config_for(model,original)

    def test_same_orders_distinct_losses(self):
        def train(arm):
            torch.manual_seed(1217)
            model = fit.net.Network(arm)
            result = fit.optimize(model,*toy(),epochs=3,batch=5)
            return result, fit.trial.fingerprint(model)

        torch.manual_seed(1217)
        previous = fit.train.optimize(fit.old.net.Network("context"),*toy(),epochs=3,batch=5)
        states = set()
        for arm in fit.net.ARMS:
            first = train(arm)
            self.assertEqual(first,train(arm))
            result,state = first
            self.assertNotEqual(state,fit.INITIAL)
            self.assertNotEqual(result["losses"],previous["losses"])
            self.assertEqual(dict(result,losses=previous["losses"]),previous)
            states.add(state)
        self.assertEqual(len(states),2)

    def test_bad_data(self):
        x,y,k,mask = toy()
        head = fit.net.Network("joint")
        hole = mask.clone()
        hole[0,0] = False
        for inputs in ((x,y,k,hole),(x,y+2,k,mask),(x,y,k-1,mask),(x,y,k+len(x),mask),
                       (x[:-1],y,k,mask),(x,y,k,mask[:1]),(x.clone().requires_grad_(True),y,k,mask)):
            with self.assertRaises(ValueError):
                fit.optimize(head,*inputs,epochs=1,batch=5)

    def test_replay(self):
        row = dict(steps=4144,tokens_per_epoch=1319625,positives_per_epoch=206336,
                   order="a"*64,losses=[0.1]*14)
        archive = dict(metrics=row)
        fit.check_fit(archive,dict(row,losses=[.05]*14))
        for change in (dict(steps=4143),dict(order="b"*64),dict(positives_per_epoch=0),
                       dict(losses=[0.]*14),dict(losses=[.2]*13),dict(losses=[float("nan")]*14)):
            with self.assertRaises(ValueError):
                fit.check_fit(archive,dict(row,**change))
        with patch.object(fit,"TRAINER","f"*64),self.assertRaises(ValueError):
            fit.sources()


if __name__ == "__main__":
    unittest.main()
