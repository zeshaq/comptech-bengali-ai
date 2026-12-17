"""Invented replay checks for the four study 78 fits. No original data or CUDA."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


READY = all(find_spec(name) for name in ("numpy", "torch", "PIL", "safetensors"))
if READY:
    import torch
    import train_spacing78 as fit


def toy():
    # Four older lines with one zero-candidate skip, one four-view code,
    # then two four-view ordinary strings. Only numeric arrays are used.
    base = torch.tensor([0,1,1,0,0,0],dtype=torch.uint8)
    booked = torch.tensor([0,1,3,4,5,8,9,12,13])
    a, m = fit.train.indices(torch.tensor([0,2,5,5,6]),booked)
    codes = torch.tensor([0,0,1,0,1,1]*2,dtype=torch.uint8)
    b, n = fit.old.prior.new_indices(torch.tensor([0,3,6,9,12]),codes,3,"expanded")
    ordinary = torch.tensor([1,0]*4+[0,0,1]*4,dtype=torch.uint8)
    c, k = fit.old.indices(torch.tensor([0,2,4,6,8,11,14,17,20]),ordinary,3,"varied")
    valid = torch.cat((m,n,k))
    key = torch.cat((a,b+24,c+36)).masked_fill(~valid,0)
    labels = torch.cat((base.repeat(4),codes,ordinary))
    idx = torch.arange(len(labels)*134).reshape(-1,134)
    x = ((idx%31)-15).float()/16
    x[:,129:132] = (idx[:,129:132]%7+1).float()/8
    return x, labels, key, valid


@unittest.skipUnless(READY, "Requires CPU Torch and the printed reader dependencies")
class Training(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.use_deterministic_algorithms,torch.are_deterministic_algorithms_enabled())
        torch.use_deterministic_algorithms(True)

    def test_exact_initial_keys_rng_and_logits(self):
        self.assertEqual(fit.net.ARMS,("varied","relative","focus","both"))
        torch.manual_seed(1217)
        ref = fit.old.net.Network("context")
        rng = torch.get_rng_state()
        self.assertEqual(fit.trial.fingerprint(ref),fit.old.INITIAL)
        x, _, key, valid = toy()
        original = fit.original_config({},"synthetic")
        baseline = ref(x[key], valid).detach().numpy().tobytes()
        probe = fit.initial_probe(ref)
        for arm in fit.net.ARMS:
            torch.manual_seed(1217)
            model = fit.net.Network(arm)
            has = arm in ("relative","both")
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            config = fit.config_for(model,original)
            self.assertEqual(config["base_initial"],fit.old.INITIAL)
            self.assertEqual(config["trainable"],157249+512*has)
            self.assertEqual(config["relative"],has)
            self.assertEqual(config["focus"],arm in ("focus","both"))
            self.assertEqual(set(model.state_dict()),set(ref.state_dict())|({"relative.weight"} if has else set()))
            for k,tensor in ref.state_dict().items():
                self.assertEqual(model.state_dict()[k].numpy().tobytes(),tensor.numpy().tobytes())
            if has:
                self.assertFalse(model.relative.weight.any())
            self.assertEqual(model(x[key],valid).detach().numpy().tobytes(),baseline)
            self.assertEqual(fit.initial_probe(model),probe)
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))

    def test_bitwise_varied_replay_and_order(self):
        x, labels, key, valid = toy()
        # Pins reconstructed from the literal 21-row lists in little-endian
        # int64 index, bool mask and uint8 flag order.
        values = (key, valid, labels[key].masked_fill(~valid,0))
        pins = ("c2f5631c61443766b88f333758f2cc2ef01a8479c5d1f36e8d80a7ad30d75c3f",
                "2feb905404175cf7715f6bea01c5f764f97b10a8e20004810b8903c9d79192c3",
                "8851b8f40f88903a45b4f5d0ebddb790a4d5f9393a35b60ec76da1144452baff")
        self.assertEqual(tuple(map(fit.train.fingerprint,values)),pins)
        orders = sha256()
        rng = torch.Generator().manual_seed(1217)
        for _ in range(2):
            orders.update(torch.randperm(21,generator=rng).numpy().tobytes())
        torch.manual_seed(1217)
        ref = fit.old.net.Network("context")
        prior = fit.train.optimize(ref,x,labels,key,valid,epochs=2,batch=5)
        final = fit.trial.fingerprint(ref)
        for arm in fit.net.ARMS:
            torch.manual_seed(1217)
            model = fit.net.Network(arm)
            fit.initial_probe(model)
            stats,bce = fit.optimize(model,x,labels,key,valid,epochs=2,batch=5)
            self.assertEqual(stats["order"],orders.hexdigest())
            self.assertEqual(stats["steps"],10)
            self.assertEqual(stats["tokens_per_epoch"],53)
            self.assertEqual(stats["positives_per_epoch"],22)
            self.assertEqual(tuple(map(fit.train.fingerprint,values)),pins)
            self.assertEqual(stats["losses"]==bce,arm not in fit.net.FOCUS)
            self.assertTrue(all(v>=z>0 for v,z in zip(stats["losses"],bce,strict=True)))
            self.assertTrue(all(torch.isfinite(t).all() for t in model.parameters()))
            if arm in fit.net.RELATIVE:
                self.assertGreater(model.relative.weight.count_nonzero().item(),0)
            if arm == "varied":
                self.assertEqual(stats,prior)
                self.assertEqual(fit.trial.fingerprint(model),final)
            else:
                self.assertNotEqual(fit.trial.fingerprint(model),final)

    def test_host_binding_and_refusal_before_data(self):
        config = "3d7034278cbf46e9b53a2142faf8abcf3ff7aa2db4715f4de54fb136b9e09072"
        state = "265fea0f9285ff5772a65e15a16c0de028378f211d53aaf8bf6ee154c9385e54"
        self.assertEqual(fit.receipt(config,state),fit.RECEIPT)
        self.assertNotEqual(fit.receipt(state,config),fit.RECEIPT)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"training.json"
            path.write_bytes(b"{}\n")
            with self.assertRaises(ValueError):
                fit.previous(path)

    def test_schedule_guard(self):
        metrics = dict(order="fake",steps=4144,tokens_per_epoch=1319625,
                       positives_per_epoch=206336,losses=[1.]*14)
        anchor = dict(metrics=metrics,final="old")
        fit.check_fit(anchor,"varied",metrics,"old")
        with self.assertRaises(ValueError):
            fit.check_fit(anchor,"varied",metrics,"changed")
        altered = dict(metrics,losses=[2.]*14)
        with self.assertRaises(ValueError):
            fit.check_fit(anchor,"varied",altered,"old")
        for arm in ("relative","focus","both"):
            fit.check_fit(anchor,arm,altered,"new")
            for changes in (dict(steps=4143),dict(order="different"),dict(tokens_per_epoch=1319626),
                            dict(positives_per_epoch=206337),dict(losses=[1.]*13),dict(losses=[float("nan")]*14)):
                with self.assertRaises(ValueError):
                    fit.check_fit(anchor,arm,dict(altered,**changes),"new")
