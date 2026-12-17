"""CPU comparisons against scalar leave-one-out geometry and analytic focus gradients."""
from importlib.util import find_spec
import math
from types import SimpleNamespace
import unittest


READY = all(find_spec(name) for name in ("numpy", "torch", "PIL"))
if READY:
    import torch
    import spacing78 as net


def scalar(g, p, index):
    """Sort one literal competitor list per slot, independently of the vectorized head."""
    near = [j for j in range(len(g)) if 0 < abs(j-index) <= 3]
    if not near:
        return [0.]*8
    others = sorted(g[:index]+g[index+1:], reverse=True)
    local = [g[j] for j in near]
    pitch = [p[j] for j in near]

    def d(a, values, reduction):
        b = reduction(values)
        return (a-b)/(a+b)

    def mean(v):
        return math.fsum(v)/len(v)

    return [*(d(g[index],local,op) for op in (mean,min,max)),
            *(d(p[index],pitch,op) for op in (mean,max)),
            d(g[index],others,mean), d(g[index],others,max),
            d(g[index],others,lambda v:v[1]) if len(others)>1 else 0.]


@unittest.skipUnless(READY, "CPU Torch runtime needed")
class Comparisons(unittest.TestCase):
    def test_inherited_feature_indices_and_scales(self):
        # The original extractor emits exactly 128 visual features.
        from scratch_net import Cuts
        from line_training_data import geometry
        line = SimpleNamespace(gaps=[(8,9),(13,16),(19,24)], extent=(2,4,30,14))
        geom = torch.tensor(list(geometry(line)))
        masks = torch.zeros((3,1,32,64))
        with torch.no_grad():
            head = Cuts().eval()
            x = net.base.encode(head, masks, geom)
            torch.testing.assert_close(x[:,128]*5, head(masks, geom[:,0]))
        torch.testing.assert_close(x[:,129], torch.tensor([.4,1.2,2.]))
        torch.testing.assert_close(x[:,130], torch.tensor([.6,.4,.3]))
        torch.testing.assert_close(x[:,131], torch.tensor([.4,.3,.6]))
        actual = net.geometry(x[None], torch.ones(1,3,dtype=torch.bool))
        expected = torch.tensor([scalar([.1,.3,.5],[.6,.65,.95],i) for i in range(3)])
        torch.testing.assert_close(actual[0], expected)
        x[:,:129] = float("nan")
        x[:,132:] = float("inf")
        self.assertTrue(torch.equal(actual, net.geometry(x[None],torch.ones(1,3,dtype=torch.bool))))

    def test_scalar_comparison_and_competitor_order(self):
        lengths = [0,1,2,3,4,7,14,51,64]
        valid = torch.arange(64) < torch.tensor(lengths)[:,None]
        rnd = torch.Generator().manual_seed(7801)
        x = torch.randint(1,8,(len(lengths),64,134),generator=rnd).double()/11
        x[~valid] = float("nan")
        got = net.geometry(x,valid)
        for r,n in enumerate(lengths):
            self.assertFalse(got[r,n:].any())
            if n:
                g = (x[r,:n,129]/4).tolist()
                p = [g[i]+(a+b)/2 for i,(a,b) in enumerate(x[r,:n,130:132].tolist())]
                want = torch.tensor([scalar(g,p,i) for i in range(n)],dtype=x.dtype)
                torch.testing.assert_close(got[r,:n], want, atol=1e-13, rtol=1e-13)
                alone = net.geometry(x[r:r+1,:n], valid[r:r+1,:n])
                torch.testing.assert_close(got[r,:n], alone[0], atol=1e-13, rtol=1e-13)
        self.assertTrue(torch.isfinite(got).all())
        self.assertTrue((got.abs() <= 1).all())
        torch.testing.assert_close(got, net.geometry(x.flip(1),valid.flip(1)).flip(1),
                                   atol=1e-13, rtol=1e-13)

    def test_ties_and_no_peers(self):
        valid = torch.ones((1,51),dtype=torch.bool)
        for width in (.1, .3, 1/3):
            x = torch.full((1,51,134), width)
            x[...,129] *= 4
            self.assertFalse(net.geometry(x,valid).any())
        x = torch.ones((1,4,134))
        x[0,:,129] = torch.tensor([2.,2.,1.,1.])
        geo = net.geometry(x, valid[:,:4])
        torch.testing.assert_close(geo[0,:,6], torch.tensor([0.,0.,-1/3,-1/3]))
        torch.testing.assert_close(geo[0,:,7], torch.tensor([1/3,1/3,-1/3,-1/3]))
        self.assertFalse(net.geometry(x[:,:1],valid[:,:1]).any())
        self.assertFalse(net.geometry(x[:,:2],valid[:,:2])[...,7].any())
        self.assertEqual(net.geometry(x[:,:0],valid[:,:0]).shape,(1,0,8))
        with self.assertRaises(ValueError):
            net.geometry(x, valid[:,:4].float())
        with self.assertRaises(ValueError):
            net.geometry(x[...,1:], valid[:,:4])

    def test_same_local_gap_and_different_pitch(self):
        # Equal local evidence in two training-like layouts, with the center
        # gap wider than its neighbors in only the second row. This probes
        # the new path, without assuming the old Message blocks are blind.
        valid = torch.ones(2,11,dtype=torch.bool)
        x = torch.zeros(2,11,134)
        x[:,:,130:132] = .5
        x[0,:,129], x[1,:,129], x[1,5,129] = 1., .5, 1.
        self.assertTrue(torch.equal(x[0,5],x[1,5]))
        stats = net.geometry(x,valid)
        self.assertFalse(stats[0].any())
        torch.testing.assert_close(stats[1,5,0], torch.tensor(1/3))
        torch.testing.assert_close(stats[1,5,3], torch.tensor(1/11))
        torch.manual_seed(1217)
        model = net.Network("relative")
        with torch.no_grad():
            before = net.base.Network.forward(model,x,valid)
            self.assertTrue(torch.equal(model(x,valid),before))
            model.relative.weight[0,0] = 1
            after = model(x,valid)
        self.assertTrue(torch.equal(after[0],before[0]))
        self.assertNotEqual(float(before[1,5]),float(after[1,5]))

    def test_empty_lines_and_padded_garbage_do_not_reach_gradients(self):
        x = torch.rand((4,9,134))
        valid = torch.arange(9) < torch.tensor([0,1,5,9])[:,None]
        noisy = x.clone()
        noisy[~valid] = float("nan")
        noisy[1,3] = float("inf")
        for arm in net.ARMS:
            model = net.Network(arm)
            self.assertEqual(model(x[:,:0], valid[:,:0]).shape,(4,0))
            clean = model(x,valid)
            out = model(noisy,valid)
            self.assertTrue(torch.equal(clean,out))
            self.assertFalse(out[~valid].any())
            out.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            net.Network("other")


@unittest.skipUnless(READY, "CPU Torch runtime needed")
class Focus(unittest.TestCase):
    def test_scalar_objective_and_gradient(self):
        x = torch.tensor([[0.,.25,4.], [10.,10.,float("inf")], [3.,-9.,0.],
                          [float("nan")]*3], dtype=torch.float64, requires_grad=True)
        sizes = [3,2,1,0]
        valid = torch.arange(3) < torch.tensor(sizes)[:,None]
        want = 0.
        gradients = torch.zeros_like(x)
        for i,n in enumerate(sizes):
            if not n:
                continue
            row = x.detach()[i,:n].tolist()
            terms = list(map(math.exp,row))
            want += (sum(row)+n*math.log(sum(terms)/n))/2
            for j,value in enumerate(terms):
                gradients[i,j] = (1+n*value/sum(terms))/2
        total = net.focus_loss(x,valid)
        self.assertAlmostEqual(float(total.detach()),want,places=12)
        total.backward()
        torch.testing.assert_close(x.grad, gradients, atol=1e-13, rtol=1e-13)
        torch.testing.assert_close(x.grad.sum(1),torch.tensor(sizes,dtype=x.dtype))
        self.assertGreater(x.grad[0,2],x.grad[0,0])

    def test_no_valid_slots_and_extreme_losses(self):
        for n in (0,3):
            x = torch.full((2,n),float("nan"),requires_grad=True)
            y = net.focus_loss(x,torch.zeros_like(x,dtype=torch.bool))
            y.backward()
            self.assertEqual(y.detach().item(),0)
            self.assertFalse(x.grad.any())
        x = torch.tensor([[1e5,0.]],requires_grad=True)
        valid = torch.ones_like(x,dtype=torch.bool)
        y = net.focus_loss(x,valid)
        y.backward()
        self.assertTrue(torch.isfinite(y))
        self.assertTrue(torch.isfinite(x.grad).all())
        with self.assertRaises(ValueError):
            net.focus_loss(x, valid.float())
        with self.assertRaises(ValueError):
            net.focus_loss(x, valid[:,:1])
