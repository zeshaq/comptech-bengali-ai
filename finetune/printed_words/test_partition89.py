"""Independent tiny partition sums, paths, max-margins and gradients."""
from importlib.util import find_spec
from itertools import product
import math
import random
import unittest

import partition89_decode as decoder

READY = all(find_spec(k) for k in ("torch","numpy","PIL"))
if READY:
    import torch
    import partition89 as model


def enumerate_paths(unary, triangle):
    """Exhaustive oracle. Keep paths as tuples of one-based cut positions."""
    n = len(unary)
    values = {}
    for flags in product((False,True),repeat=n):
        cuts = tuple(j for j,x in enumerate(flags,1) if x)
        path = (0,*cuts,n+1)
        terms = [unary[j-1] for j in cuts]
        terms += [triangle[a][b-a-1] for a,b in zip(path,path[1:])]
        values[cuts] = sum(terms)
    return values


class Exact(unittest.TestCase):
    def test_paths_and_margins(self):
        rng = random.Random(8901)
        for n in range(9):
            for _ in range(40):
                def get(k):
                    return [rng.randint(-20,20)/4 for _ in range(k)]
                logits = get(n)
                spans = [get(n+1-j) for j in range(n+1)]
                table = enumerate_paths(logits,spans)
                choices = [k for k,v in table.items() if v == max(table.values())]
                winner = min(choices,key=lambda k:(len(k),k))
                margins = [max(v for k,v in table.items() if i in k)
                           -max(v for k,v in table.items() if i not in k) for i in range(1,n+1)]
                result = decoder.decode(logits,spans)
                self.assertEqual(result,dict(cuts=[i in winner for i in range(1,n+1)],
                                 margins=margins,tied=len(choices)>1,score=table[winner]))

    def test_conflicting_ties(self):
        result = decoder.decode([0.,0.],[[1.,1.,0.],[-10.,0.],[0.]])
        self.assertEqual(result,dict(cuts=[True,False],margins=[0.,0.],score=1.,tied=True))
        self.assertEqual(decoder.decode([],[[2.]]),dict(cuts=[],margins=[],score=2.,tied=False))
        self.assertEqual(decoder.decode([0.],[[0.,0.],[0.]])["cuts"],[False])

    def test_binary_precision(self):
        tiny = float.fromhex("0x1p-149")
        self.assertEqual(decoder.units(tiny),1)
        # A double-precision accumulation would drop this positive cut.
        result = decoder.decode([tiny],[[decoder.LIMIT,decoder.LIMIT],[0.]])
        self.assertEqual(result["margins"],[tiny])
        self.assertEqual(result["cuts"],[True])
        self.assertFalse(result["tied"])
        for value in (True,0,1.1,float("inf"),float("nan"),2.**128,tiny/2):
            with self.assertRaises(ValueError):
                decoder.units(value)
        for bad in ([],[[0.]],[[1.,0.],[]],[[0.],[0.,1.]]):
            with self.assertRaises(ValueError):
                decoder.decode([0.],bad)

    def test_full_length(self):
        logits = [float(j%7-3) for j in range(90)]
        triangle = [[0.]*(91-j) for j in range(91)]
        out = decoder.decode(logits,triangle)
        self.assertEqual(out["cuts"],[v>0 for v in logits])
        self.assertEqual(out["margins"],logits)


@unittest.skipUnless(READY, "Requires the CPU Torch environment")
class Learned(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1217)

    def inputs(self):
        x = torch.randn(5,51,134)
        mask = torch.arange(51)[None,:] < torch.tensor([0,1,3,17,51])[:,None]
        x[...,129:132] = torch.rand(5,51,3)+.125
        return x,mask

    def test_geometry(self):
        x = torch.zeros(2,4,134)
        x[:,0,129:132] = torch.tensor([2,1,3])
        x[:,1,129:132] = torch.tensor([4,3,2])
        x[:,2,129:132] = torch.tensor([1,2,5])
        mask = torch.arange(4)[None,:] < torch.tensor([1,3])[:,None]
        basis,actual = model.geometry(x,mask)
        seen = 0
        for row,stops,starts in ((0,[1,4.5],[0,1.5]),(1,[1,4.5,7.5,12.75],[0,1.5,5.5,7.75])):
            for i in range(len(starts)):
                for j in range(i,len(stops)):
                    width,runs = stops[j]-starts[i], j-i+1
                    s,r = width/(1+width),runs/(1+runs)
                    torch.testing.assert_close(basis[row,i,j],torch.tensor([1,s,r,s*s,s*r,r*r]))
                    self.assertTrue(actual[row,i,j])
                    seen += 1
        self.assertEqual(actual.sum().item(),seen)
        self.assertFalse(basis[~actual].any())

    def test_initialization_and_gradients(self):
        heads = []
        for arm in model.ARMS:
            torch.manual_seed(1217)
            net = model.Network(arm)
            heads.append(net)
            self.assertEqual(sum(p.numel() for p in net.parameters()),159335)
            x,mask = self.inputs()
            model.checked_mask(mask)
            u,spans = net(x,mask)
            self.assertFalse(spans.any())
            self.assertTrue(u.equal(model.base.Network.forward(net,x,mask)))
            self.assertTrue(u.equal(model.local(u,spans,mask)))
            loss = model.objective(arm,u,spans,(u.detach()<.2),mask)
            loss.backward()
            self.assertTrue(all(torch.isfinite(t.grad).all() for t in net.parameters()))
            self.assertTrue(net.query.weight.grad.any())
            self.assertTrue(net.width.weight.grad.any())
            self.assertFalse(net.key.weight.grad.any())
        for a,b in zip(*[m.parameters() for m in heads],strict=True):
            self.assertTrue(a.equal(b))

    def test_partition_values_and_gradients(self):
        for n in range(7):
            u = torch.randn(1,n,dtype=torch.double,requires_grad=True)
            s = torch.randn(1,n+1,n+1,dtype=torch.double,requires_grad=True)
            flags = torch.randint(2,(1,n),dtype=torch.bool)
            mask = torch.ones_like(flags)
            table = enumerate_paths(u[0],[s[0,i,i:] for i in range(n+1)])
            target = tuple(i for i,k in enumerate(flags[0],1) if k)
            oracle = torch.logsumexp(torch.stack(list(table.values())),0)-table[target]+u.sum()*0
            actual = model.objective("joint",u,s,flags,mask)
            torch.testing.assert_close(oracle,actual,atol=1e-12,rtol=1e-12)
            a,b = (torch.autograd.grad(y,(u,s)) for y in (actual,oracle))
            for x,y in zip(a,b,strict=True):
                torch.testing.assert_close(x,y,atol=1e-12,rtol=1e-12)

    def test_binary_limit_and_variable_lengths(self):
        _,mask = self.inputs()
        flags = torch.randint(2,mask.shape)
        u = torch.randn(mask.shape,dtype=torch.double,requires_grad=True)
        s = torch.zeros(5,52,52,dtype=torch.double)
        losses = [model.objective(k,u,s,flags,mask) for k in model.ARMS]
        torch.testing.assert_close(*losses,atol=1e-12,rtol=1e-12)
        gradients = [torch.autograd.grad(y,u)[0] for y in losses]
        torch.testing.assert_close(*gradients,atol=1e-12,rtol=1e-12)
        self.assertFalse(gradients[1][~mask].any())
        self.assertEqual(model.joint_losses(u,s,flags,mask)[0].item(),0.)
        with self.assertRaises(ValueError):
            model.checked_mask(torch.tensor([[True,False,True]]))

    def test_padded_features_and_sequences(self):
        x,mask = self.inputs()
        net = model.Network("joint")
        with torch.no_grad():
            net.query.weight.fill_(.02)
            net.width.weight.normal_()
            a,b = net(x,mask)
            x[~mask] = math.nan
            c,d = net(x,mask)
            self.assertTrue(a.equal(c) and b.equal(d))
            for i,n in enumerate(mask.sum(1).tolist()):
                unaries,arc = net(x[i:i+1,:n],mask[i:i+1,:n])
                torch.testing.assert_close(a[i,:n],unaries[0])
                torch.testing.assert_close(b[i,:n+1,:n+1],arc[0])


if __name__ == "__main__":
    unittest.main()
