"""Verify matched schedules, ordered spatial maps and morphology without using handwriting."""
from hashlib import sha256
from importlib.util import find_spec
import unittest

if find_spec("torch") and find_spec("safetensors"):
    import torch
    import fit_variation as trainer
    import line_crnn as line
    import writer_variation as variation


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "Training environment only")
class WriterVariation(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(439)
        self.affine = torch.rand((5,6), generator=gen)
        self.extra = torch.rand((5,8), generator=gen)
        self.images = torch.rand((5,1,48,512), generator=gen)
        self.images[:,:,:,:8] = self.images[:,:,:,-8:] = 0

    def test_original(self):
        self.assertEqual(len(trainer.sources()),5)
        expected = line.augment(self.images, self.affine)
        got = variation.augment(self.images, self.affine, self.extra,"original")
        self.assertTrue(torch.equal(expected,got))
        no_variation = self.extra.clone()
        no_variation[:,[0,3,7]] = 0
        for mode in ("stroke", "both"):
            result = variation.augment(self.images, self.affine, no_variation,mode)
            torch.testing.assert_close(result,expected,atol=.0001,rtol=0)

    def test_taper_and_order(self):
        u = torch.rand((32,8),generator=torch.Generator().manual_seed(53))
        u[:,[0,3]] = 1
        u[:16,[1,4]] = 0
        for width in line.FIT:
            x = torch.linspace(-1,1,width+1)[None]
            y = torch.linspace(-1,1,49)[None,:,None]
            dx, dy = variation.offsets(x, u, width)
            a = x+dx
            b = y+(1-y.square())*dy[:,None]
            self.assertTrue(torch.equal(a[:,[0,-1]],x[:,[0,-1]].expand(len(u),2)))
            self.assertTrue(torch.all(b[:,0]==-1) and torch.all(b[:,-1]==1))
            self.assertLessEqual(dx.abs().max().item()*width/2,3.001)
            self.assertLessEqual(dy.abs().max().item()*24,2.001)
            self.assertGreater(torch.diff(a).min().item()*width/2,.778)
            self.assertGreater(torch.diff(b,dim=1).min().item()*24,.833)

    def test_direction_and_fraction(self):
        a = torch.zeros(2,1,5,5)
        a[:,:,2,2] = 1
        u = torch.ones(2,8)
        u[0,6] = 0
        y = variation.thicken_or_thin(a,u)
        self.assertAlmostEqual(y[0,0,2,2].item(),.65)
        self.assertAlmostEqual(y[0,0,2,3].item(),0.)
        self.assertAlmostEqual(y[1,0,2,2].item(),1.)
        self.assertAlmostEqual(y[1,0,2,3].item(),.35)
        self.assertAlmostEqual(y[1,0,0,0].item(),0.)
        self.assertTrue(torch.equal(variation.thicken_or_thin(a+1,u)-y,torch.ones_like(y)))

    def test_affine_composition(self):
        # Compare built-in CPU affine sampling and explicit normalized pixel-center transforms.
        shape = self.images.shape
        a = variation.grid(shape,self.affine,torch.zeros_like(self.extra),True)
        b = variation.grid(shape,self.affine,self.extra,False)
        torch.testing.assert_close(a,b,atol=3e-7,rtol=0)

    def test_independent_stream(self):
        rng = torch.Generator().manual_seed(1217+61000)
        state = torch.random.get_rng_state()
        d1,d2 = sha256(),sha256()
        a = variation.draws(31,rng,d1)
        b = variation.draws(31,torch.Generator().manual_seed(1217+61000),d2)
        self.assertTrue(torch.equal(a,b) and d1.digest()==d2.digest())
        self.assertFalse(torch.equal(a,variation.draws(31,rng,d1)))
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))

    def test_input_preservation(self):
        x = self.images.clone()
        outputs = []
        for condition in variation.MODES:
            y = variation.augment(self.images,self.affine,self.extra,condition)
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))
            self.assertGreaterEqual(y.min(),0)
            self.assertLessEqual(y.max(),1)
            self.assertTrue(all(not torch.equal(y,z) for z in outputs))
            outputs.append(y)
        self.assertTrue(torch.equal(x,self.images))
        with self.assertRaises(ValueError):
            variation.augment(x,self.affine,self.extra[:4],"stroke")
        with self.assertRaises(ValueError):
            variation.augment(x,self.affine,self.extra,"unknown")


if __name__ == "__main__":
    unittest.main()
