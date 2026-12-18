"""Preserve line identities including empty pages and short intervals."""
import unittest
from importlib.util import find_spec
import os

@unittest.skipUnless(all(find_spec(n) for n in ("torch","safetensors","PIL"))
                    and (find_spec("cv2") or os.getenv("BENCH74")),"CPU model stack needed")
class Boxes(unittest.TestCase):
    def test_predict_and_clip(self):
        from eval import hand_margin_boxes79 as m
        models=[m.training.fresh(s).eval() for s in m.head.SEEDS]
        panels=[m.np.zeros((4,48,128),dtype=m.np.uint8)]*2
        self.assertEqual(m.predict(models,panels).tolist(),[[0.]*4]*2)
        with m.torch.no_grad():
            models[1].trunk[-1].bias.fill_(100.)
            models[2].trunk[-1].bias.fill_(-100.)
        d=m.predict(models,panels)
        self.assertEqual(d.tolist(),[[0.]*4]*2)
        boxes=[[5,5,95,15],[3,20,4,40]]
        self.assertEqual(m.adjust(boxes,d,100,40),(boxes,0))
        self.assertEqual(m.adjust([],[],100,40),([],0))
        self.assertEqual(m.adjust(boxes,[[0]*4,[.5,0,-.5,0]],100,40),(boxes,1))
        with self.assertRaises(ValueError):
            m.adjust(boxes,[],100,40)
