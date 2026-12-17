"""Small hand-calculated margin checks with no private inputs."""
import unittest
import numpy as np
from finetune.hand_lines import margins79 as model


class Margins(unittest.TestCase):
    def test_round_edge_and_cap(self):
        box = [1,11,41,21]
        self.assertEqual(model.correct(box,[0]*4,50,30),(box,False))
        self.assertEqual(model.correct(box,[2,-2,2,.25],50,30),([6,8,46,24],False))
        self.assertEqual(model.correct(box,[-2,0,1,0],45,30),([0,11,45,21],False))
        dest = [3,12,40,21]
        self.assertEqual(model.correct(box,model.residual(box,dest),50,30),(dest,False))

    def test_degenerate_keeps_identity(self):
        box = [3,7,4,40]
        self.assertEqual(model.correct(box,[1,0,-1,0],80,80),(box,True))
        for bad in ([float("nan")]*4,[],[float("inf")]*4):
            with self.assertRaises(ValueError):
                model.correct(box,bad,80,80)

    def test_edge_orientation_and_page_borders(self):
        for box in ([10,10,138,58],[0,0,150,72]):
            x,y,u,v = box
            page = np.full((72,150),255,np.uint8)
            page[y:v,x:u] = 23
            cues = model.edges(page,box)
            self.assertEqual(cues.shape,model.SHAPE)
            self.assertTrue(np.all(cues[:,:24] == 255))
            self.assertTrue(np.all(cues[:,24:] == 23))
            self.assertTrue(np.all(page[y:v,x:u] == 23))
