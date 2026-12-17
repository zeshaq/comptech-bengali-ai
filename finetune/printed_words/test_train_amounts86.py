"""Invented, paired examples with no file-backed development inputs."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(k) for k in ("PIL","torch","safetensors","numpy")), "CPU Torch required")
class Amounts(unittest.TestCase):
    def setUp(self):
        import train_amounts86 as train
        import numpy as np

        self.tr = train
        self.enterContext(patch.object(train,"COUNT",4))
        self.alphabet = "০১২৩৪৫৬৭৮৯0123456789.,৳a"
        texts = ["০1234৫6","12345678","০১২৩৪৫৬৭৮","1২3৪5৬7৮9০"]
        self.opts = {}
        for i,k in enumerate(train.ARMS):
            words = texts if i%2 == 0 else [train.spelling(t,j%2==1) for j,t in enumerate(texts)]
            y = np.zeros((4,24),dtype="int32")
            for j,w in enumerate(words):
                y[j,:len(w)] = [1+self.alphabet.index(c) for c in w]
            x = np.full((4,32,256),i%2,dtype="uint8")
            if i > 1:
                x[1:3,1,2] += 10
            self.opts[k] = dict(word_images=x,frames=np.full(4,52),sizes=np.array(list(map(len,words))),targets=y)

    def compare(self):
        self.tr.compare(self.opts,self.alphabet)

    def test_pairing(self):
        self.compare()
        self.assertEqual(self.tr.spelling("০১২৩৪৫৬৭৮৯",True),"৳০,১২,৩৪,৫৬৭.৮৯")
        self.assertEqual(self.tr.spelling("0123456",False),"01234.56")
        self.opts["joint"]["word_images"][[0,1]] = self.opts["joint"]["word_images"][[1,0]]
        with self.assertRaises(ValueError):
            self.compare()

    def test_targets(self):
        for arm in ("joint","marks"):
            self.opts[arm]["targets"][0][1] = 2
        with self.assertRaises(ValueError):
            self.compare()

    def test_uncompressed_frames(self):
        self.opts["jpeg"]["frames"][0] = 43
        with self.assertRaises(ValueError):
            self.compare()

    def test_ctc(self):
        self.opts["joint"]["frames"][1] = 9
        with self.assertRaises(ValueError):
            self.compare()

    def test_padding(self):
        self.opts["marks"]["targets"][0,23] = 9
        with self.assertRaises(ValueError):
            self.compare()

    def test_prefix(self):
        for data in self.opts.values():
            data["targets"][0,:2] = 1
        with self.assertRaises(ValueError):
            self.compare()


if __name__ == "__main__":
    unittest.main()
