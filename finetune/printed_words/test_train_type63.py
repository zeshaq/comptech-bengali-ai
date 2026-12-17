from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("PIL","torch","safetensors","numpy")), "CPU Torch required")
class Typography(unittest.TestCase):
    def setUp(self):
        import train_type63 as tr
        import numpy as np

        self.compare = tr.compare
        self.a = dict(word_images=np.zeros((4, 32, 256), dtype=np.uint8),
                      sizes=np.full(4, 7), frames=np.full(4, 22),
                      targets=np.array([[1, 1, 1, 2, 1, 1, 1]+[0]*17]*4))
        self.b = {k: v.copy() for k, v in self.a.items()}
        self.b["word_images"][1:3, 5:10] = 6
        self.b["frames"][2] = 21

    def test_typography(self):
        self.compare(self.a, self.b, "০AB", 2, 1)
        for changed, shift in ((1, 1), (3, 1), (2, 2)):
            with self.assertRaises(ValueError):
                self.compare(self.a, self.b, "০AB", changed, shift)

    def test_identity(self):
        self.b["targets"][2, 3] = 3
        with self.assertRaises(ValueError):
            self.compare(self.a, self.b, "০AB", 2, 1)

    def test_width(self):
        self.b["frames"][0] = 20
        with self.assertRaises(ValueError):
            self.compare(self.a, self.b, "০AB", 2, 2)
        self.b["frames"][0] = 22
        self.b["frames"][2] = 10
        with self.assertRaises(ValueError):
            self.compare(self.a, self.b, "০AB", 2, 1)


if __name__ == "__main__":
    unittest.main()
