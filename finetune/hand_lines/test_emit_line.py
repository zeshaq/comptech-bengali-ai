from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(p) for p in ("torch","safetensors","numpy")), "Torch required")
class Frames(unittest.TestCase):
    def test_emission_types(self):
        import emit_line as emit
        import numpy as np
        x = np.zeros((2,128,165),dtype=np.float32)
        emit.verify(x, 512, 2)
        for bad in (x.astype(np.float16), x[:1], x[:,:-1], x[:,:,:-1], x+np.nan):
            with self.assertRaises(ValueError):
                emit.verify(bad,512,2)


if __name__ == "__main__":
    unittest.main()
