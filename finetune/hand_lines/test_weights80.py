"""Invented numeric priors only. There is no unpinned file import."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

if __package__:
    from . import weights80 as module
else:
    import weights80 as module


class Weights(unittest.TestCase):
    @staticmethod
    def make():
        lm = module.beam.CharacterLM([bytes([1]),bytes([4,5,6,7]),bytes([3,3,3])])
        table = module.search.old.Prior(lm)
        raw = table.keys.tobytes()+table.terms.tobytes()
        # Ensure the test buffer's FP64 region is naturally aligned.
        if len(table.keys)%2:
            lm = module.beam.CharacterLM([bytes([1,2]),bytes([4,5,6,7]),bytes([3,3,3])])
            table = module.search.old.Prior(lm)
            raw = table.keys.tobytes()+table.terms.tobytes()
        return lm,table,raw

    def test_reconstruct(self):
        lm,ref,raw = self.make()
        native = module.search.Prior(lm)
        p,n = module._numeric(raw)
        lookup = module._lookup(p,lm.lines,lm.tokens)
        self.assertEqual(n.fingerprint(),native.hash)
        self.assertEqual(n.bounds_sha256,native.bounds_sha256)
        self.assertEqual(p.fingerprint(),ref.hash)
        for prefix in [*lm._table,b"\x05",b"\x01\x05\x06",b"\x03\x04\x05\x06",b"\xa4"*7]:
            self.assertEqual(lookup.weights(prefix).tobytes(),lm.weights(prefix).tobytes())
            self.assertFalse(lookup.weights(prefix).flags.writeable)
        for item in (p.keys,p.terms,n.keys,n.terms,n.maxima):
            with self.assertRaises(ValueError):
                item.setflags(write=True)

    def test_misaligned_unordered_mutable_and_unsafe(self):
        _,p,raw = self.make()
        nan = p.terms.copy()
        nan[0,0]=np.nan
        for bad in (bytearray(raw),b"",raw[:-1],raw[:-module.ROW],raw[:4]+raw[:-4],
                    p.keys.tobytes()+nan.tobytes(),b"\xff"*4+raw[4:],
                    raw[:4]+b"\x00\x01\x00\x00"+raw[8:]):
            with self.assertRaises(ValueError):
                module._numeric(bad)

    def test_refuse_untrusted(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            path=root/"fake"
            path.write_bytes(bytes(module.LIMIT*module.ROW))
            path.chmod(0o600)
            with self.assertRaises(ValueError):
                module._file(path)
            path.chmod(0o604)
            with self.assertRaises(ValueError):
                module._file(path)
            (root/"indirect").symlink_to(path)
            with self.assertRaises(ValueError):
                module._file(root/"indirect")
