"""Synthetic CPU comparisons for the fixed three-seed mixture. No data files."""
import unittest

import numpy as np

if __package__:
    from . import mixture75 as candidate
else:
    import mixture75 as candidate

control = candidate.control


def neutral_prior():
    # Feed the real packer one constant root table without fitting on any IDs.
    root = control.ref.CharacterLM.__new__(control.ref.CharacterLM)
    root.classes = control.K
    root._table = {b"": np.zeros(control.K - 1, dtype=np.float64)}
    return control.Prior(root)


class Mixture75(unittest.TestCase):
    def compare(self, batch):
        original = batch.tobytes()
        batch.setflags(write=False)
        expected = control.mixture(batch)
        for threads in (1, 4):
            result = candidate.mixture(batch, threads)
            self.assertTrue(control.old.valid_array(result, np.float64, 3))
            self.assertEqual(result.shape, expected.shape)
            self.assertTrue(np.isfinite(result).all())
            self.assertTrue(np.array_equal(expected.view(np.uint64), result.view(np.uint64)))
            self.assertFalse(np.shares_memory(result, batch))
        self.assertEqual(original, batch.tobytes())
        return expected

    def test_buckets_and_threads(self):
        random = np.random.default_rng(7501)
        for count, frames in zip((1, 2, 5, 7, 32), control.FRAMES, strict=True):
            with self.subTest(count=count, frames=frames):
                x = random.standard_normal((count, 3, frames, control.K), dtype=np.float32)
                self.compare(x)

    def test_signed_zero_and_tied_peaks(self):
        x = np.zeros((4, 3, 128, control.K), np.float32)
        x[:, :, :, ::2] = -0.0
        x[1, :, :, 2:] = -1.e5
        x[2] = np.finfo(np.float32).max
        x[3, :, :, ::4] = -np.finfo(np.float32).max
        self.assertTrue(np.signbit(x[0]).any() and not np.signbit(x[0]).all())
        expected = self.compare(x)
        self.assertTrue(np.array_equal(expected[0], expected[2]))
        self.assertTrue(np.array_equal(expected[1, :, 0], expected[1, :, 1]))

    def test_extreme_gaps_and_rounding(self):
        limit = np.finfo(np.float32)
        values = np.array([0., -0., limit.smallest_subnormal, -limit.smallest_subnormal,
                           limit.tiny, -limit.tiny, -1., -1.-limit.eps, -37., -700., -708.,
                           -709., -744., -745., -746., -1.e20, -limit.max], np.float32)
        rng = np.random.default_rng(7502)
        x = rng.choice(values, size=(4, 3, 192, control.K))
        x[-1, 0, :, 3] = limit.max
        x[-1, 1, :, 6] = limit.max
        x[-1, 2, :, 9] = limit.max
        self.compare(x)
        # Sample all finite binary32 exponent ranges, including both signs.
        bits = rng.integers(0, 2**32, size=x.shape, dtype=np.uint32)
        bits[(bits & 0x7f800000) == 0x7f800000] ^= 0x00800000
        self.compare(bits.view(np.float32))

    def test_seed_order_matters(self):
        rng = np.random.default_rng(7503)
        x = rng.standard_normal((3, 3, 256, control.K), dtype=np.float32)
        first = self.compare(x)
        last = self.compare(x[:, ::-1].copy())
        self.assertFalse(np.array_equal(first.view(np.uint64), last.view(np.uint64)))

    def test_rejections(self):
        x = np.zeros((2, 3, 128, control.K), np.float32)
        misaligned = np.ndarray(x.shape, np.float32, buffer=bytearray(x.nbytes + 1), offset=1)
        invalid = [[], x[0], x[:0], x[:1].repeat(33, axis=0), x[:, :2].copy(),
                   x[:, :, :-1].copy(), x[:, :, :, 1:].copy(), x.astype(np.float64),
                   x.astype(">f4"), x[:, :, ::-1], np.asfortranarray(x), misaligned,
                   x.view(np.recarray)]
        for value in (np.nan, np.inf, -np.inf):
            bad = x.copy()
            bad.flat[-1] = value
            invalid.append(bad)
        for bad in invalid:
            for fn in (control.mixture, candidate.mixture):
                with self.assertRaises(ValueError):
                    fn(bad)
            with self.assertRaises(ValueError):
                candidate.decode(None, bad, neutral_prior(), 4)
        for threads in (True, 0, 2, 4., np.int64(1)):
            with self.assertRaises(ValueError):
                candidate.mixture(x, threads)
            with self.assertRaises(ValueError):
                candidate.decode(None, x, neutral_prior(), threads)
        with self.assertRaises(ValueError):
            candidate.decode(None, x, None, 1)

    def test_native_winners_and_ranks(self):
        rng = np.random.default_rng(7504)
        x = rng.standard_normal((5, 3, 128, control.K), dtype=np.float32)
        x[0] = 0.
        x[1, :, ::2, 0] = 60.
        x[2] *= 1000.
        prior = neutral_prior()
        with control.compiled() as (lib, _):
            expected = control.decode(lib, x, prior, 1)
            ranked = control.search(lib, control.mixture(x), prior, 1)
            for threads in (1, 4):
                self.assertEqual(candidate.decode(lib, x, prior, threads), expected)
                actual = control.search(lib, candidate.mixture(x, threads), prior, threads)
                for a, b in zip(ranked, actual, strict=True):
                    self.assertTrue(a.tobytes() == b.tobytes())
        self.assertEqual(prior.hash, prior.fingerprint())


if __name__ == "__main__":
    unittest.main()
