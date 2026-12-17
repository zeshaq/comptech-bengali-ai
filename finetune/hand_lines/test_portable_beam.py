"""Synthetic differential tests. No training paths, model files or archived inputs."""
from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

if find_spec("numpy"):
    import numpy as np
    if __package__:
        from . import portable_beam as native, benchmark_beam as bench
    else:
        import portable_beam as native
        import benchmark_beam as bench
else:
    native = None

TRAIN = [bytes([1, 2, 2, 3, 1, 2, 3]), bytes([164, 128, 4, 127, 1])]
TOOLCHAIN = native and all(Path(p).is_file() for p in native.TOOLCHAIN)


@unittest.skipUnless(native, "Requires NumPy")
class IntegrityTests(unittest.TestCase):
    def test_fresh_pinned_build_only(self):
        with patch.object(native, "NATIVE", "changed"), patch.object(native.ct, "CDLL") as load:
            with self.assertRaisesRegex(ValueError, "source"), native.compiled():
                self.fail("compiled changed source")
            load.assert_not_called()
        with patch.object(native, "TOOLCHAIN", {native.SOURCE: "changed"}):
            with self.assertRaisesRegex(ValueError, "compiler"), native.compiled():
                self.fail("unverified compiler")

    def test_malformed_prior(self):
        with self.assertRaises(ValueError):
            native.Prior(native.ref.CharacterLM([b"\x01"], 3))
        for key in [b"\x00", b"\xff", bytes([1, 2, 3, 4])]:
            lm = native.ref.CharacterLM(TRAIN)
            lm._table[key] = lm._table[b""]
            with self.assertRaises(ValueError):
                native.Prior(lm)
        lm = native.ref.CharacterLM(TRAIN)
        lm._table[b""] = np.full(164, np.nan)
        with self.assertRaises(ValueError):
            native.Prior(lm)

    def test_invalid_triples(self):
        good = np.zeros((1, 3, 128, 165), np.float32)
        for bad in (good[:0], good[:, :2], good[:, :, :-1].copy(), good[:, :, :, :-1].copy(),
                    good.astype(np.float64), good[:, :, ::-1], good.repeat(33, axis=0)):
            with self.assertRaises(ValueError):
                native.validate(bad)
        for x in (np.nan, np.inf, -np.inf):
            good.flat[0] = x
            with self.assertRaises(ValueError):
                native.validate(good)


@unittest.skipUnless(TOOLCHAIN, "Requires NumPy and the pinned local C++ toolchain")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib, cls.build = cls.enterClassContext(native.compiled())
        cls.lm = native.ref.CharacterLM(TRAIN)
        cls.prior = native.Prior(cls.lm)

    def compare_all(self, x):
        ids, ns, scores = native.search(self.lib, x, self.prior, 1)
        for a, b in zip((ids, ns, scores), native.search(self.lib, x, self.prior, 4), strict=True):
            np.testing.assert_array_equal(a, b)
        for i, item in enumerate(x):
            for j, model in enumerate((None, self.lm)):
                expected = native.ref.search(item, model)
                n = len(expected)
                paths = [ids[i, j, k, :ns[i, j, k]].tobytes() for k in range(n)]
                self.assertEqual(paths, [p for p, _ in expected])
                np.testing.assert_allclose(scores[i, j, :n], [s for _, s in expected], atol=1e-12, rtol=0)
                self.assertTrue(np.isneginf(scores[i, j, n:]).all())
        return ids, ns, scores

    def test_uniform_and_unsigned_ties(self):
        x = np.full((2, 1, 165), -1e35)
        x[1, 0, :125] = -np.inf
        ids, ns, _ = self.compare_all(x)
        self.assertEqual(ns[0, 0, 0], 0)
        self.assertEqual(ids[0, 0, 1:, 0].tolist(), list(range(1, 16)))
        self.assertEqual(ids[1, 0, :, 0].tolist(), list(range(125, 141)))

    def test_repeated_and_merged_paths(self):
        x = np.full((2, 8, 165), -np.inf)
        x[0, np.arange(8), [1, 1, 0, 1, 0, 1, 2, 2]] = 0
        x[1, :2, :2] = np.log([.55, .45])
        x[1, 2:, 0] = 0
        ids, ns, scores = self.compare_all(x)
        self.assertEqual(ids[0, 0, 0, :ns[0, 0, 0]].tolist(), [1, 1, 1, 2])
        self.assertEqual(ids[1, 0, 0, :ns[1, 0, 0]].tolist(), [1])
        self.assertAlmostEqual(np.exp(scores[1, 0, 0]), 1-.55**2)

    def test_extreme_scores_and_suffix_backoff(self):
        rng = np.random.default_rng(41)
        for steps in (1, 2, 3, 6, 16, 40):
            x = np.full((8, steps, 165), -np.inf)
            channels = [0, 1, 2, 3, 127, 128, 164]
            x[:, :, channels] = rng.choice([-np.inf, -1e32, -1001., -1000., -1., -.5, 0.], (8, steps, 7))
            x[:, :, 0] = rng.choice([-1e32, -1001., -1000., -1., -.5, 0.], (8, steps))
            self.compare_all(x)
        self.compare_all(rng.standard_normal((5, 17, 165)))

    def test_maximum_path_and_ties(self):
        x = np.full((2, 256, 165), -np.inf)
        x[0, :, :3] = -1e30
        sequence = np.where(np.arange(256) % 2, 128, 164)
        x[1, np.arange(256), sequence] = 0
        ids, ns, _ = self.compare_all(x)
        self.assertEqual(ns[1, 0, 0], 256)
        self.assertEqual(ids[1, 0, 0].tolist(), sequence.tolist())

    def test_all_twelve_outputs(self):
        for batch in bench.inputs()[1]:
            x = batch[:2].copy()
            x[0, 0, 0, :] = 0
            x[0, 0, 0, 60] = 1e-26
            x[1, :, :2, 0] = np.finfo(np.float32).max
            x[1, :, :2, 1] = -np.finfo(np.float32).max
            gold = [native.ref.decode(row, self.lm) for row in x]
            self.assertEqual(gold[0]["logical-1217"][0], 60)
            for threads in (1, 4):
                self.assertEqual(native.decode(self.lib, x, self.prior, threads), gold)

    def test_native_bounds(self):
        good = np.zeros((1, 1, 165))
        for bad in (good[:0], good[:, :, :164], good.astype(np.float32), good.repeat(129, axis=0),
                    good.repeat(257, axis=1), *(np.full_like(good, v) for v in (np.inf, -np.inf, np.nan, 1e41))):
            with self.assertRaises(ValueError):
                native.search(self.lib, bad, self.prior, 1)
        for threads in (True, 0, 2, 8):
            with self.assertRaises(ValueError):
                native.search(self.lib, good, self.prior, threads)
        with self.assertRaises(ValueError):
            self.prior.terms.setflags(write=True)
        with self.assertRaises(ValueError):
            self.prior.keys.setflags(write=True)
        # The C ABI checks all element counts before dereferencing any pointer.
        p = good.ctypes.data
        self.assertEqual(self.lib.prefix16(p, 164, 1, 1, p, 1, p, 164, p, 32, p, 32, p, 32, 1), 1)

    def test_harness_fails_closed(self):
        inputs = [bench.inputs()[1][0][:1]]
        args = [self.lib, inputs, self.lm, self.prior, bench.fingerprint(inputs), self.prior.hash, "wrong"]
        for idx in (4, 5):
            with self.assertRaises(ValueError):
                bench.run(*args[:idx], "changed", *args[idx+1:])
        with self.assertRaisesRegex(ValueError, "paths changed"):
            bench.run(*args)
        args[-1] = bench.pinned_output([native.ref.decode(inputs[0][0], self.lm)])
        with patch.object(bench, "PLAN", (bench.ARMS,)):
            receipt = bench.run(*args)
        self.assertEqual(receipt["n"], 1)
        self.assertEqual(set(receipt["seconds"]), set(bench.ARMS))
        self.assertEqual(receipt["paths_sha256"], args[-1])
