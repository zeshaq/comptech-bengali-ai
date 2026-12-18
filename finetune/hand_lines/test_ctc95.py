"""Synthetic enumeration, closed forms and independent CPU PyTorch checks for study 95."""
from collections import defaultdict
from importlib.util import find_spec
from itertools import groupby, product
import math
from pathlib import Path
import unittest
from unittest.mock import patch

if find_spec("numpy"):
    import numpy as np
    if __package__:
        from . import ctc95 as m
    else:
        import ctc95 as m
else:
    m = None

TOOLCHAIN = m and all(Path(p).is_file() for p in m.old.TOOLCHAIN)


def sample(n, seed=95):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(3, n, 165))*3
    x[:, :, 0] += 5
    p = np.exp(x)
    p /= p.sum(axis=2, keepdims=True)
    return np.log(np.concatenate((p, p.mean(axis=0, keepdims=True))))


def collapsed(row):
    return tuple(c for c, _ in groupby(row) if c)


def exhaustive(logp, channels):
    # Any other nonblank ID would survive collapse, so no other alignment
    # can contribute to any target made up of these IDs.
    prob = np.exp(logp)
    terms = defaultdict(list)
    for seq in product(channels, repeat=logp.shape[1]):
        terms[collapsed(seq)].append([math.prod(row[t, c] for t, c in enumerate(seq)) for row in prob])
    paths, scores = [], []
    for path, data in terms.items():
        paths.append(list(path))
        scores.append([math.log(math.fsum(v)) for v in zip(*data, strict=True)])
    return paths, np.array(scores).T


@unittest.skipUnless(m, "Requires NumPy")
class GuardTests(unittest.TestCase):
    def test_digest_contract(self):
        for key in ("PORTABLE", "NATIVE", "LIBRARY"):
            if key == "LIBRARY" and not TOOLCHAIN:
                continue
            with patch.object(m, key, "wrong"), patch.object(m.ct, "CDLL") as load:
                with self.assertRaises(ValueError), m.compiled():
                    self.fail("Accepted source or binary drift")
                load.assert_not_called()
        with patch.object(m.old, "TOOLCHAIN", {m.SOURCE: "wrong"}):
            with self.assertRaises(ValueError), m.compiled():
                self.fail("Accepted compiler drift")

    def test_shape_type_alignment(self):
        x = sample(7)
        misaligned = np.ndarray(x.shape, dtype=x.dtype, buffer=bytearray(x.nbytes+1), offset=1)
        misaligned[:] = x
        for bad in (None, x.tolist(), x[1:], x[0], x.reshape(4, 1, 7, 165), x[:, :0],
                    sample(257), x[:, ::-1], x[:, :, :-1].copy(), np.asfortranarray(x),
                    x.astype("f4"), x.astype(">f8"), misaligned):
            with self.assertRaises(ValueError):
                m.likelihood(None, bad, [[]], 1)
        for bad in (True, False, 0, 2, 1., 4., np.int64(1), 8, "1"):
            with self.assertRaises(ValueError):
                m.likelihood(None, x, [[]], bad)

    def test_invalid_targets(self):
        x = sample(7)
        for bad in (None, ([],), [], [()], [1], [[0]], [[1, 0]], [[-1]], [[165]], [[257]], [[1.]],
                    [[True]], [[np.int64(1)]], [[1]*8], [[i] for i in range(1, 66)]):
            with self.assertRaises(ValueError):
                m.likelihood(None, x, bad, 1)


@unittest.skipUnless(TOOLCHAIN, "Requires NumPy and the pinned C++ toolchain")
class Scores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib, cls.build = cls.enterClassContext(m.compiled())

    def both(self, x, paths):
        before = x.tobytes(), [p.copy() for p in paths]
        a = m.likelihood(self.lib, x, paths, 1)
        b = m.likelihood(self.lib, x, paths, 4)
        self.assertEqual(a.shape, (4, len(paths)))
        self.assertEqual(a.dtype, np.float64)
        self.assertTrue(a.flags.c_contiguous)
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(before, (x.tobytes(), paths))
        return a

    def test_exhaustive(self):
        for n, channels in ((1, (0, 1, 164)), (4, (0, 128, 162, 163, 164)), (7, (0, 1, 164))):
            x = sample(n)
            x.setflags(write=False)
            paths, truth = exhaustive(x, channels)
            for first in range(0, len(paths), 64):
                actual = self.both(x, paths[first:first+64])
                np.testing.assert_allclose(actual, truth[:, first:first+64], rtol=0, atol=5e-14)

    def test_forced_and_blank(self):
        x = sample(3)
        actual = self.both(x, [[164, 164], [], [164, 1, 164]])
        np.testing.assert_array_equal(actual[:, 1], x[:, :, 0].sum(axis=1))
        for j, mid in ((0, 0), (2, 1)):
            np.testing.assert_array_equal(actual[:, j], x[:, 0, 164]+x[:, 1, mid]+x[:, 2, 164])

    def test_prefixes_and_permuted_columns(self):
        x = sample(128)
        paths = [[1, 2, 2], [1, 3], [1], [], [1, 2, 2, 3], [1, 2], [163, 1], [164], [162]]
        scores = self.both(x, paths)
        np.testing.assert_array_equal(scores, self.both(x, paths[::-1])[:, ::-1])
        for i, path in enumerate(paths):
            np.testing.assert_array_equal(self.both(x, [path])[:, 0], scores[:, i])

    def test_full_capacity(self):
        x = sample(256)
        paths = [[i, 164]*128 for i in range(1, 65)]
        scores = self.both(x, paths)
        for i, path in enumerate(paths):
            truth = sum(x[:, t, c] for t, c in enumerate(path))
            np.testing.assert_array_equal(scores[:, i], truth)

    def test_uniform_formula(self):
        # A target of length l has l positive ink runs and l+1 blank runs.
        # Only adjacent repeats force a positive blank run.
        n = 192
        x = np.full((4, n, 165), -math.log(165))
        paths = [[], [1], [1, 1], [1, 2, 1], [2]*96, [1, 2]*96, [3, 10, 10, 1]*30]
        scores = self.both(x, paths)
        for i, path in enumerate(paths):
            repeats = sum(a == b for a, b in zip(path, path[1:]))
            paths_count = math.comb(n+len(path)-repeats, 2*len(path))
            truth = math.log(paths_count)-n*math.log(165)
            np.testing.assert_allclose(scores[:, i], truth, rtol=0, atol=6e-12)

    def test_rare_paths_and_roundoff(self):
        x = np.full((4, 256, 165), -1e12)
        x[:, :, 0] = 0.
        vals = self.both(x, [[], [1], [1, 164]*128])
        np.testing.assert_array_equal(vals[:, 0], 0.)
        np.testing.assert_array_equal(vals[:, 2], -256e12)
        self.assertTrue(np.isfinite(vals).all())
        for tiny in (-9.9e-11, 1e-12):
            x[:, 0, 0] = tiny
            np.testing.assert_array_equal(self.both(x, [[]]), tiny)

    def test_native_rejection(self):
        x = sample(3)
        for path in ([[], []], [[128], [], [128]], [[1, 1, 2]], [[164]*3]):
            with self.assertRaises(ValueError):
                m.likelihood(self.lib, x, path, 4)
        for z in (math.nan, math.inf, -math.inf, -1.01e-10, 1.01e-12, -1.0000001e12):
            bad = np.full_like(x, -1e12)
            bad[:, :, 0] = 0.
            bad[-1, -1, int(z < -1e12)] = z
            with self.assertRaises(ValueError):
                m.likelihood(self.lib, bad, [[]], 1)
        with self.assertRaises(ValueError):
            m.likelihood(self.lib, x+1e-8, [[]], 1)
        ids = np.array([[1, 0, 2]], np.uint8)
        out = np.empty((4, 1))
        invoke = lambda n: self.lib.ctc95(x.ctypes.data, n, 3, ids.ctypes.data, 3, 1, out.ctypes.data, 4, 1)
        self.assertEqual(invoke(x.size-1), 1)
        self.assertEqual(invoke(x.size), 3)
        ids[0, 1] = 165
        self.assertEqual(invoke(x.size), 3)

    @unittest.skipUnless(find_spec("torch"), "CPU PyTorch required for a second recurrence")
    def test_torch_reference(self):
        import torch
        rng = np.random.default_rng(9501)
        for n in (1, 3, 13, 128, 192, 256):
            x = sample(n, 95+n)
            paths = [[], [164], [1, 164]*(n//2)+[1]*(n%2)]
            for _ in range(12):
                raw = rng.choice([0, 0, 0, 1, 2, 128, 162, 164], n).tolist()
                path = list(collapsed(raw))
                if path not in paths:
                    paths.append(path)
            target = torch.tensor([label for path in paths for label in path])
            lengths = torch.tensor(list(map(len, paths)))
            actual = self.both(x, paths)
            for j, stream in enumerate(x):
                frames = torch.from_numpy(stream).unsqueeze(1).expand(-1, len(paths), -1)
                scores = -torch.nn.functional.ctc_loss(frames, target, torch.full_like(lengths, n),
                                                       lengths, reduction="none")
                np.testing.assert_allclose(actual[j], scores.numpy(), rtol=0, atol=2e-11)
