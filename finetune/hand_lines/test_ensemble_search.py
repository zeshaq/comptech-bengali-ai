"""Entirely synthetic differential, exhaustive and negative tests for the ensemble path."""
from collections import Counter, defaultdict
from dataclasses import FrozenInstanceError
from importlib.util import find_spec
from itertools import groupby
import math
from pathlib import Path
import unittest
from unittest.mock import patch

if find_spec("numpy"):
    import numpy as np
    if __package__:
        from . import ensemble_search as e
    else:
        import ensemble_search as e
else:
    e = None


TOOLCHAIN = e and all(Path(path).is_file() for path in e.old.TOOLCHAIN)
TRAIN = [bytes(seq) for seq in ((1, 2, 2, 1, 164), (2, 1, 2, 128, 1), (2, 2, 164, 1))]


def weight(prefix):
    """Direct overlapping suffix counts, independent of the reference table implementation."""
    terms = []
    for j, label in enumerate(prefix):
        p = 1/164
        for k in range(min(3, j)+1):
            history = prefix[j-k:j]
            following = [line[i] for line in TRAIN for i in range(k, len(line))
                         if line[i-k:i] == history]
            mass = 4 if k else 164
            p = (following.count(label)+mass*p)/(len(following)+mass)
        terms.append(.2*(math.log(p)+3))
    return math.fsum(terms)


def brute(emissions, channels):
    """Enumerate distinct raw paths, merge by collapse, apply the width after every frame."""
    paths = [((), 1.0)]
    for row in emissions:
        members = defaultdict(list)
        for path, prob in paths:
            for c, p in zip(channels, row, strict=True):
                if p:
                    extended = path+(c,)
                    prefix = bytes(t for t, _ in groupby(extended) if t)
                    members[prefix].append((extended, prob*float(p)))
        score = {key: math.log(math.fsum(v for _, v in entries))+weight(key) for key, entries in members.items()}
        best = sorted(members, key=lambda key: (-score[key], len(key), key))[:16]
        paths = [path for key in best for path in members[key]]
    return [(key, score[key]) for key in best]


@unittest.skipUnless(e, "Requires NumPy")
class Checks(unittest.TestCase):
    def test_closed_build(self):
        for key in ("PORTABLE", "NATIVE", "LIBRARY"):
            if key == "LIBRARY" and not TOOLCHAIN:
                continue
            with patch.object(e, key, "changed"), patch.object(e.ct, "CDLL") as loader:
                with self.assertRaises(ValueError), e.compiled():
                    self.fail("built or loaded changed library")
                loader.assert_not_called()
        with patch.object(e.old, "TOOLCHAIN", {e.SOURCE:"incorrect"}), self.assertRaises(ValueError), e.compiled():
            self.fail("unverified toolchain")

    def test_prior_and_bounds(self):
        lm = e.ref.CharacterLM(TRAIN)
        p = e.Prior(lm)
        self.assertEqual(p.fingerprint(), e.old.Prior(lm).hash)
        self.assertEqual(p.hash, p.fingerprint())
        for a in (p.keys, p.terms, p.maxima):
            with self.assertRaises(ValueError):
                a.setflags(write=True)
        with self.assertRaises(FrozenInstanceError):
            p._maxima = b""
        np.testing.assert_array_equal(p.maxima[:, -1], p.terms.max(axis=1))
        for i in range(11):
            np.testing.assert_array_equal(p.maxima[:, i], p.terms[:, i*16:i*16+16].max(axis=1))
        with self.assertRaises(ValueError):
            e.Prior(e.ref.CharacterLM([b"\x01"], 2))
        for bad in (np.inf, np.nan, -np.inf, -1e41, 1e41):
            lm._table[b""] = np.full(164, bad)
            with self.assertRaises(ValueError):
                e.Prior(lm)

    def test_balanced_schedule_and_control_pin(self):
        for position in range(4):
            self.assertEqual(Counter(run[position] for run in e.PLAN), {key:2 for key in e.ARMS})
        orders = Counter(pair for run in e.PLAN for pair in zip(run, run[1:]))
        self.assertEqual(orders, {(a,b):2 for a in e.ARMS for b in e.ARMS if a != b})
        with patch.object(e, "SYNTHETIC", "changed"), self.assertRaises(ValueError):
            e.synthetic()

    def test_malformed_batches(self):
        x = np.zeros((1, 3, 128, 165), np.float32)
        for bad in (x[:0], x[:, :2], x[:, :, :-1].copy(), x[:, :, :, :-1].copy(), x.astype(np.float64),
                    x.repeat(33, axis=0), x[:, :, ::-1], x.transpose(0, 1, 3, 2),
                    *(np.full_like(x, q) for q in (np.nan, np.inf, -np.inf))):
            with self.assertRaises(ValueError):
                e.validate(bad)
        for frames in (128, 192, 256, 320, 384):
            e.validate(np.zeros((1, 3, frames, 165), np.float32))


@unittest.skipUnless(TOOLCHAIN, "Requires NumPy and pinned local C++ compiler")
class Comparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib, _ = cls.enterClassContext(e.compiled())
        cls.old, _ = cls.enterClassContext(e.old.compiled())
        cls.lm = e.ref.CharacterLM(TRAIN)
        cls.prior = e.Prior(cls.lm)
        cls.flat = e.ref.CharacterLM(TRAIN)
        cls.flat._table = {b"": np.zeros(164)}

    def compare(self, x, lm=None):
        if lm is None:
            lm = self.lm
        table = e.Prior(lm)
        control = e.old.search(self.old, x, e.old.Prior(lm), 1)
        stats = {}
        for full in (True, False):
            for threads in (1, 4):
                results = e.search(self.lib, x, table, threads, counters=stats, full_scan=full)
                if full:
                    self.assertEqual(stats["row_bypass"]+stats["block_bypass"], 0)
                for got, expected in zip(results, control, strict=True):
                    self.assertTrue(got.tobytes() == expected[:, 1].tobytes())
                top = e.search(self.lib, x, table, threads, full_scan=full, ranks=1)
                for got, expected in zip(top, results, strict=True):
                    self.assertTrue(got.tobytes() == expected[:, :1].tobytes())
        return (*results, stats)

    def test_exhaustive(self):
        rng = np.random.default_rng(68)
        for channels in ((0, 1, 2), (0, 1, 128, 164)):
            for steps in (1, 3, 5, 7):
                prob = rng.dirichlet(np.ones(len(channels)), size=steps)
                x = np.full((1, steps, 165), -np.inf)
                x[0, :, list(channels)] = np.log(prob).T
                expected = brute(prob, channels)
                ids, sizes, scores, _ = self.compare(x)
                n = len(expected)
                paths = [ids[0, j, :sizes[0, j]].tobytes() for j in range(n)]
                self.assertEqual(paths, [key for key, _ in expected])
                np.testing.assert_allclose(scores[0, :n], [v for _, v in expected], rtol=0, atol=1e-12)
                self.assertTrue(np.isneginf(scores[0, n:]).all())

    def test_blank_dominated_and_merge_before_bounds(self):
        x = np.full((1, 2, 165), -np.inf)
        x[0, :, :2] = np.log([[.50001, .49999], [.9999, .0001]])
        self.assertEqual(self.compare(x[:, :1].copy(), self.flat)[1][0, 0], 0)
        ids, sizes, scores, _ = self.compare(x, self.flat)
        self.assertEqual(ids[0, 0, :sizes[0, 0]].tolist(), [1])
        self.assertAlmostEqual(math.exp(scores[0, 0]), 1-.50001*.9999)
        # A weak arrival still changes a child's score when every row is prunable.
        x.fill(-np.inf)
        x[0, 0, :16] = 0.
        x[0, 1, [0, 15]] = (0., -21.)
        ids, _, scores, stats = self.compare(x, self.flat)
        self.assertEqual(stats["row_bypass"], 16*164)
        self.assertEqual(stats["merges"], 15)
        self.assertEqual(ids[0, 0, 0], 15)
        self.assertAlmostEqual(scores[0, 0], math.log1p(2*math.exp(-21)), places=15)

    def test_equal_bound_must_not_prune(self):
        # New 1 beats an incumbent 159 on lexicographic order at equal weight.
        x = np.full((1, 2, 165), -np.inf)
        x[:, :, 0] = 0
        x[0, 0, 145:160] = 0
        x[0, 1, 1] = 0
        ids, sizes, _, stats = self.compare(x, self.flat)
        self.assertEqual(sizes[0, 0], 0)
        self.assertEqual(ids[0, 1:, 0].tolist(), [1]+list(range(145, 159)))
        self.assertGreater(stats["block_bypass"], 0)

    def test_uniform_tails_repeats_and_reserved(self):
        for scale in (0., -1e35):
            x = np.full((2, 24, 165), scale)
            x[1, :, :126] = -np.inf
            self.compare(x, self.flat)
        x = np.full((2, 8, 165), -np.inf)
        x[0, np.arange(8), [162, 162, 0, 162, 0, 163, 164, 164]] = 0
        x[1, :, 0] = 0
        ids, sizes, _, _ = self.compare(x)
        self.assertEqual(ids[0, 0, :sizes[0, 0]].tolist(), [162, 162, 163, 164])
        self.assertEqual(sizes[1, 0], 0)

    def test_extremes_and_history_fallback(self):
        rng = np.random.default_rng(1668)
        for steps in (1, 2, 5, 9, 65, 256):
            x = np.full((5, steps, 165), -np.inf)
            channels = [0, 1, 2, 3, 64, 127, 128, 164]
            x[:, :, channels] = rng.choice([-np.inf, -1e40, -1001., -1000., -1., -.5, 0., 1e35], (5, steps, 8))
            x[:, :, 0] = rng.choice([-1e35, -1001., -1000., -1., -.5, 0.], (5, steps))
            self.compare(x)
        self.compare(rng.standard_normal((11, 23, 165)))
        # A missing shorter context may still be followed by a learned trigram.
        lm = e.ref.CharacterLM(TRAIN)
        lm._table.pop(bytes([1, 2]))
        self.compare(rng.standard_normal((5, 11, 165)), lm)

    def test_long_buckets(self):
        rng = np.random.default_rng(9868)
        for steps in (320, 384):
            symbols = np.where(np.arange(steps) % 2, 1, 164)
            x = np.full((1, steps, 165), -np.inf)
            x[0, np.arange(steps), symbols] = 0.
            ranked = e.search(self.lib, x, self.prior, 4)
            self.assertEqual(ranked[1][0, 0], steps)
            self.assertEqual(ranked[0][0, 0].tolist(), symbols.tolist())
            logits = rng.standard_normal((1, 3, steps, 165), dtype=np.float32)
            expected = e.ref.search(e.mixture(logits)[0], self.lm)
            for full in (False, True):
                ids, sizes, scores = e.search(self.lib, e.mixture(logits), self.prior, 1, full_scan=full)
                self.assertEqual([ids[0, k, :sizes[0, k]].tobytes() for k in range(16)],
                                 [p for p, _ in expected])
                np.testing.assert_allclose(scores[0], [s for _, s in expected], rtol=0, atol=1e-11)
            self.assertEqual(e.decode(self.lib, logits, self.prior, 4), [list(expected[0][0])])

    def test_wide_parallel_batches(self):
        rng = np.random.default_rng(26067)
        for steps in (320, 384):
            x = rng.normal(size=(5, 3, steps, 165)).astype(np.float32)
            x[:, :, :, 0] += 7
            x[0, :, :, 0] += 90
            x[1, :, ::3, 164] += 15
            x[-1, :, -3:, 163] += 24
            source = np.stack([e.ref.combine([e.ref.log_probs(a) for a in row]) for row in x])
            truth = [e.ref.search(row, self.lm) for row in source]
            expected = [list(r[0][0]) for r in truth]
            for full, method in ((True, e.decode_full_scan), (False, e.decode)):
                self.assertEqual(method(self.lib, x, self.prior, 4), expected)
                self.assertEqual(method(self.lib, x, self.prior, 1), expected)
                ids, sizes, scores = e.search(self.lib, source, self.prior, 4, full_scan=full)
                for i, row in enumerate(truth):
                    got = [ids[i, k, :sizes[i, k]].tobytes() for k in range(16)]
                    self.assertEqual(got, [p for p, _ in row])
                    np.testing.assert_allclose(scores[i], [v for _, v in row], rtol=0, atol=1e-11)

    def test_parallel_order_and_mixture(self):
        rng = np.random.default_rng(1368)
        x = rng.standard_normal((7, 3, 128, 165), dtype=np.float32)
        lim = np.finfo(np.float32).max
        x[0, :, :, 0] = lim
        x[0, :, :, 164] = -lim
        x[1, :, :, :] = 0.
        x.setflags(write=False)
        mixed = np.stack([e.ref.combine([e.ref.log_probs(m) for m in row]) for row in x])
        self.assertEqual(mixed.tobytes(), e.mixture(x).tobytes())
        gold = [q["beam_lm"] for q in e.old.decode(self.old, x, e.old.Prior(self.lm), 1)]
        with patch.object(e.ref, "greedy", side_effect=AssertionError("unexpected greedy")):
            for fun in (e.decode, e.decode_full_scan):
                for n in (1, 2, 7):
                    for threads in (1, 4):
                        self.assertEqual(fun(self.lib, x[:n], self.prior, threads), gold[:n])

    def test_one_ulp_and_weak_last_block(self):
        # The last four labels share a short block. A representable score
        # advantage there must survive the bound despite a longer prefix.
        x = np.full((1, 2, 165), -np.inf)
        x[0, 0, :16] = 0
        x[0, 1, 0] = -1
        x[0, 1, 164] = np.nextafter(-1., 0.)
        ids, sizes, scores, _ = self.compare(x, self.flat)
        self.assertEqual(ids[0, 0, :sizes[0, 0]].tolist(), [164])
        self.assertTrue(np.all(scores[0] == np.nextafter(-1., 0.)))

    def test_fail_closed(self):
        x = np.ones((1, 1, 165))
        for bad in (x[:0], x[:, :, :164], x.astype(np.float32), x.repeat(33, axis=0),
                    x.repeat(385, axis=1), *(np.full_like(x, v) for v in (np.inf, -np.inf, np.nan, 1e41))):
            with self.assertRaises(ValueError):
                e.search(self.lib, bad, self.prior, 1)
        for n in (True, False, 0, 2, 16):
            with self.assertRaises(ValueError):
                e.search(self.lib, x, self.prior, n)
        for kwargs in (dict(ranks=True), dict(ranks=2), dict(full_scan=0)):
            with self.assertRaises(ValueError):
                e.search(self.lib, x, self.prior, 1, **kwargs)
        p = x.ctypes.data
        self.assertEqual(self.lib.ensemble16(p, 164, 1, 1, p, 1, p, 164, p, 12, p, 16,
                                            p, 16, p, 16, p, 4, 1, 1), 1)
        with self.assertRaises(ValueError):
            e.search(self.lib, x, e.old.Prior(self.lm), 1)
