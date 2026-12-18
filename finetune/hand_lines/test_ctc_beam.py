"""Exhaustively sum tiny path spaces without reusing the prefix recurrence."""
from collections import defaultdict
from hashlib import sha256
from importlib.util import find_spec
import itertools
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if find_spec("numpy"):
    import numpy as np
    import ctc_beam as beam
else:
    beam = None


TRAIN = [bytes([1, 2, 2, 1, 1]), bytes([2, 1, 2, 2]), bytes([1, 1, 2])]


def language(prefix, c, labels):
    """Direct counts over each separate training string, including overlapping occurrences."""
    prob = 1/labels
    for k in range(min(3, len(prefix))+1):
        context = prefix[-k:] if k else b""
        starts = [row[i] for row in TRAIN for i in range(k, len(row)) if row[i-k:i] == context]
        mass = 4 if k else labels
        prob = (starts.count(c) + mass*prob)/(len(starts)+mass)
    return prob


def brute(probs, width, with_lm=False):
    """Enumerate every surviving path. Sum products before scoring and pruning each frame."""
    paths = [((), 1.0)]
    for frame in probs:
        grouped = defaultdict(list)
        for path, value in paths:
            for c, p in enumerate(frame):
                if p > 0:
                    updated = path+(c,)
                    prefix = bytes(t for t, _ in itertools.groupby(updated) if t != 0)
                    grouped[prefix].append((updated, value*float(p)))
        scores = {}
        for prefix, members in grouped.items():
            score = math.log(math.fsum(v for _, v in members))
            if with_lm:
                score += .2*sum(math.log(language(prefix[:j], c, len(frame)-1))+3. for j, c in enumerate(prefix))
            scores[prefix] = score
        keep = sorted(grouped, key=lambda x: (-scores[x], len(x), x))[:width]
        paths = [p for prefix in keep for p in grouped[prefix]]
    return [(prefix, scores[prefix]) for prefix in keep]


@unittest.skipUnless(beam, "Requires NumPy")
class PrefixTests(unittest.TestCase):
    def test_against_enumeration(self):
        rng = np.random.default_rng(48)
        for classes in (3, 4):
            lm = beam.CharacterLM(TRAIN, classes)
            for n in (1, 2, 4, 6):
                logits = rng.normal(size=(n, classes)).astype(np.float32)
                logp = beam.log_probs(logits)
                p = np.exp(logits.astype(np.float64))
                p /= p.sum(axis=1, keepdims=True)
                for width in (1, 3, 16, 5000):
                    for model in (None, lm):
                        got = beam.search(logp, model, width)
                        truth = brute(p, width, with_lm=model is not None)
                        self.assertEqual([z for z, _ in got], [z for z, _ in truth])
                        for (_, a), (_, b) in zip(got, truth):
                            self.assertAlmostEqual(a, b, places=11)
                        if model is None and width == 5000:
                            self.assertAlmostEqual(sum(math.exp(a) for _, a in got), 1.)

    def test_shortest_then_lexicographic_ties(self):
        x = np.full((1, 165), -math.log(165))
        keep = beam.search(x)
        self.assertEqual([k for k, _ in keep], [b""]+[bytes([k]) for k in range(1, 16)])
        p = np.array([[-math.log(2), -math.log(2)], [0., -np.inf]])
        self.assertEqual(beam.search(p, width=1)[0][0], b"")
        self.assertEqual(beam.search(p)[0][0], b"")
        self.assertEqual(beam.greedy(p), [])
        self.assertEqual(beam.search(p[:0]), [(b"", 0.)])

    def test_repeat_and_prefix_merging(self):
        p = np.log(np.array([[.55, .45], [.55, .45]]))
        self.assertEqual(beam.greedy(p), [])
        result = dict(beam.search(p))
        self.assertAlmostEqual(math.exp(result[b"\x01"]), 1-.55**2)
        self.assertNotIn(b"\x01\x01", result)
        seq = [1, 1, 0, 1, 0, 1, 2, 2]
        path = np.full((len(seq), 3), -np.inf)
        path[np.arange(len(seq)), seq] = 0.
        self.assertEqual(beam.search(path), [(bytes([1, 1, 1, 2]), 0.)])
        self.assertEqual(beam.greedy(path), [1, 1, 1, 2])

    def test_mixture_and_extremes(self):
        traces = [np.log(np.array([[1-p, p]])) for p in (.85, .80, .01)]
        mixture = beam.combine(traces)
        self.assertAlmostEqual(math.exp(mixture[0, 1]), 1.66/3)
        self.assertEqual(beam.greedy(mixture), [1])
        self.assertEqual(beam.greedy(np.mean(traces, axis=0)), [])
        high = np.finfo(np.float32).max
        probs = beam.log_probs(np.array([[-high, high], [high, -high]], dtype=np.float32))
        self.assertTrue(np.isfinite(probs).all())
        self.assertEqual(beam.search(probs)[0][0], bytes([1]))

    def test_fixed_heads_and_output_channels(self):
        lm = beam.CharacterLM(TRAIN)
        arrays = np.zeros((3, 128, 165), dtype=np.float32)
        arrays[:, :, 0] = 100
        arrays[:, [2, 3, 5], 162] = 200
        arrays[:, 6, 163] = 200
        arrays[:, 7, 164] = 200
        arrays.setflags(write=False)
        got = beam.decode(arrays, lm)
        self.assertEqual(set(got), {"greedy", "beam", "beam_lm"} |
                         {f"{arm}-{s}" for s in beam.SEEDS for arm in ("logical", "beam", "beam_lm")})
        self.assertTrue(all(v == [162, 162, 163, 164] for v in got.values()))
        for bad in (arrays[:2], arrays[:, :-1], arrays[:, :, :-1], arrays.astype(np.float64)):
            with self.assertRaises(ValueError):
                beam.decode(bad, lm)
        copied = arrays.copy()
        copied[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            beam.decode(copied, lm)
        copied[0, 0, 0] = 0.
        copied[0, 0, 60] = 1e-26
        self.assertEqual(beam.decode(copied, lm)["logical-1217"][0], 60)


@unittest.skipUnless(beam, "Requires NumPy")
class FitTests(unittest.TestCase):
    def test_character_interpolation_and_reset(self):
        lm = beam.CharacterLM(TRAIN, 4)
        for n in range(5):
            for prefix in itertools.product((1, 2, 3), repeat=n):
                prefix = bytes(prefix)
                got = np.exp(lm.weights(prefix)/.20-3.)
                self.assertAlmostEqual(float(got.sum()), 1.)
                for c in (1, 2, 3):
                    self.assertAlmostEqual(got[c-1], language(prefix, c, 3))
        for rows in ([], [b""], [bytes([1, 0, 2])], [bytes([4])]):
            with self.assertRaises(ValueError):
                beam.CharacterLM(rows, 4)

    def test_only_pinned_integer_rows(self):
        with TemporaryDirectory() as folder, patch.object(beam, "FIT", {512: len(TRAIN)}):
            root = Path(folder)
            labels = np.zeros((len(TRAIN), 128), dtype="<i4")
            for i, row in enumerate(TRAIN):
                labels[i, :len(row)] = list(row)
            sizes = np.asarray(list(map(len, TRAIN)), dtype="<i4")
            np.save(root/"targets_512.npy", labels)
            np.save(root/"lengths_512.npy", sizes)
            hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in root.glob("*.npy")}
            spec = json.dumps(dict(version="hand-lines-fit-v1", n=len(TRAIN), sha256=hashes)).encode()
            (root/"hashes.json").write_bytes(spec)
            with self.assertRaises(ValueError):
                list(beam._training_rows(root))
            with patch.object(beam, "FIT_PIN", sha256(spec).hexdigest()):
                self.assertEqual(list(beam._training_rows(root)), TRAIN)
                (root/"lengths_512.npy").write_bytes(b"wrong")
                with self.assertRaises(ValueError):
                    list(beam._training_rows(root))
