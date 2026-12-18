"""Verify the fixed-pool comparison with invented prefixes and anonymous logits."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval import line_pool95 as p
from eval.test_line_rerank82 import fixture


class Ranking(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(p.digest(p.seal.CODE/"POOL95.md"), p.PLAN)
        self.assertEqual(len(p.source_pin()), 64)
        self.assertEqual(len(p.path82.SLOTS), 702)

    def test_dedupe_and_order(self):
        row, _ = fixture()
        second = deepcopy(row)
        second["paths"][3] = [161]
        other = deepcopy(row)
        other["paths"][4] = [162]
        new, ranks = p.union([row, second, other, second], (512, 0))
        self.assertEqual(new, [*row["paths"], [161], [162]])
        self.assertEqual(ranks[0], list(range(16)))
        self.assertEqual(ranks[1], ranks[3])
        self.assertEqual((ranks[1][3], ranks[2][4]), (16, 17))
        self.assertIn([], new)
        bad = deepcopy(row)
        bad["paths"][1] = [4]*65
        bad["logp"][1] = [-1.]*65
        with self.assertRaisesRegex(ValueError, "cannot occur"):
            p.union([row, second, other, bad], (512, 0))
        with self.assertRaises(ValueError):
            p.union([row, row, row], (512, 0))

    def test_separate_alignments(self):
        l = np.full((4, 19), -25.)
        l[:, 0] = [-4, -4, -4, -3]
        l[:, 1] = [-2, -2, -2, -10]
        l[:, 2] = [-30, -30, -30, -3]
        l[:, 3] = [-1, -1, -15, -10]
        l[:, 16] = [-1, -1, -1, -10]
        l[:, 17] = [-2, -2, -2, -1]
        l[:, 18] = l[:, 17]
        x = p.choose(l, [0.]*19)
        self.assertEqual(x["choices"], dict(original=0, frame16=0, sequence16=1, frame=17, sequence=16))
        self.assertEqual(x["sequence"][3], -17/3)
        self.assertEqual(x["frame"][0], -3.)
        priors = [0.]*19
        priors[2] = .1
        self.assertEqual(p.choose(l, priors)["choices"]["frame16"], 2)
        for bad in (float("nan"), float("inf"), 1.):
            l[1, 7] = bad
            with self.assertRaises(ValueError):
                p.choose(l, priors)

    def test_shared_probabilities(self):
        arr = np.random.default_rng(95).normal(size=(3, 3, 128, 165)).astype("f")
        out = p.trace(arr)
        self.assertTrue(out.flags.c_contiguous)
        self.assertEqual(out.shape, (3, 4, 128, 165))
        np.testing.assert_allclose(np.exp(out[:, :3]).mean(axis=1), np.exp(out[:, 3]), atol=1e-15, rtol=5e-15)
        np.testing.assert_allclose(np.exp(out).sum(axis=-1), 1., rtol=3e-15)
        np.testing.assert_array_equal(p.path82.mixture.mixture(arr, 1), out[:, 3])
        with self.assertRaises(ValueError):
            p.trace(arr[:, :2])

    def test_native_crosscheck(self):
        import ctc95
        lm = p.old.beam.CharacterLM([bytes([1, 2, 2, 3]), bytes([164, 5, 4])])
        prior = p.search.Prior(lm)
        arr = np.random.default_rng(195).normal(size=(1, 3, 128, 165)).astype("f")
        arr[..., 0] += 5
        traces = p.trace(arr)
        with p.search.compiled() as (lib, _), ctc95.compiled() as (fwd, _):
            results = []
            for full, threads in [(True, 1), (False, 4)]:
                records = []
                for i in (3, 0, 1, 2):
                    ids, sizes, scores = p.search.search(lib, traces[:, i], prior, threads, full_scan=full)
                    records.append(p.path82.packed((512, 0), ids[0], sizes[0], scores[0], lm))
                row = p.rank((512, 0), records, traces[0], lm, lambda x, y: ctc95.likelihood(fwd, x, y, threads))
                results.append(p.encode(row))
                self.assertEqual(row["paths"][:16], records[0]["paths"])
                self.assertEqual(row["ranks"][0], list(range(16)))
                for k in ("frame", "sequence"):
                    winner = row["choices"][k]
                    self.assertTrue(winner == row["choices"][k+"16"] or winner >= 16)
                with self.assertRaisesRegex(ValueError, "smaller"):
                    p.rank((512, 0), records, traces[0], lm, lambda x, y: np.full((4, len(y)), -1e5))
            self.assertEqual(*results)

    def test_staging_and_replay_integrity(self):
        with TemporaryDirectory() as tmp:
            lab = Path(tmp)
            (lab/"scores").mkdir(mode=0o700)
            signature = p.source_pin()
            raw = b"{}\n"
            vote = dict(decisions=sha256(raw).hexdigest())
            with patch.object(p, "generate", return_value=([], raw, vote, dict(threads=4, full_scan=False))):
                with self.assertRaisesRegex(ValueError, "Different analysis"):
                    p.run(lab, "a"*64)
                pin = p.run(lab, signature)
                with self.assertRaisesRegex(ValueError, "new output"):
                    p.run(lab, signature)
            with patch.object(p, "generate", return_value=([], b"changed", vote, {})):
                with self.assertRaisesRegex(ValueError, "Different CTC"):
                    p.run(lab, signature, pin)
            self.assertFalse((lab/"scores/pool95.json").exists())
