"""Training-independent path seals and numerical rescoring tests with invented IDs."""
from copy import deepcopy
import json
import math
import unittest

import numpy as np

from eval import line_rerank82 as rank

paths = rank.paths


def fixture():
    # Include a blank reading, a repeated ID, a marker and a raw path with the same logical result.
    candidates = [[], [1,1], [164], [137], *([j] for j in range(3,15))]
    row = dict(bucket=512, slot=0, paths=candidates, scores=[-21.-i/8 for i in range(16)],
               logp=[[math.log(.01)]*len(seq) for seq in candidates])
    return row, deepcopy(row["logp"])


class Integrity(unittest.TestCase):
    def test_scoring_sources(self):
        self.assertEqual(len(rank.program()), 3)
        for k,v in paths.TRAIN.items():
            self.assertEqual(rank.digest(paths.seal.CODE/k), v)
        self.assertIs(paths.search.old, paths.old.native)

    def test_movement_and_probability_space(self):
        row, q = fixture()
        q[1] = [math.log(.9), math.log(.8)]
        q[2] = [math.log(.02)]
        entry = rank.decision(row, q)
        self.assertEqual(entry["chosen"], {"original": 0, "blend": 1, "neural": 1})
        self.assertAlmostEqual(entry["scores"]["blend"][1], -21.125+.2*math.log(45.5*40.5), places=13)
        self.assertAlmostEqual(entry["scores"]["neural"][1], -21.125+.2*math.log(90*80), places=13)
        self.assertEqual(entry["scores"]["neural"][0], -21.)
        _, outputs = rank.decode([row], [entry])
        self.assertEqual(json.loads(outputs["original"])["ids"], [])
        self.assertEqual(json.loads(outputs["blend"])["ids"], [1,1])

    def test_equal_ties_stay_and_extremes(self):
        row, q = fixture()
        row["scores"][1] = row["scores"][0]
        self.assertEqual(set(rank.decision(row,q)["chosen"].values()), {0})
        q[2] = [-10000.]
        row["logp"][3] = [-10000.]
        new = rank.decision(row, q)
        self.assertTrue(math.isfinite(new["scores"]["blend"][3]))
        self.assertTrue(new["scores"]["neural"][2] < -1000)
        self.assertEqual(new["chosen"]["blend"], 3)

    def test_path_integrity(self):
        row, q = fixture()
        paths.inspect(row, (512,0))
        self.assertEqual(rank.logical(row["paths"])[2:4], [[137],[137]])
        for key, val in (("paths",[164]), ("paths",[0]), ("paths",[165]), ("logp",[]),
                         ("logp",[math.inf]), ("scores",-0.), ("scores",True)):
            damaged = deepcopy(row)
            damaged[key][3] = val
            with self.assertRaises(ValueError):
                paths.inspect(damaged, (512,0))
        with self.assertRaises(ValueError):
            paths.inspect(row, (512,1))
        with self.assertRaises(ValueError):
            rank.decision(row, q[:-1])
        for bad in ([1.], [True], [-math.inf], [float("nan")], []):
            q[3] = bad
            with self.assertRaises(ValueError):
                rank.decision(row, q)

    def test_reject_changed_entry(self):
        row, q = fixture()
        for change in ({"chosen": {"original": 0}}, {"slot": 1}, {"scores": {}}, {"extra": 1}):
            record = dict(rank.decision(row, q), **change)
            with self.assertRaises(ValueError):
                rank.decode([row], [record])

    def test_bounded_and_full_scan_and_prior_recovery(self):
        lm = paths.old.beam.CharacterLM([bytes([1,2,1,2,3]), bytes([2,3,4])])
        table = paths.search.Prior(lm)
        probs = np.random.default_rng(8201).normal(size=(2, 21, 165))
        probs -= np.log(np.exp(probs).sum(axis=-1, keepdims=True))
        with paths.search.compiled() as (lib, _):
            a = paths.search.search(lib, probs, table, 1)
            b = paths.search.search(lib, probs, table, 4, full_scan=True)
        for x, y in zip(a,b,strict=True):
            self.assertEqual(x.tobytes(), y.tobytes())
        for j, group in enumerate(zip(*a,strict=True)):
            data = paths.packed((512,j), *group, lm)
            reference = paths.old.beam.search(probs[j], lm)
            for seq, score, logp, (wanted, value) in zip(data["paths"], data["scores"], data["logp"],
                                                         reference, strict=True):
                self.assertEqual(bytes(seq), wanted)
                self.assertAlmostEqual(score, value, places=11)
                self.assertAlmostEqual(.20*(math.fsum(logp)+3*len(wanted)),
                    math.fsum(lm.weights(wanted[:i])[x-1] for i,x in enumerate(wanted)), places=12)
