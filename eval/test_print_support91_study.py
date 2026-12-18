"""Private study 91 replay tests with synthetic arrays and no panel data."""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_support91_study as run
    from .print_support91_features_test import observed
else:
    import print_support91_study as run
    from print_support91_features_test import observed


class Stage(unittest.TestCase):
    def setUp(self):
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        self.lab = Path(self.enterContext(TemporaryDirectory()))
        self.run = self.lab/"support91"
        self.run.mkdir()
        (self.lab/"scores").mkdir()
        self.args = SimpleNamespace(stage="fit", lab=self.lab, source=run.program(),
                                    maps="1"*64, arrays="2"*64, reader="3"*64,
                                    models=["4"*64, "5"*64], train="6"*64)
        self.rows = [observed(i, ["৩.00", "৫"], .6 if i%2 else .98) for i in range(42)]
        self.maps = np.zeros((42, 3, 512), dtype=np.float32)
        self.maps[1::2, 0, 40:70] = .5
        profile = {"states": ["7"*64, "8"*64], "reader": {"key": "9"*64}}
        self.collect = self.enterContext(patch.object(run, "collect", return_value=(self.rows, self.maps, profile)))
        self.load = self.enterContext(patch.object(run.panel, "load", return_value=({}, {})))
        self.labels = self.enterContext(patch.object(run.metrics, "labeled", return_value=[0, 1]*21))
        self.enterContext(patch.object(run.metrics, "GROUPS", 2))
        self.enterContext(patch.object(run.metrics, "REFER", 4))
        self.enterContext(patch.object(run, "program", return_value=self.args.source))
        rank = run.risk.rank
        self.enterContext(patch.object(run.risk, "rank", side_effect=lambda *a: rank(*a, budget=4)))

    def freeze(self):
        self.args.heads = run.main(self.args)
        self.assertEqual(self.load.call_count, 1)
        self.assertEqual(self.load.call_args.args[0].name, "fit")
        self.args.stage = "refer"
        self.load.reset_mock()
        self.args.decisions = run.main(self.args)
        self.load.assert_not_called()
        self.args.stage = "score"

    def test_replay(self):
        self.freeze()
        record = run.data.read(self.run/"decisions.lock", self.args.decisions)
        with patch.object(run.metrics, "score", return_value={"ranking": record["ranking"]}):
            key = run.main(self.args)
        values = run.data.read(self.lab/"scores"/"support91.json", key)
        self.assertEqual(values["heads"]["visual"]["issues"], 21)
        self.assertEqual([c.args[0].name for c in self.load.call_args_list], ["fit", "dev"])

    def test_stale(self):
        self.freeze()
        with (self.run/"decisions.jsonl").open("ab") as f:
            f.write(b" ")
        with self.assertRaisesRegex(ValueError, "referral order"):
            run.main(self.args)
        self.assertEqual(self.load.call_count, 1)
        self.assertEqual(self.load.call_args.args[0].name, "fit")

    def test_shift(self):
        self.freeze()
        self.labels.return_value = [1, 0]*21
        with self.assertRaisesRegex(ValueError, "calibration targets"):
            run.main(self.args)
        self.args.models.reverse()
        with self.assertRaisesRegex(ValueError, "Wrong risk"):
            run.main(self.args)

    def test_order(self):
        (self.run/"reader-dev").mkdir()
        with self.assertRaisesRegex(ValueError, "Freeze"):
            run.main(self.args)
        self.load.assert_not_called()

    def test_projections(self):
        rows = deepcopy(self.rows)
        words, positions = run.projections(rows)
        rows[0]["words"][0]["text"] = "3.00"
        changed, same = run.projections(rows)
        self.assertNotEqual(changed, words)
        self.assertEqual(same, positions)
        rows[0]["gaps"][0][2] = .25
        self.assertNotEqual(run.projections(rows)[1], positions)
        self.assertEqual(run.projections(rows)[0], changed)
        self.assertNotEqual(words, sha256(b"").hexdigest())
