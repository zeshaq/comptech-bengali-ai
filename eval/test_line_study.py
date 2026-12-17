from pathlib import Path
import tempfile
import unittest

import line_study as study


class TestStudy(unittest.TestCase):
    def test_marker_path(self):
        row = dict(bucket=32, slot=1, path=[0, 162, 162, 97, 0, 97, 97, 0], malformed=0)
        logical = dict(bucket=32, slot=1, ids=[97, 131, 97])
        self.assertEqual(study.trace(row, logical, 32, 1, "reordered"), 0)
        with self.assertRaises(ValueError):
            study.trace(row, logical, 32, 1, "logical")
        self.assertEqual(study.trace(dict(row, malformed=1), dict(logical, ids=[131, 97, 97]),
                                     32, 1, "logical"), 1)
        with self.assertRaises(ValueError):
            study.trace(dict(row, path=[165]*8), logical, 32, 1, "logical")
        with self.assertRaises(ValueError):
            study.trace(row, logical, 32, 2, "logical")

    def test_empty(self):
        row = dict(bucket=8, slot=0, path=[0, 0], malformed=0)
        for arm in ("logical", "reordered"):
            self.assertEqual(study.trace(row, dict(bucket=8, slot=0, ids=[]), 8, 0, arm), 0)

    def test_sources(self):
        for f, h in [("fit_line", study.TRAINER), ("line_crnn", study.SOURCE), ("order", study.ORDERING),
                     ("read_line", study.LOADER)]:
            self.assertEqual(study.digest(study.CODE/(f+".py")), h)

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"r").mkdir()
            f = root/"r/test"
            f.write_bytes(b"line")
            h = study.digest(f)
            (root/"r.hashes").write_text(h+"  test\n")
            self.assertEqual(study.receipt(root, "r", {"k": "test"}), {"k": h})
            f.write_bytes(b"lines")
            with self.assertRaises(ValueError):
                study.receipt(root, "r", {"k":"test"})

    def test_joint_draws(self):
        runs = {}
        for seed, n in zip(study.SEEDS, [1, 2, 3], strict=True):
            folders = [dict(logical=dict(g_err=5, g_ref=i+4), reordered=dict(g_err=5-n, g_ref=i+4))
                       for i in range(8)]
            runs[seed] = dict(strict=dict(folders=folders))
        stats = study.pooled(runs, "strict")
        delta = -100 * 16 / 60
        self.assertAlmostEqual(stats["delta_pp"]["ger"], delta)
        lo, hi = stats["bootstrap"]["metrics"]["ger"]["paired_95_pp"]
        self.assertTrue(lo < delta < hi)
        self.assertEqual(stats["bootstrap"]["draws"], 8**8)


if __name__ == "__main__":
    unittest.main()
