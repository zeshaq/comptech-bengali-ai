from collections import Counter
import unittest
from unittest.mock import patch

try:
    import hand_score67 as score
except ModuleNotFoundError as exc:
    if exc.name not in {"regex", "cv2", "numpy", "PIL"}:
        raise
    score = None


@unittest.skipIf(score is None, "Requires CPU evaluation dependencies")
class Paired(unittest.TestCase):
    def test_paired(self):
        base = [Counter(n=2, g_err=i, g_ref=i+1) for i in range(8)]
        after = [Counter(n=2, g_err=0, g_ref=i+1) for i in range(8)]
        same = score.previous.metrics._Bounds()
        change = score.differences(same, dict(folders=base), dict(folders=after))
        self.assertEqual(change["delta_counts"]["g_err"], -28)
        expected = score.pilot.intervals([(a, b, None) for a, b in zip(base, after, strict=True)])
        self.assertEqual(change["bootstrap"], expected)
        after[2]["g_ref"] += 1
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            score.differences(same, dict(folders=base), dict(folders=after))

    def test_keep_slot_and_repeated_character(self):
        rows = [dict(bucket=512, slot=0, raw=dict(test=[1, 1, 2])),
                dict(bucket=768, slot=0, raw=dict(test=[]))]
        with patch.object(score.obs, "SLOTS", ((512, 0), (768, 0))):
            self.assertEqual(score.decode(rows, "test", "অআ"), {(512, 0): "অঅআ", (768, 0): ""})
            with self.assertRaises(ValueError):
                score.decode(rows[::-1], "test", "অআ")
            with self.assertRaises(ValueError):
                score.decode(rows[:-1], "test", "অআ")
