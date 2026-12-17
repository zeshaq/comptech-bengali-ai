"""Synthetic tests only. No source images, training stages or annotations."""
from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bps_training_quality as q


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "requires CPU OpenCV and NumPy")
class Screen(unittest.TestCase):
    def test_diagonals_density_and_outer_bounds(self):
        import numpy as np
        self.assertEqual(q.flags(np.eye(2)), set())  # 8-connected, exactly half
        self.assertIn("fragmented", q.flags([[1, 0, 1], [1, 0, 1]]))
        self.assertIn("dense", q.flags([[1, 0], [1, 1]]))
        m = np.eye(10)
        m[0, 1:3] = 1
        self.assertIn("sparse", q.flags(m))
        m[0, 3] = 1
        self.assertNotIn("sparse", q.flags(m))
        for height, width, rule, expected in [(5, 2, "narrow", False), (6, 2, "narrow", True),
                                              (4, 6, "wide", False), (4, 7, "wide", True)]:
            self.assertEqual(rule in q.flags(np.ones((height, width))), expected)
        with self.assertRaisesRegex(ValueError, "empty mask"):
            q.flags([[0]])

    def test_holes_need_twelve_pixels_and_no_route_outside(self):
        import numpy as np
        m = np.ones((14, 16))
        for x in (1, 6, 11):
            m[4:7, x:x + 4] = 0
        self.assertIn("many_gaps", q.flags(m))
        m[4, 1] = 1
        self.assertNotIn("many_gaps", q.flags(m))
        m[:5, 1] = 0
        self.assertNotIn("many_gaps", q.flags(m))


class Samples(unittest.TestCase):
    def test_repeats_and_image_integrity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "glyph.jpg"
            image.write_bytes(b"synthetic")
            row = dict(img=image.name, image_sha256=q.digest(image), ref="কল ১০০", writer="2")
            (root / "manifest.jsonl").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "corrected BPS"):
                q.training_usage(root)
            with patch.object(q.hand, "writers"):
                use = q.training_usage(root)
                self.assertEqual(use, {(2, 50): Counter({0: 1}), (2, 59): Counter({0: 2})})
                self.assertEqual(q.counts(use, use), dict(keys=2, positions=3, lines=1, sheets=1))
                image.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "composite"):
                    q.training_usage(root)

    def test_sampling_balanced_disjoint_stable_and_bounded(self):
        keys = [(i, c) for i in range(27) for c in range(50, 60)]
        flagged, prior = set(keys[:10]), set(keys[10:20])
        sample = q.controls(keys, flagged, prior)
        self.assertFalse(sample & (flagged | prior))
        self.assertEqual(Counter(c for w, c in sample), {c: 20 for c in range(50, 60)})
        self.assertEqual(sample, q.controls(reversed(keys), flagged, prior))
        self.assertEqual(sha256(json.dumps(sorted(sample)).encode()).hexdigest(),
                         "16b6121113f47d2b02bcb9111e1db2875cafaa9c9f94c57c46391c147ce48b08")
        with self.assertRaisesRegex(ValueError, "insufficient"):
            q.controls(keys[:219], flagged, prior)

    def test_private_replay_counts_union_of_rows(self):
        keys = {(w, 50) for w in range(9)}
        usage = {key: Counter({i: 2}) for i, key in enumerate(sorted(keys))}
        marks = [dict(sheet=w, source_class=c, earlier="extra_ink", category="extra_ink",
                      reason="extra", detachable=True) for w, c in keys]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "review.json"
            path.write_text(json.dumps(dict(decisions=marks)))
            with patch.object(q, "REVIEW", q.digest(path)):
                result = q.reviewed(path, usage, keys - {(0, 50)}, set(), keys)
        self.assertEqual(result["detachable"], dict(keys=9, positions=18, lines=9, sheets=9))
        self.assertEqual(result["previous_only"]["extra_ink"]["positions"], 2)

    def test_review_pin_and_selection(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "decisions.json"
            path.write_text('{"decisions":[]}')
            with self.assertRaisesRegex(ValueError, "frozen"):
                q.reviewed(path, {}, set(), set(), set())
            with patch.object(q, "REVIEW", q.digest(path)), self.assertRaisesRegex(ValueError, "selection"):
                q.reviewed(path, {}, set(), set(), set())


if __name__ == "__main__":
    unittest.main()
