"""Synthetic CPU tests for crop inclusion, source coordinates, and masks."""
from pathlib import Path
import unittest

import numpy as np
import grid62_stage as g
from grid_method import segment_v5

REPO = Path.home()/"comptech-document-reader"


@unittest.skipUnless((REPO/".git").exists(), "requires pinned offline Reader")
class TestStage(unittest.TestCase):
    def setUp(self):
        self.image = np.full((300,60,3), 73, np.uint8)
        self.output = {"lines":[dict(box_r=[2,4,21,18])], "angle":0., "dbg":{}}
        self.data = {}

    def freeze(self, active=False, method="v5"):
        with g.grid.reader.pinned(REPO) as engine:
            return g.freeze(engine, segment_v5, self.image, self.output, "a"*32, self.data, active, method)

    def test_mask(self):
        first = self.freeze()
        mask = np.zeros((30,6),np.uint8)
        mask[1,1] = 255
        self.output["rules_mask"] = mask
        last = self.freeze()
        self.assertTrue(last["masked"])
        self.assertEqual(len(self.data),2)
        self.assertEqual(first["crops"][0]["actual"],last["crops"][0]["actual"])

    def test_duplicate(self):
        self.output["lines"].append(dict(box_r=[23,4,42,18]))
        a,b = self.freeze()["crops"]
        self.assertEqual(len(self.data),1)
        self.assertNotEqual(a["version"],b["version"])
        self.assertNotEqual(a["actual"],b["actual"])

    def test_unsupported(self):
        self.output["lines"].extend([dict(box_r=[2,12,5,16]),dict(box_r=[3,3,7,260])])
        marks = self.freeze()["crops"]
        self.assertEqual([c["eligible"] for c in marks],[True,False,False])
        self.assertEqual(len(self.data),1)
        self.assertTrue(marks[2]["id"].startswith("unsupported-"))

    def test_missing_flag(self):
        with self.assertRaisesRegex(ValueError,"declaration"):
            self.freeze(True,"small")

    def test_wrong_polygon(self):
        self.output.update(offline_grid=True)
        self.output["lines"][0]["poly"] = [[0,0]]*4
        with self.assertRaisesRegex(ValueError,"polygon"):
            self.freeze(True,"small")

    def test_wrong_inverse(self):
        self.output.update(offline_grid_method=True,cells=[{}],inverse=[[1,0,1],[0,1,0]])
        with self.assertRaisesRegex(ValueError,"geometry"):
            self.freeze(True,"closed")

    def test_fallback(self):
        a = self.freeze()
        b = self.freeze(False,"closed")
        b["crops"][0]["version"] += "-fresh"
        self.assertEqual(g.unchanged(a),g.unchanged(b))
        b["crops"][0]["id"] = "changed"
        self.assertNotEqual(g.unchanged(a),g.unchanged(b))


if __name__ == "__main__":
    unittest.main()
