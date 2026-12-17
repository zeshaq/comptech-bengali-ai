"""Synthetic raster, ordering and isolation checks. No local corpus."""
from collections import defaultdict
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

READY = all(find_spec(name) for name in ("cv2", "numpy", "PIL"))
if READY:
    import cv2
    import numpy as np
    from eval import bong_crops76 as c


@unittest.skipUnless(READY, "Use the image environment")
class Crops(unittest.TestCase):
    def setUp(self):
        self.page = np.random.default_rng(76).integers(0, 256, size=(100,1600,3), dtype=np.uint8)
        self.registry, self.pool, self.added, self.files = {}, defaultdict(dict), [], {}

    def add(self, box):
        return c.add_crop(self.registry, self.pool, self.added, self.files, *c.region(self.page, box))

    def test_exact_region_and_bounds(self):
        raw, bgr = c.region(self.page, [123,14,1555,98])
        np.testing.assert_array_equal(bgr, self.page[14:98,123:1555])
        np.testing.assert_array_equal(c.load_png(raw), bgr)
        for bad in ([0,0,1], [-1,0,2,3], [True,0,2,3], [1,2,3,1], [0,0,1601,12], [0,0,2,101]):
            with self.assertRaises(ValueError):
                c.region(self.page, bad)
        with self.assertRaises(ValueError):
            c.load_png(cv2.imencode(".png", bgr[:,:,1])[1].tobytes())

    def test_two_distinct_color_crops_one_gray_slot(self):
        self.page[:,:500] = (0,0,0)
        self.page[:,500:1000] = (1,0,0)
        one = self.add([0,0,500,100])
        two = self.add([500,0,1000,100])
        self.assertNotEqual(one, two)
        self.assertEqual(self.add([0,0,500,100]), one)
        self.assertEqual(len(self.added), 2)
        self.assertEqual(len(self.pool[512]), 1)
        self.assertEqual(set(self.files), {"stock/crop-00000.png", "stock/crop-00001.png"})
        for item in self.added:
            self.assertEqual(c.digest(self.files["stock/"+item["img"]]), item["image_sha256"])

    def test_slots_repeats_empty_and_overwide(self):
        first = self.add([0,0,650,50])
        self.add([0,1,600,51])
        self.add([0,0,1600,50])
        self.add([0,0,1400,47])
        items = list(self.registry.values())
        self.assertEqual(items[0]["id"], first)
        rows = [dict(routes=dict(v3=dict(crops=[]), v5=dict(crops=items[:3]),
                                 learnt=dict(crops=[*items, items[0].copy(), items[2].copy()])))]
        arrays = c.raster_files(rows, self.pool)
        result = c.counts(rows)
        self.assertEqual(result["v3"]["empty"], 1)
        self.assertEqual(result["v5"]["unsupported"], 1)
        self.assertEqual(result["learnt"], dict(pages=1, crops=6, distinct=4, unsupported=2, empty=0))
        self.assertEqual(rows[0]["routes"]["learnt"]["crops"][4], items[0])
        self.assertIsNone(items[2]["slot"])
        self.assertIsNone(items[2]["bucket"])
        doc = json.loads(arrays["inputs/hashes.json"])
        self.assertEqual([b["width"] for b in doc["buckets"]], [768,1536])
        self.assertEqual(doc["n"], 3)
        for bucket in doc["buckets"]:
            width = bucket["width"]
            payload = arrays[f"inputs/images_{width}.npy"]
            self.assertEqual(c.digest(payload), bucket["sha256"])
            data = np.load(BytesIO(payload), allow_pickle=False)
            self.assertEqual(data.shape, (bucket["n"],48,width))
            self.assertTrue((data[:,:,:8]==255).all() and (data[:,:,-8:]==255).all())
            pins = [c.digest(x) for x in data]
            self.assertEqual(pins, sorted(set(pins)))
            for item in items:
                if item["bucket"] == width:
                    self.assertEqual(pins[item["slot"]], item["raster_sha256"])

    def test_original_prediction_reuse(self):
        png, bgr = c.region(self.page, [0,0,100,90])
        self.registry[c.digest(png)] = dict(id="old", **c.padded(self.pool, bgr))
        self.assertEqual(self.add([0,0,100,90]), "old")
        self.assertFalse(self.added or self.files)
        self.assertEqual(self.add([1,0,100,90]), "crop-00001")

    def test_closed_inventory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/"data"
            path.write_bytes(b"bytes")
            path.chmod(0o600)
            expected = {"data":c.digest(b"bytes")}
            c.inventory(root, expected)
            extra = root/"link"
            extra.symlink_to(path)
            with self.assertRaises(ValueError):
                c.inventory(root, expected)
            extra.unlink()
            path.write_bytes(b"other")
            with self.assertRaises(ValueError):
                c.inventory(root, expected)

    def test_replay_before_replacement(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"bong76").mkdir(mode=0o700)
            with patch.object(c,"build") as build:
                with self.assertRaises(ValueError):
                    c.stage(root)
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
