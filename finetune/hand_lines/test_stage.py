"""Generated stand-ins exercise array boundaries without opening any training material."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import stage as s


class StageTests(unittest.TestCase):
    def test_pixels_left_margin_and_natural_width(self):
        image = Image.new("L", (500, 48), 42)
        canvas = s.raster(image)
        self.assertEqual(canvas.shape, (48, 768))
        self.assertEqual(canvas.dtype, np.uint8)
        self.assertTrue(np.all(canvas[:, :8] == 255))
        self.assertTrue(np.all(canvas[:, 8:508] == 42))
        self.assertTrue(np.all(canvas[:, 508:] == 255))

    def test_codepoint_ids_and_ctc_guard(self):
        ids = {"ক":1, "০":2}
        y = s.target("০০ক", ids, 512)
        self.assertEqual(y.dtype.str, "<i4")
        self.assertEqual(y.shape, (128,))
        self.assertEqual(list(y[:4]), [2, 2, 1, 0])
        for text in ("", "ঘ", "ক"*65, "ক০"*65):
            with self.assertRaises(ValueError):
                s.target(text, ids, 512)

    def test_training_and_blind_separation_and_replay(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            source, dest = parent / "source", parent / "stage"
            source.mkdir()
            rows = []
            for i, label in enumerate(("abc", "aac", "b", "unseen")):
                path = source / f"{i}.jpg"
                Image.new("RGB", (80, 48), (20*i,)*3).save(path)
                rows.append(dict(img=path.name, ref=label, image_sha256=s.digest(path)))
            split = dict(fit=[0, 1, 2], blind=[3], strict=[3])
            vocab = s.inv.vocabulary(rows, split["fit"])
            self.enterContext(patch.object(s.inv, "source", return_value=(rows, split, vocab)))
            self.enterContext(patch.object(s, "COUNTS", {"fit": {512:3}, "blind": {512:1}}))
            summary = s.prepare(source, dest)
            self.assertEqual(summary, s.prepare(source, dest, True))
            self.assertEqual(json.loads((dest / "vocabulary.json").read_bytes())["characters"], "abc")
            for name, expected in (("fit", {"lengths_512.npy", "targets_512.npy", "images_512.npy"}),
                                   ("blind", {"images_512.npy"})):
                folder = dest / name
                self.assertEqual({p.name for p in folder.iterdir()}, expected | {"hashes.json"})
                pins = json.loads((folder / "hashes.json").read_bytes())
                self.assertEqual(pins["sha256"], {k:s.digest(folder/k) for k in expected})
            index = [json.loads(line) for line in (dest / "index.jsonl").read_bytes().splitlines()]
            self.assertEqual(index[-1], dict(bucket=512, index=3, slot=0, split="blind", strict=True))
            target = dest / "fit" / "targets_512.npy"
            array = np.load(target, mmap_mode="r+", allow_pickle=False)
            self.assertEqual(list(array[index[1]["slot"], :3]), [1, 1, 3])
            with self.assertRaises(ValueError):
                s.prepare(source, dest)
            array[0, 0] = 7
            array.flush()
            with self.assertRaisesRegex(ValueError, "replay"):
                s.prepare(source, dest, True)


if __name__ == "__main__":
    unittest.main()
