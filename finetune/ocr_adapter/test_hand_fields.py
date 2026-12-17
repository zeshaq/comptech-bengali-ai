"""Temporary synthetic paper and glyph masks only. No stage or raw data required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw, features

import hand_fields as h


class Sources(unittest.TestCase):
    def test_writer_whitelist_and_split_exclusions(self):
        sheets = [i for i in range(2, 600) if i % 5 and i % 10 != 1 and i not in h.bps.SHEETS][:281]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            for bad in (None, 5, 11, 23, 68, 109, 147):
                pool = sheets if bad is None else [bad, *sheets[1:]]
                path.write_bytes(h.encode(dict(writer=str(pool[i % 281])) for i in range(3044)))
                with self.assertRaisesRegex(ValueError, "corrected"):
                    h.writers(path)
                with patch.object(h.bps, "TRAIN_SHA", h.digest(path)):
                    if bad is None:
                        self.assertEqual(h.writers(path), set(sheets))
                    else:
                        with self.assertRaisesRegex(ValueError, "training sheets"):
                            h.writers(path)

    def test_filter_filenames_before_reading_source_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pool in ("train", "validation", "test"):
                for c in range(50, 60):
                    (root / pool / str(c)).mkdir(parents=True)
            for sheet in (2, 5, 11, 23, 68, 109, 147):
                (root / "train/50" / f"img{sheet}_cropped_1.jpg").write_bytes(b"fake")
            allowed = root / "train/50/img2_cropped_1.jpg"
            with patch.object(h, "writers", return_value={2}), patch.object(h, "digest", wraps=h.digest) as reads:
                with self.assertRaisesRegex(ValueError, "changed BPS numeral inventory"):
                    h.inventory(root, root)
                reads.assert_called_once_with(allowed)
                (root / "validation/50/img2_cropped_2.jpg").write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "repeated"):
                    h.inventory(root, root)

    def test_class_mapping_repeats_one_sheet_and_missing_keys(self):
        rows = [dict(ref=text) for text in ("", "কলম ৩", "০১১", "৯")]
        sources = {(2, 59), (2, 50), (3, 58)}
        plan = h.assignments(rows, sources)
        self.assertEqual(plan, {2: (2, (59, 50, 50)), 3: (3, (58,))})
        self.assertEqual(plan, h.assignments(rows, sorted(sources, reverse=True)))
        for missing in sources:
            with self.assertRaisesRegex(ValueError, "insufficient"):
                h.assignments(rows, sources - {missing})
        with self.assertRaisesRegex(ValueError, "insufficient"):
            h.assignments(rows + [dict(ref="০")], sources)
        with self.assertRaises(ValueError):
            h.assignments([dict(ref="0")], sources)
        with patch.object(h.bps, "CH", list(reversed(h.bps.CH))), self.assertRaisesRegex(ValueError, "mapping"):
            h.assignments(rows, sources)


class Placement(unittest.TestCase):
    def test_height_jitter_gap_opacity_and_background(self):
        paper = Image.new("L", (148, 60), 222)
        printed = paper.copy()
        ImageDraw.Draw(printed).rectangle((60, 24, 87, 35), fill=30)
        ink = Image.new("L", (12, 24), 255)
        new, old_box, boxes = h.overlay(paper, printed, [ink, ink], 112, -3)
        self.assertEqual(old_box, (60, 24, 88, 36))
        self.assertEqual(boxes, [[64, 24, 70, 36], [72, 24, 78, 36]])
        expected = paper.copy()
        for box in boxes:
            expected.paste(round((18 * 112 + 222 * 143) / 255), box)
        self.assertIsNone(ImageChops.difference(new, expected).getbbox())
        self.assertEqual(paper.getextrema(), (222, 222))
        with self.assertRaisesRegex(ValueError, "clipped"):
            h.overlay(paper, printed, [ink] * 20, 112, 0)
        for mask in (Image.new("L", (12, 24)), Image.new("L", (2, 2), 255)):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                h.overlay(paper, printed, [mask], 112, 0)

    def test_protect_existing_paths_and_repositories(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / ".git").mkdir()
            for output in (home, home / "new"):
                with self.assertRaisesRegex(ValueError, "private output"):
                    h.prepare(home, home, home, home, output)

    @unittest.skipUnless(features.check("raqm"), "needs RAQM with bundled fonts")
    def test_full_synthetic_stage_and_replay(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            paper, printed, out = home / "paper", home / "fields", home / "new"
            paper.mkdir()
            with (paper / "manifest.jsonl").open("x") as stream:
                for i in range(512):
                    key = f"paper_train_{i}"
                    img = Image.new("L", (530, 90), 240)
                    img.putpixel((i, 0), 80)
                    path = paper / (key + ".png")
                    img.save(path)
                    print(json.dumps(dict(id=key, img=path.name, image_sha256=h.digest(path),
                                          writer="paper_train", ref="", split="negative",
                                          language="none", condition=h.fields.KINDS[i % 4])), file=stream)
            masks = {(w, c): Image.new("L", (c - 42, 18), 255) for w in range(128) for c in range(50, 60)}
            with patch.object(h.fields, "PAPER", h.digest(paper / "manifest.jsonl")):
                control_sha = h.fields.prepare(paper, printed)["manifest"]
                with (patch.object(h, "PRINTED", control_sha),
                      patch.object(h, "inventory", return_value=({}, b"")),
                      patch.object(h, "mask_inventory", return_value=(masks, b""))):
                    result = h.prepare(paper, printed, home, home, out)
                    other = h.prepare(paper, printed, home, home, home / "other")
                    self.assertEqual(result, other)
                    self.assertEqual((result["modified"], result["sheets"], result["glyphs"]), (128, 128, 319))
                    old = list(h.records(printed / "manifest.jsonl"))
                    target = out / "train"
                    self.assertEqual(len(list(target.iterdir())), 513)
                    self.assertEqual(len(list(h.records(out / "provenance.jsonl"))), 128)
                    for a, b in zip(old, h.records(target / "manifest.jsonl"), strict=True):
                        self.assertEqual(h.digest(target / b["img"]), b["image_sha256"])
                        if a["ref"].isdecimal():
                            self.assertEqual({k for k in a if a[k] != b[k]}, {"image_sha256", "writer"})
                        else:
                            self.assertEqual(a, b)
                            self.assertEqual((printed / a["img"]).read_bytes(), (target / b["img"]).read_bytes())
                    (printed / old[0]["img"]).write_bytes(b"corrupt")
                    with self.assertRaisesRegex(ValueError, "replay"):
                        h.controls(paper, printed)


if __name__ == "__main__":
    unittest.main()
