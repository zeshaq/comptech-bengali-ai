"""Invented rectangles only. No lab, references, model or recognizer required."""
from collections import defaultdict
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import hand_common102 as m

p = m.prior


def image():
    return np.random.default_rng(102).integers(0, 255, (116, 1600), dtype=np.uint8)


def rectangles():
    # Smaller padded width, blocked larger width, equal box, repeated request, same width.
    a = [[3, 5, 661, 53], [8, 57, 481, 105], [20, 45, 1160, 93]]
    b = [[9, 1, 399, 52], [8, 57, 621, 105], a[2]]
    # Guard 1 and Base 4 share one original slot and the same requested mask.
    return a+[b[0], [5, 10, 72, 31]], b+[[4, 5, 402, 58], [1, 12, 70, 36]]


@contextmanager
def fixture(gray, a, b):
    """Build a minimal authenticatable 98 package entirely from invented pixels."""
    with TemporaryDirectory() as tmp:
        lab = Path(tmp)
        folder = lab/"guard98"
        folder.mkdir(mode=0o700)
        uid = m.digest(b"synthetic")
        pool = defaultdict(dict)
        records = [dict(id=uid, routes=p.routes(pool, gray, a, b))]
        base = p.baseline(records)
        original = defaultdict(dict)
        for crop in base[0]["routes"]["learnt"]["crops"]:
            w, h = crop["bucket"], crop["raster_sha256"]
            original[w][h] = pool[w][h]
        _, pin = m.old.seal_inputs(base, original)
        old = dict(recipe=m.old.recipe(), pages=1, occurrences=len(a), unique=len(a), detector=p.DETECTOR,
                   inputs=pin, runtime=p.layout.RUNTIME, links=m.digest(m.packed(base)+b"\n"))
        with patch.multiple(p, PAGES=1, ROWS=len(a), INPUTS=pin, CROPS=m.digest(m.packed(old)+b"\n")):
            p.export(folder, records, pool, old)
            inputs = m.digest((folder/"inputs/hashes.json").read_bytes())
            links = m.digest((folder/"links.json").read_bytes())
            index = p.bridge.slots(folder/"inputs", inputs)
            proof = p.validate(records, index, old["links"])
            info = dict(p.recipe(), inputs=inputs, links=links, archive=old, fallbacks=0, residuals=m.digest(b"fake"),
                        states=[m.digest(bytes([i])) for i in range(3)], **proof)
            archive = m.save(folder/"crops.json", m.packed(info)+b"\n")
            sizes = {w:len(pool[w]) for w in sorted(pool) if pool[w]}
            with patch.multiple(m, SIZES=sizes, ARCHIVE=archive, INPUTS=inputs, LINKS=links), \
                    patch.object(m.old, "source", side_effect=lambda root: iter([(uid, gray)])):
                yield lab, records[0]["routes"]


def oracle(gray, a, b):
    # Work in page coordinates and reuse the exact original 74 resize and
    # placement, independently of the intervention's local-coordinate mask.
    y, x = np.indices(gray.shape)
    keep = np.ones(gray.shape, bool)
    for left, top, right, bottom in (a, b):
        keep &= (x >= left) & (x < right) & (y >= top) & (y < bottom)
    shared = np.where(keep, gray, np.uint8(255))
    pool = defaultdict(dict)
    for c in m.old.layout(pool, shared, [a, b])["crops"]:
        yield pool[c["bucket"]][c["raster_sha256"]]


class Common(unittest.TestCase):
    def test_study_pins(self):
        self.assertEqual(list(m.SIZES.items()), [(512, 407), (768, 836), (1024, 162), (1280, 4)])
        self.assertEqual(sum(m.SIZES.values()), 1409)
        self.assertEqual(m.recipe()["links"], m.LINKS)
        self.assertEqual(m.VERSION, "hand-common102-blind-v1")

    def test_every_slot_and_replay(self):
        gray = image()
        with fixture(gray, *rectangles()) as (lab, routes):
            pin = m.build(lab)
            self.assertEqual(m.old.source.call_count, 2)
            dest = lab/"common102"
            self.assertEqual({x.name for x in dest.iterdir()}, {"crops.json", "inputs"})
            self.assertTrue(all(x.stat().st_mode & 0o077 == 0 for x in (dest, *dest.rglob("*"))))
            (dest/"emissions").mkdir()
            doc = m.verify(lab, pin)
            self.assertEqual(m.old.source.call_count, 2)
            new = m.inventory(dest/"inputs", doc["inputs"], m.VERSION)
            before = m.inventory(lab/"guard98/inputs", m.INPUTS, m.old.VERSION)
            expected = {(w, i):row.tobytes() for w, rows in before.items() for i, row in enumerate(rows)}
            for a, b in zip(routes["base"]["crops"], routes["guard"]["crops"], strict=True):
                wanted = oracle(gray, a["box_r"], b["box_r"])
                for crop, raw in zip((a, b), wanted, strict=True):
                    expected[crop["bucket"], crop["slot"]] = raw
            self.assertEqual({(w, i):row.tobytes() for w, rows in new.items() for i, row in enumerate(rows)}, expected)
            for w in new:
                file = dest/f"inputs/images_{w}.npy"
                self.assertEqual(np.lib.format.read_magic(BytesIO(file.read_bytes())), (1, 0))
            stats = doc["counts"]
            self.assertEqual((stats["pairs"], stats["equal_boxes"], stats["unused_slots"]), (5, 2, 1))
            self.assertEqual(stats["changed_slots"], 5)
            for arm in m.ARMS:
                side = stats[arm]
                self.assertEqual((side["masked"], side["source_changed"], side["raster_changed"]), (3, 3, 3))
                self.assertEqual(side["masked_pixels"], side["changed_pixels"])
                self.assertEqual(side["source_pixels"]-side["masked_pixels"], stats["common_pixels"])
            self.assertEqual(m.build(lab, replay=pin), pin)
            with self.assertRaisesRegex(ValueError, "fresh"):
                m.build(lab)
            with self.assertRaises(ValueError):
                m.verify(lab, m.digest(b"stale"))

    def test_masked_duplicates_are_not_coalesced(self):
        gray = np.full((50, 200), 255, np.uint8)
        gray[4, 12], gray[4, 129] = 5, 8
        with fixture(gray, [[10, 0, 110, 48]], [[30, 0, 130, 48]]) as (lab, _):
            doc = m.verify(lab, m.build(lab))
            rows = m.inventory(lab/"common102/inputs", doc["inputs"], m.VERSION)
            self.assertEqual(rows[512].shape, (2, 48, 512))
            self.assertTrue((rows[512] == 255).all())
            self.assertEqual(doc["counts"]["common_pixels"], 80*48)
            self.assertEqual(doc["counts"]["changed_slots"], 2)
            for arm in m.ARMS:
                self.assertEqual(doc["counts"][arm]["changed_pixels"], 1)
                self.assertEqual(doc["counts"][arm]["masked_pixels"], 20*48)

    def test_white_margins_need_no_pixel_changes(self):
        gray = np.full((50, 200), 255, np.uint8)
        gray[15:18, 50:64] = 72
        with fixture(gray, [[10, 0, 110, 48]], [[30, 0, 130, 48]]) as (lab, _):
            doc = m.verify(lab, m.build(lab))
            self.assertEqual(doc["counts"]["changed_slots"], 0)
            for arm in m.ARMS:
                side = doc["counts"][arm]
                self.assertEqual((side["masked"], side["source_changed"], side["raster_changed"]), (1, 0, 0))
            self.assertEqual((lab/"guard98/inputs/images_512.npy").read_bytes(),
                             (lab/"common102/inputs/images_512.npy").read_bytes())

    def test_conflict_or_disjoint_never_publishes(self):
        a = [0, 0, 200, 48]
        for boxes, b, why in (([a, [11, 0, 201, 48]], [[10, 0, 190, 48], a], "Conflicting"),
                              ([a], [[200, 0, 400, 48]], "intersection")):
            with fixture(image(), boxes, b) as (lab, _):
                with self.assertRaisesRegex(ValueError, why):
                    m.build(lab)
                self.assertFalse((lab/"common102").exists())

    def test_restore_precedes_intervention(self):
        gray = image()
        with fixture(gray, *rectangles()) as (lab, _), patch.object(m, "intervene") as intervention:
            gray[1, 10] ^= 1  # Guard-only source pixel
            with self.assertRaisesRegex(ValueError, "original pixels"):
                m.build(lab)
            gray[1, 10] ^= 1
            real = m.render

            def moved(raw, crop):
                row = real(raw, crop)
                row[0, 9] ^= 1
                return row

            with patch.object(m, "render", moved), self.assertRaisesRegex(ValueError, "original raster"):
                m.build(lab)
            intervention.assert_not_called()
            self.assertFalse((lab/"common102").exists())

    def test_private_integrity_and_unused_slots(self):
        with fixture(image(), *rectangles()) as (lab, routes):
            pin = m.build(lab)
            doc = m.verify(lab, pin)
            folder = lab/"common102/inputs"
            extra = folder/"links.json"
            extra.write_bytes(b"provenance")
            with self.assertRaisesRegex(ValueError, "Unexpected blind"):
                m.verify(lab, pin)
            extra.unlink()
            records, original = m.archive(lab)
            rows = m.inventory(folder, doc["inputs"], m.VERSION)
            unused = routes["learned"]["crops"][1]
            rows[unused["bucket"]][unused["slot"], 7, 8] ^= 1
            with self.assertRaisesRegex(ValueError, "unused"):
                m.counts(records, original, rows, doc["counts"])
            links = lab/"guard98/links.json"
            with links.open("ab") as f:
                f.write(b" ")
            with self.assertRaises(ValueError):
                m.verify(lab, pin)
            with self.assertRaises(ValueError):
                m.build(lab, replay=pin)


if __name__ == "__main__":
    unittest.main()
