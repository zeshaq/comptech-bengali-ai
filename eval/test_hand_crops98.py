"""Study 98 synthetic rectangles, mock shifts and private layout fixtures only."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import hand_crops98 as m


def boxes(widths):
    return [[20, j*8+3, 20+w, j*8+51] for j, w in enumerate(widths)]


def fixture(a, b):
    image = np.random.default_rng(98).integers(0, 256, (140, 1700), dtype=np.uint8)
    pool = defaultdict(dict)
    records = [dict(id=m.digest(b"invented"), routes=m.routes(pool, image, a, b))]
    prior = m.baseline(records)
    first = defaultdict(dict)
    for c in prior[0]["routes"]["learnt"]["crops"]:
        if c["bucket"]:
            w, key = c["bucket"], c["raster_sha256"]
            first[w][key] = pool[w][key]
    files, pin = m.old.seal_inputs(prior, first)
    m.old.seal_inputs(records, pool)
    index = {(w, i): k for w, values in pool.items() for i, k in enumerate(sorted(values))}
    return records, pool, prior, files, pin, index


def link_pin(prior):
    return m.digest(m.packed(prior)+b"\n")


class Geometry(unittest.TestCase):
    def test_pins_and_width_rule(self):
        self.assertEqual(m.recipe()["plan"], m.PLAN)
        for x in (None, *m.layout.BUCKETS):
            for y in (None, *m.layout.BUCKETS):
                choice = "base" if y is None or x is not None and x < y else "learned"
                self.assertEqual(m.guard.choose(x, y), choice)

    def test_all_occurrences_and_caps(self):
        a = boxes((500, 490, 550, 1550, 1500, 1550))
        b = boxes((488, 500, 570, 1505, 1530, 1560))
        a.append(a[0])
        b.append(b[0])
        records, _, prior, _, _, index = fixture(a, b)
        with patch.multiple(m, PAGES=1, ROWS=7):
            proof = m.validate(records, index, link_pin(prior))
        self.assertEqual(proof["counts"]["base"], dict(uses=7, unsupported=2, distinct=4))
        self.assertEqual(proof["counts"]["guard"], dict(uses=7, unsupported=1, distinct=5))
        self.assertEqual(proof["decisions"]["choices"], {"base": 3, "learned": 4})
        routes = records[0]["routes"]
        chosen = routes["guard"]["crops"]
        self.assertEqual([c["box_r"] for c in chosen], [b[0], a[1], b[2], b[3], a[4], a[5], b[6]])
        self.assertEqual(chosen[0]["slot"], chosen[-1]["slot"])
        self.assertNotEqual(chosen[0]["ordinal"], chosen[-1]["ordinal"])
        self.assertIsNone(chosen[5]["slot"])
        self.assertIsNone(chosen[5]["raster_sha256"])
        self.assertTrue(all(c["pixel_sha256"] for c in chosen))
        for width in m.layout.BUCKETS:
            ceiling = proof["decisions"]["compared_to_base"]["guard"][str(width)]
            self.assertEqual(ceiling["lost"], 0)

    def test_wrong_choice_box_ordinal_pixel_or_slot(self):
        records, _, prior, _, _, index = fixture(boxes((520, 300)), boxes((500, 540)))
        pin = link_pin(prior)
        with patch.multiple(m, PAGES=1, ROWS=2):
            m.validate(records, index, pin)
            for route, change in (("base", dict(pixel_sha256=m.digest(b"changed"))),
                                  ("base", dict(ordinal=True)), ("learned", dict(natural=499)),
                                  ("guard", dict(slot=999)), ("guard", dict(unsupported=True)),
                                  ("base", dict(box_r=[-3, 1, 5, 8]))):
                wrong = deepcopy(records)
                wrong[0]["routes"][route]["crops"][0].update(change)
                with self.assertRaises(ValueError):
                    m.validate(wrong, index, pin)
            wrong = deepcopy(records)
            routes = wrong[0]["routes"]
            routes["guard"]["crops"][0] = routes["base"]["crops"][0]
            with self.assertRaisesRegex(ValueError, "Guard"):
                m.validate(wrong, index, pin)
            with self.assertRaises(ValueError):
                m.validate(records, {**index, (768, 99): m.digest(b"extra")}, pin)

    def test_single_batch_and_fallback(self):
        gray = np.arange(80*100, dtype=np.uint8).reshape(80, 100)
        source = [[4, 6, 5, 54], [0, 1, 100, 78]]
        shifts = np.array([[.5, 0., -.5, 0.], [-.5, -.25, .5, .25]], dtype=np.float64)
        calls = []

        class Fake:
            @staticmethod
            def predict(models, strips):
                calls.append((models, np.stack(strips).shape))
                return shifts

            @staticmethod
            def adjust(rectangles, delta, width, height):
                rows = [m.margins.correct(box, d, width, height)
                        for box, d in zip(rectangles, delta, strict=True)]
                return [box for box, _ in rows], sum(flag for _, flag in rows)

        out, n, h = m.correct(gray, source, Fake, [1, 2, 3])
        self.assertEqual(calls, [([1, 2, 3], (2, 4, 48, 128))])
        self.assertEqual((out, n, h), ([source[0], [0, 0, 100, 80]], 1, m.digest(shifts.tobytes())))
        m.correct(gray, [], Fake, [1, 2, 3])
        self.assertEqual(len(calls), 1)
        shifts[0, 2] = .501
        with self.assertRaises(ValueError):
            m.correct(gray, source, Fake, [1, 2, 3])


class Storage(unittest.TestCase):
    def test_archive_and_torch_free_verify(self):
        records, pool, prior, files, inputs, index = fixture(boxes((515, 488)), boxes((475, 520)))
        with TemporaryDirectory() as tmp:
            lab = Path(tmp)
            legacy, detector, out = lab/"page74", lab/"detector74", lab/"guard98"
            for path in (legacy, legacy/"inputs", detector, out):
                path.mkdir(mode=0o700)
            for name, raw in files.items():
                m.save(legacy/"inputs"/name, raw)
            previous = dict(recipe=m.old.recipe(), predictions=[dict(id=prior[0]["id"], boxes=boxes((515, 488)))])
            proposal = m.save(detector/"predictions.json", m.packed(previous)+b"\n")
            links = m.save(legacy/"links.json", m.packed(prior)+b"\n")
            original = dict(pages=1, occurrences=2, unique=2, links=links, inputs=inputs, detector=proposal,
                            recipe=m.old.recipe(), runtime=m.layout.RUNTIME)
            previous_pin = m.save(legacy/"crops.json", m.packed(original)+b"\n")
            with patch.multiple(m, CROPS=previous_pin, DETECTOR=proposal, INPUTS=inputs, PAGES=1, ROWS=2):
                self.assertEqual(m.history(lab), (original, prior))
                m.export(out, records, pool, original)
                proof = m.validate(records, index, links)
                blind = m.digest((out/"inputs/hashes.json").read_bytes())
                doc = dict(m.recipe(), archive=original, links=m.digest((out/"links.json").read_bytes()),
                           inputs=blind, states=[m.digest(bytes([i])) for i in range(3)],
                           fallbacks=0, residuals=m.digest(b"offsets"), **proof)
                pin = m.save(out/"crops.json", m.packed(doc)+b"\n")
                for later in ("emissions", "emissions.lock", "native", "python", "decode.lock"):
                    (out/later).write_bytes(b"unrelated")
                self.assertEqual(m.verify(lab, pin), (records, doc))
                with self.assertRaises(ValueError):
                    m.verify(lab, m.digest(b"wrong"))
                with self.assertRaises(ValueError):
                    m.stage(lab)
                corrupt = next((out/"inputs").glob("*.npy"))
                with corrupt.open("ab") as f:
                    f.write(b"x")
                with self.assertRaises(ValueError):
                    m.verify(lab, pin)

    def test_damaged_original_before_publication(self):
        records, pool, _, _, pin, _ = fixture(boxes((440,)), boxes((380,)))
        with patch.object(m, "INPUTS", pin), TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "baseline"):
                m.export(folder, records, pool, dict(links=m.digest(b"stale")))
            self.assertFalse(list(folder.iterdir()))


if __name__ == "__main__":
    unittest.main()
