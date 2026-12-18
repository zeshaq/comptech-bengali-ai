"""Invented blind fields only. No panels, weights, transcripts or references."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import reader_amount94 as m
else:
    import reader_amount94 as m

with patch.object(sys, "path", [str(Path(m.__file__).resolve().parents[1]/"finetune/printed_words"), *sys.path]):
    import read_amounts86 as old

REPO = Path.home()/"comptech-document-reader"


def put(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return sha256(data).hexdigest()


def save(data, image, **kwargs):
    buf = BytesIO()
    image.save(buf, format="PNG", **kwargs)
    raw = buf.getvalue()
    name = sha256(raw).hexdigest()
    put(data/(name+".png"), raw)
    return dict(id=name, img=name+".png", image_sha256=name, width=512, height=80)


class Views(unittest.TestCase):
    def test_geometry_matches_original_field(self):
        x = np.full((80, 512), 240, dtype=np.uint8)
        for n in range(24):
            if n:
                x[n:54, 15*n:15*n+4] = 31
            expected = old.field(x).regions([])
            self.assertEqual(m.field_boxes(old.ink, x), expected)
            self.assertEqual(expected, [[15, 1, 15*n+4, 54]] if n else [])

    def test_raw_crop_padding_and_boundary(self):
        x = np.arange(24*60, dtype=np.uint8).reshape(24, 60)
        amount = Mock(ALPHABET="০5−.", MAX_GLYPHS=24)
        amount.read.return_value = ("−০.5", None)
        for padding, box in [(0, [1, 4, 56, 23]), (2, [0, 2, 58, 24])]:
            out = m.view(x, [[1, 4, 56, 23]], padding, amount)
            self.assertEqual(out, dict(box=box, token="−০.5", reason=None))
            w, h, pixels, check = amount.read.call_args.args
            a, b, c, d = box
            self.assertEqual((w, h), (c-a, d-b))
            self.assertEqual(pixels, x[b:d, a:c].tobytes())
            self.assertIsNone(check())
        self.assertEqual(m.view(x, [[4, 0, 60, 18]], 2, amount)["box"], [2, 0, 60, 20])

    def test_blank_and_limits(self):
        x = np.zeros((80, 512), dtype=np.uint8)
        amount = Mock()
        amount.read.return_value = (None, "low_contrast")
        self.assertEqual(m.view(x, [], 0, amount), dict(box=[], token=None, reason="no_region"))
        self.assertEqual(m.view(x, [[0, 0, 512, 64]], 2, amount),
                         dict(box=[0, 0, 512, 66], token=None, reason="over_limit"))
        for w, h in ((1025, 8), (10, 129), (512, 65)):
            sample = np.zeros((h, w), dtype=np.uint8)
            self.assertEqual(m.view(sample, [[0, 0, w, h]], 0, amount)["reason"], "over_limit")
        amount.read.assert_not_called()
        self.assertEqual(m.view(x, [[0, 0, 512, 64]], 0, amount)["reason"], "low_contrast")
        amount.read.assert_called_once()

    def test_every_reader_refusal_and_no_invented_token(self):
        x = np.zeros((8, 35), dtype=np.uint8)
        amount = Mock(ALPHABET="012", MAX_GLYPHS=24)
        for reason in ("low_contrast", "unavailable", "segmentation", "geometry", "ambiguous"):
            amount.read.return_value = (None, reason)
            self.assertEqual(m.view(x, [[0, 0, 35, 8]], 0, amount),
                             dict(box=[0, 0, 35, 8], token=None, reason=reason))
        for value in (("", None), ("O", None), ("1"*25, None), (None, "other"), (None, None), ("1", "ambiguous")):
            amount.read.return_value = value
            with self.assertRaises(ValueError):
                m.view(x, [[0, 0, 35, 8]], 0, amount)


class Inventory(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root/"inputs"
        self.data.mkdir(mode=0o700)
        self.path = self.data/"manifest.jsonl"
        self.items = sorted((save(self.data, Image.new("L", m.SIZE, j)) for j in (220, 225)), key=lambda x: x["id"])
        self.raw = b"".join(map(m.encode, self.items))
        self.pin = put(self.path, self.raw)

    def test_strict_count_pin_order_shape_identity(self):
        self.assertEqual(m.COUNT, 8064)
        with self.assertRaises(ValueError):
            m.manifest(self.data, self.pin)
        self.enterContext(patch.object(m, "COUNT", 2))
        self.assertEqual(m.manifest(self.data, self.pin), self.items)
        with self.assertRaises(ValueError):
            m.manifest(self.data, "0"*64)
        a, b = self.items
        for first in (b, dict(a, field="amount"), dict(a, width=512.0), dict(a, height=79),
                      dict(a, id="a"*63), dict(a, image_sha256=b["id"]), dict(a, img="../x.png")):
            pin = put(self.path, m.encode(first)+m.encode(b))
            with self.assertRaises(ValueError):
                m.manifest(self.data, pin)
        for raw in (m.encode(b)+m.encode(a), self.raw.replace(b'"height":', b'"height":80,"height":', 1)):
            pin = put(self.path, raw)
            with self.assertRaises(ValueError):
                m.manifest(self.data, pin)

    def test_unexpected_files_and_links(self):
        self.enterContext(patch.object(m, "COUNT", 2))
        extra = self.data/"extra"
        put(extra, b"")
        with self.assertRaises(ValueError):
            m.manifest(self.data, self.pin)
        extra.unlink()
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            m.manifest(self.data, self.pin)
        target = self.root/"copy"
        self.path.rename(target)
        target.chmod(0o600)
        self.path.symlink_to(target)
        with self.assertRaises(ValueError):
            m.manifest(self.data, self.pin)
        item = self.items[0]
        image = self.data/item["img"]
        image.rename(self.root/item["img"])
        image.symlink_to(self.root/item["img"])
        with self.assertRaises(ValueError):
            m.image_bytes(self.data, item)

    def test_image_pixels_are_bound_and_opaque(self):
        first = self.items[0]
        put(self.data/first["img"], b"changed")
        with self.assertRaises(ValueError):
            m.image_bytes(self.data, first)
        for image, options in ((Image.new("RGB", m.SIZE), {}), (Image.new("L", (50, 80)), {}),
                               (Image.new("L", m.SIZE), {"transparency": 0}),
                               (Image.new("L", m.SIZE), {"save_all": True, "append_images":[Image.new("L", m.SIZE, 255)]})):
            item = save(self.data, image, **options)
            with self.assertRaises(ValueError):
                m.observe(self.data, item, old.ink, None)

    def test_fresh_private_output(self):
        m.fresh(self.root/"ok", self.data)
        for path in (self.root, self.data, self.data/"bad"):
            with self.assertRaises(ValueError):
                m.fresh(path, self.data)
        repo = self.root/"repo"
        repo.mkdir(mode=0o700)
        (repo/".git").touch()
        with self.assertRaises(ValueError):
            m.fresh(repo/"bad", self.data)
        exposed = self.root/"public"
        exposed.mkdir()
        exposed.chmod(0o755)
        with self.assertRaises(ValueError):
            m.fresh(exposed/"bad", self.data)


@unittest.skipUnless((REPO/".git").exists(), "Needs local Reader Git objects")
class Replay(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root/"inputs"
        self.data.mkdir(mode=0o700)
        self.path = self.data/"manifest.jsonl"

    def test_pinned_imports(self):
        blobs = m.sources(REPO)
        with patch.dict(sys.modules, {"reader": None, "reader.amount_shapes": None, "ink": None}):
            ink, amount = m.modules(blobs)
            self.assertIsNotNone(ink.Line)
            self.assertEqual(amount.MAX_GLYPHS, 24)
            self.assertEqual(len(amount.shapes.FONTS), 8)
            self.assertFalse(any(k.startswith("_glyph94_") for k in sys.modules))
        for name in (m.INK, "reader/digit_shapes.py", "reader/amount_shapes.py"):
            with self.assertRaises(ValueError):
                m.modules({**blobs, name:b"raise RuntimeError('do not execute')"})
        with patch.object(m.subprocess, "check_output", return_value=b"not reviewed"):
            with self.assertRaises(ValueError):
                m.sources(REPO)
        with self.assertRaises(PermissionError):
            m.offline("socket.connect", ())

    def test_fail_if_bytes_changed_after_observation(self):
        item = save(self.data, Image.new("L", m.SIZE, 250))
        pin = put(self.path, m.encode(item))
        self.enterContext(patch.object(m, "COUNT", 1))
        original = m.collect

        def tamper(*args):
            result = original(*args)
            put(self.data/item["img"], b"altered")
            return result

        out = self.root/"private"
        with patch.object(m, "collect", tamper), self.assertRaisesRegex(ValueError, "Changed image bytes"):
            m.run(self.data, pin, REPO, out)
        self.assertFalse(out.exists())

    def test_identical_worker_outputs_and_study86_geometry(self):
        _, amount = m.modules(m.sources(REPO))
        if m.fonts(amount.shapes) != amount.shapes.FONTS:
            self.skipTest("Needs the exact eight Reader fonts")
        font = ImageFont.truetype(str(amount.shapes.FONT_ROOT/"NotoSans-Regular.ttf"), 32,
                                  layout_engine=ImageFont.Layout.BASIC)
        image = Image.new("L", m.SIZE, 240)
        ImageDraw.Draw(image).text((15, 5), "004.75", fill=10, font=font)
        numeric = save(self.data, image)
        blank = save(self.data, Image.new("L", m.SIZE, 233))
        items = [numeric, blank]
        for n in range(62):
            image = Image.new("L", m.SIZE, 235)
            draw = ImageDraw.Draw(image)
            draw.rectangle((20+n, 16, 86+n, 44), fill=148)
            draw.rectangle((198, 9, 223, 31), fill=152)
            items.append(save(self.data, image))
        items.sort(key=lambda item: item["id"])
        pin = put(self.path, b"".join(map(m.encode, items)))
        self.enterContext(patch.object(m, "COUNT", len(items)))
        self.enterContext(patch.object(old, "COUNT", len(items)))
        _, _, expected = old.collect(self.data, items,
                            lambda lines: [[dict(box=b) for b in line.regions([])] for line in lines],
                            lambda: None)
        raw = []
        for workers in (1, 4):
            out = self.root/str(workers)
            doc = m.run(self.data, pin, REPO, out, workers)
            raw.append((out/"observations.jsonl").read_bytes())
            self.assertEqual({p.name for p in out.iterdir()}, {"observations.jsonl", "summary.json"})
            self.assertTrue(all(not path.stat().st_mode & 0o077 for path in [out, *out.iterdir()]))
            self.assertEqual((out/"summary.json").read_bytes(), m.encode(doc))
            self.assertEqual(doc["observations"], sha256(raw[-1]).hexdigest())
            self.assertEqual(doc["geometry"], expected)
            self.assertEqual(doc["inputs"], pin)
            self.assertEqual(doc["fonts"], doc["font_pins"])
            self.assertEqual(doc["runtime"], m.runtime())
            self.assertEqual(doc["scripts"], {**m.PINS, m.SCRIPT:sha256(Path(m.__file__).read_bytes()).hexdigest()})
            self.assertEqual((doc["n"], doc["regions"], doc["workers"]), (64, 63, workers))
            self.assertGreater(doc["timing"]["observe_seconds"], 0)
            self.assertGreater(doc["timing"]["worker_cpu_seconds"], 0)
            rows = [json.loads(line) for line in raw[-1].splitlines()]
            self.assertEqual([r["id"] for r in rows], [it["id"] for it in items])
            self.assertTrue(all(r.keys() == {"id","boxes","tight","pad"} for r in rows))
            for key in ("tight", "pad"):
                counts = doc["counts"][key]
                self.assertEqual(counts.keys(), {"token", *m.REASONS})
                self.assertEqual((sum(counts.values()), counts["token"], counts["no_region"], counts["low_contrast"]),
                                 (64, 1, 1, 62))
                num = rows[items.index(numeric)][key]
                self.assertEqual(num["token"], "004.75")
                self.assertIsNone(num["reason"])
                self.assertEqual(rows[items.index(blank)][key], dict(box=[], token=None, reason="no_region"))
        self.assertEqual(raw[0], raw[1])


if __name__ == "__main__":
    unittest.main()
