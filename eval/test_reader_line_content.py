"""Fresh invented crops and local source code only. No saved benchmarks or model calls."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import random
import tempfile
import unittest

from PIL import Image, ImageDraw, ImageFont

import reader_line_content as reader

REPO = Path.home() / "comptech-document-reader"


def encode(row):
    return (json.dumps(row, ensure_ascii=False) + "\n").encode()


def fixture(value=0, blank=False):
    image = Image.new("L", (64, 24), 255)
    words, extent, gaps = [], [], []
    if not blank:
        for bounds in [(2, 4, 7, 18), (9, 6, 15, 17), (24, 5, 48, 16)]:
            image.paste(value, bounds)
        extent = [2, 4, 48, 18]
        gaps = [[7, 9, -.5], [15, 24, 0.0]]
        words = [dict(box=[2, 4, 15, 18], text="লুকি৭", score=.42),
                 dict(box=[24, 5, 48, 16], text="Davu", score=.07)]
    return bundle(image, words, extent, gaps)


def bundle(image, words, extent, gaps):
    buf = BytesIO()
    image.save(buf, format="PNG")
    raw = buf.getvalue()
    key = sha256(raw).hexdigest()
    item = dict(id=key, img=key + ".png", image_sha256=key, width=image.width, height=image.height)
    contrast = max(image.getextrema()) - min(image.getextrema())
    obs = dict(item, words=words, extent=extent, contrast=contrast, gaps=gaps)
    scores = dict(id=key, word_scores=[.89, .11] if words else [], line_score=.21 if words else None)
    return (item, obs, scores), raw


def stage(root, examples):
    inputs, obs, scores = root / "inputs", root / "observations.jsonl", root / "scored.jsonl"
    inputs.mkdir()
    triples = []
    for triple, raw in examples:
        (inputs / triple[0]["img"]).write_bytes(raw)
        triples.append(triple)
    manifest = inputs / "manifest.jsonl"
    for i, path in enumerate((manifest, obs, scores)):
        path.write_bytes(b"".join(encode(t[i]) for t in triples))
    return inputs, obs, scores, sha256(manifest.read_bytes()).hexdigest()


class Bindings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = stage(self.root, [fixture(), fixture(20), fixture(blank=True)])

    def test_full_geometry_and_integrity(self):
        self.assertEqual(len(reader.validated(*self.args)), 3)
        for position, key, bad in (
            (1, "contrast", 254), (1, "extent", [1, 4, 48, 18]),
            (1, "gaps", [[7, 9, -.5], [15, 24, -.1]]), (1, "gaps", [[7, 9, -.5], [16, 24, .1]]),
            (1, "words", []), (1, "width", 64.), (1, "extra", 3), (2, "word_scores", [.9]),
            (2, "line_score", False), (2, "line_score", None), (2, "word_scores", [1.1, .5]),
            (2, "id", "other"), (2, "raw", "x"),
        ):
            path = self.args[position]
            original = path.read_bytes()
            rows = list(map(json.loads, original.splitlines()))
            rows[0][key] = bad
            path.write_bytes(b"".join(map(encode, rows)))
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader.validated(*self.args)
            path.write_bytes(original)
        inputs, obs, scores, sha = self.args
        with self.assertRaises(ValueError):
            reader.validated(inputs, obs, scores, "f" * 64)
        next(inputs.glob("*.png")).write_bytes(b"altered")
        with self.assertRaises(ValueError):
            reader.validated(*self.args)

    def test_fail_closed_duplicates_and_order(self):
        for path in self.args[1:3]:
            raw = path.read_bytes()
            lines = raw.splitlines(keepends=True)
            for corrupted in (lines[0] * 3, b"".join(reversed(lines)), lines[0], raw + lines[0],
                              b'{"id":"duplicate",' + raw[1:]):
                path.write_bytes(corrupted)
                with self.assertRaises(ValueError):
                    reader.validated(*self.args)
            path.write_bytes(raw)
        for token in (b"NaN", b"Infinity", b"1e-999", b"1.00000000000000000001"):
            with self.assertRaises(ValueError):
                reader.parse(b'{"score":' + token + b'}')

    def test_raw_fields_are_preserved(self):
        (item, obs, scores), _ = fixture()
        obs["words"][0]["text"] = "ক\u09c7\u09be"
        obs["words"][1]["text"] = "08"
        data = json.loads(reader.content(item, obs, scores, "fresh.4"))
        self.assertEqual(set(data), {"page", "lines", "copy_version"})
        line, = data["lines"]
        self.assertEqual(line["text"], "ক\u09c7\u09be 08")
        self.assertEqual(line["script"], "Bengali")
        self.assertEqual(line["words"][1]["script"], "Latin")
        self.assertEqual([w["confidence"] for w in line["words"]], scores["word_scores"])
        self.assertEqual(line["confidence"], scores["line_score"])
        for key, bad in (("box", [False, 2, 7, 9]), ("score", -1), ("bonus", 4)):
            invalid = deepcopy(obs)
            invalid["words"][0][key] = bad
            with self.assertRaises(ValueError):
                reader.content(item, invalid, scores, "fresh.4")


@unittest.skipUnless((REPO / ".git").exists(), "requires a local Document Reader checkout")
class ReaderContent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = cls.enterClassContext(reader.pinned(REPO))

    def test_identity_and_unmodified_text(self):
        triple, _ = fixture()
        before = deepcopy(triple)
        line = reader.exercise(self.engine, *triple, "new-crop")
        self.assertEqual(before, triple)
        self.assertEqual(line["script"], "Mixed")
        self.assertEqual(line["original_box"]["bounds"], [2, 4, 48, 18])
        self.assertEqual(line["box"]["copy_version"], "local-copy-v1")
        self.assertEqual([w["original_box"]["bounds"] for w in line["words"]],
                         [w["box"] for w in triple[1]["words"]])
        self.assertEqual([w["confidence"] for w in line["words"]], [.89, .11])

    def test_reject_instead_of_partial_content(self):
        for text in ("", " ", "embedded space", "Z" * 257, "K\n", "V\u2028", "Ε", "\x00"):
            triple, _ = fixture()
            triple[1]["words"][1]["text"] = text
            with self.subTest(length=len(text)), self.assertRaises(reader.Rejected):
                reader.exercise(self.engine, *triple, "single")
        with self.assertRaises(reader.Rejected):
            reader.exercise(self.engine, *fixture(blank=True)[0], "single")

    def test_one_pixel_bounds_and_padding(self):
        image = Image.new("L", (64, 18), 255)
        image.putpixel((0, 0), 0)
        image.putpixel((63, 17), 0)
        boxes = [[0, 0, 1, 1], [63, 17, 64, 18]]
        words = [dict(text="R" * 256, score=.98, box=box) for box in boxes]
        triple, raw = bundle(image, words, [0, 0, 64, 18], [[1, 63, .5]])
        reader.measured(raw, *triple[:2])
        placed = reader.exercise(self.engine, *triple, "repeat")
        self.assertEqual([w["original_box"]["bounds"] for w in placed["words"]], boxes)
        self.assertEqual([len(w["text"]) for w in placed["words"]], [256, 256])
        geometry = self.engine.scan.ScanMap(64, 18, 0, -3)
        copy = dict(width=64, height=21, clockwise=0, copy_version="page-v1")
        with self.assertRaises(reader.Rejected):
            reader.exercise(self.engine, *triple, "edge", top=0, copy=copy, geometry=geometry)

    def test_strict_reader_side_checks(self):
        triple, _ = fixture()
        raw = reader.content(*triple, "new")
        page = json.loads(raw)
        line = page["lines"][0]
        for invalid in (dict(page, page=True), dict(page, copy_version="stale"), dict(page, model="extra"),
                        dict(page, lines=[]), dict(page, lines=[line, line]),
                        dict(page, lines=[dict(line, bounds=[4, 4, 48, 18])]),
                        dict(page, lines=[dict(line, confidence=2)]), dict(page, lines=[dict(line, extra=2)])):
            with self.assertRaises(reader.Rejected):
                reader.place(self.engine, triple[0], encode(invalid), "new")
        for data in (b'{"page":1,' + raw[1:], b"x" * (self.engine.MAX_REPLY + 1)):
            with self.assertRaises(reader.Rejected):
                reader.place(self.engine, triple[0], data, "new")

    def test_copy_transforms(self):
        triple, _ = fixture()
        for turn, original in [(0, [2, 11, 48, 25]), (90, [11, 16, 25, 62]),
                               (180, [16, 36, 62, 50]), (270, [36, 2, 50, 48])]:
            page = dict(width=64, height=61, copy_version="new-copy", clockwise=turn)
            line = reader.exercise(self.engine, *triple, "crop.9", top=7, copy=page)
            self.assertEqual(line["original_box"]["bounds"], original)
            for rise in (-3, 3):
                geometry = self.engine.scan.ScanMap(64, 58, turn, rise)
                transform = dict(kind="column-shift-v1", upright_width=64, upright_height=58, rise=rise)
                a = reader.exercise(self.engine, *triple, "crop.9", top=7, copy=page, geometry=geometry)
                b = reader.exercise(self.engine, *triple, "crop.9", top=7, copy=dict(page, transform=transform))
                self.assertEqual(a, b)
        for invalid in (dict(page, width=65), dict(page, height=29), dict(page, clockwise=45)):
            with self.assertRaises(ValueError):
                reader.exercise(self.engine, *triple, "crop.9", top=7, copy=invalid)

    def test_aggregate_keeps_all_rejected_occurrences(self):
        bad, raw = fixture(73)
        bad[1]["words"][0]["text"] = ""
        with tempfile.TemporaryDirectory() as tmp:
            args = stage(Path(tmp), [fixture(), (bad, raw), fixture(blank=True)])
            report = reader.run(REPO, *args)
        self.assertEqual(report["counts"], dict(crops=3, observed_words=4, accepted_lines=1, accepted_words=2,
                                               rejected_crops=2, rejected_words=2))
        self.assertEqual(report["rejected"], {"no_regions": 1, "empty_word": 1})
        self.assertNotIn("Davu", json.dumps(report))
        self.assertNotIn("usage", json.dumps(report))

    @unittest.skipUnless(find_spec("numpy"), "optional comparison with the source extractor")
    def test_randomized_ink_parity_and_copy_mapping(self):
        import numpy as np
        from finetune.printed_words.ink import Line

        rng = random.Random(53018)
        for _ in range(256):
            w, h = rng.randint(16, 510), rng.randint(4, 128)
            pixels = np.full((h, w), rng.choice([183, 235, 255]), dtype=np.uint8)
            for _ in range(rng.randint(0, 18)):
                x, y = rng.randrange(w), rng.randrange(h)
                pixels[y:y+rng.randint(1, 22), x:x+rng.randint(1, 11)] = rng.choice([10, 153, 155, 156, 165, 190, 235, 255])
            sample = Line.observe(pixels)
            gaps = [[a, b, rng.choice([-1.8, -0., 0., .5])] for a, b in sample.gaps]
            boxes = sample.regions([s >= 0 for _, _, s in gaps])
            words = [dict(text="V", box=box, score=.32) for box in boxes]
            triple, data = bundle(Image.fromarray(pixels), words, list(sample.extent), gaps)
            triple[2]["word_scores"] = [.8] * len(boxes)
            reader.check(*triple)
            reader.measured(data, *triple[:2])
            if boxes:
                margin = (w - 1) * 7 // 100
                turn = rng.choice([0, 90, 180, 270])
                geom = self.engine.scan.ScanMap(w, h + 2 * margin, turn, rng.randint(-margin, margin))
                copy = dict(width=w, height=geom.padded_height, clockwise=turn, copy_version="trial-page")
                placed = reader.exercise(self.engine, *triple, "trial-crop", top=margin, copy=copy, geometry=geom)
                self.assertEqual(len(placed["words"]), len(boxes))

    def test_invented_typeset_line(self):
        # A new typeset line, labelled by its two disjoint drawing areas.
        image = Image.new("L", (360, 68), 255)
        texts = ["ফুলগলি", "Benvu"]
        for text, x, face in zip(texts, (10, 195), ("NotoSansBengali", "NotoSans"), strict=True):
            font = ImageFont.truetype(f"/usr/share/fonts/truetype/noto/{face}-Regular.ttf", 30)
            ImageDraw.Draw(image).text((x, 8), text, font=font, fill=0)
        points = [(x, y) for x in range(360) for y in range(68) if image.getpixel((x, y)) <= 127]
        def bounds(pixels):
            xx, yy = zip(*pixels)
            return [min(xx), min(yy), max(xx) + 1, max(yy) + 1]
        words = [dict(text=text, box=bounds([(x, y) for x, y in points if (x >= 180) == side]), score=.5)
                 for side, text in enumerate(texts)]
        columns = sorted({x for x, _ in points})
        gaps = [[a + 1, b, .1 if a < 180 <= b else -.1] for a, b in zip(columns, columns[1:]) if b - a > 1]
        triple, raw = bundle(image, words, bounds(points), gaps)
        with tempfile.TemporaryDirectory() as tmp:
            args = stage(Path(tmp), [(triple, raw)])
            result = reader.run(REPO, *args)
        self.assertEqual(result["accepted_line_scripts"], {"Mixed": 1})


if __name__ == "__main__":
    unittest.main()
