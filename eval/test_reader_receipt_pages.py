"""Fresh synthetic pixels and artificial scores for the offline page harness only."""
import base64
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageOps

import reader_receipt_pages as pages

REPO = Path.home() / "comptech-document-reader"


def example(engine, turn, member):
    doc = dict(pair="private", member=member, kind="value", focus=pages.FIELDS[0],
               style=pages.STYLES[turn // 90], changed_line=4, changed_word=0, lines=list(range(8)))
    inputs = {}
    for i in doc["lines"]:
        image = Image.new("L", (72, 32), 242)
        edited = member == "B" and i == doc["changed_line"]
        words = [dict(text="9" if edited else "7", box=[3, 4, 11 + int(edited), 24]),
                 dict(text="ক", box=[28, 7, 37 + i, 26])]
        for row in words:
            image.paste(18, row["box"])
        inputs[i] = image, dict(words=words, label=" ".join(w["text"] for w in words))
    original, gold = pages.compose(doc, inputs)
    encoded = engine.png.encode(*original.size, original.tobytes())
    page, prepared, crops = pages.prepare(engine, encoded, turn, ("a" if member == "A" else "b") * 32)
    page.update(doc, gold=gold)
    examples = {}
    for i, band in enumerate(page["bands"]):
        raw = crops[band["id"]]
        with Image.open(BytesIO(raw)) as image:
            key = pages.digest(raw)
            item = dict(id=key, image_sha256=key, img=key + ".png", width=image.width, height=image.height)
            mask = ImageOps.invert(image)
            extent = list(mask.getbbox())
            left = list(mask.crop((0, 0, 52, image.height)).getbbox())
            right = list(mask.crop((52, 0, image.width, image.height)).getbbox())
            right[0] += 52
            right[2] += 52
            words = [dict(text=word["text"], box=box, score=.36) for word, box in
                     zip(gold[i]["words"], (left, right), strict=True)]
            obs = dict(item, contrast=255, gaps=[[left[2], right[0], .03]], words=words, extent=extent)
            scores = dict(id=key, word_scores=[.45, .95], line_score=.39)
            pages.reader.measured(raw, item, obs)
            examples[key] = (item, obs, scores)
    return page, examples, prepared, original


class PairingTests(unittest.TestCase):
    def test_page_wide_sparse_and_tie_assignment(self):
        gold = [dict(box=[10*i, 0, 10*i+8, 8], text=str(i)) for i in range(48)]
        marks, _ = pages.quality(gold, gold[::-1])
        self.assertEqual(marks["exact"], 48)
        self.assertEqual(marks["ordered_exact"], 0)
        boxes = [dict(box=[0, 0, 4, 8]), dict(box=[4, 0, 8, 8])]
        self.assertEqual(pages.match(gold[:1], boxes), [(0, 0)])
        self.assertEqual(pages.match(boxes, gold[:1]), [(0, 0)])
        self.assertEqual(pages.match(gold[:1], [dict(box=[0, 0, 3, 8])]), [])
        self.assertEqual(pages.match(gold, []), [])

    def test_tree_detects_unlisted_and_altered_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("inputs", "copies", "originals"):
                (root / name).mkdir()
            target = root / "inputs/manifest.jsonl"
            target.write_bytes(b"ok")
            files = {"inputs/manifest.jsonl": b"ok"}
            pages.check_tree(root, files)
            (root / "inputs" / "extra").touch()
            with self.assertRaises(ValueError):
                pages.check_tree(root, files)
            target.write_bytes(b"mismatch")
            with self.assertRaises(ValueError):
                pages.checked(target, pages.digest(b"ok"))


@unittest.skipUnless((REPO / ".git").exists(), "requires a local Document Reader checkout")
class ReaderPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = cls.enterClassContext(pages.reader.pinned(REPO))

    def test_rotation_round_trip_and_uncropped_originals(self):
        copies = set()
        for turn in range(0, 360, 90):
            page, items, raw, image = example(self.engine, turn, "A")
            self.assertEqual(image.size, (pages.H, pages.W) if turn in (90, 270) else (pages.W, pages.H))
            self.assertEqual(page["clockwise"], turn)
            self.assertIsNone(page["error"])
            self.assertEqual(pages.coverage(page)["complete"], 1)
            self.assertEqual(len(page["bands"]), 8)
            copies.add(pages.digest(raw))
            result, _ = pages.replay(self.engine, page, items)
            self.assertEqual(result["pages"]["positioned_exact"], 1)
            for row, band in zip(page["gold"], page["bands"], strict=True):
                line = pages.reader.exercise(self.engine, *items[band["id"]], band["crop_version"],
                                             top=band["bounds"][1], copy=page["copy"])
                self.assertEqual(line["original_box"]["bounds"], row["box"])
                self.assertEqual([w["original_box"]["bounds"] for w in line["words"]],
                                 [w["box"] for w in row["words"]])
        self.assertEqual(len(copies), 1)

    def test_two_pages_with_seven_identical_crops(self):
        a, left, _, _ = example(self.engine, 90, "A")
        b, right, _, _ = example(self.engine, 90, "B")
        self.assertEqual(len(left | right), 9)
        self.assertEqual(len({r["crop_version"] for p in (a, b) for r in p["bands"]}), 16)
        report = pages.summarize([a, b], list((left | right).values()), self.engine)
        self.assertEqual(report["groups"]["all"]["words"]["exact"], 32)
        self.assertEqual(report["groups"]["cw90"]["lines"]["exact"], 16)
        self.assertEqual(report["edited_word"]["both_edits_exact"], 1)
        self.assertEqual(report["edited_word"]["observed_change"], 1)
        for token in ("private", "usage", a["nonce"], a["bands"][0]["id"]):
            self.assertNotIn(token, json.dumps(report))

    def test_bad_crop_discards_other_lines_but_keeps_gold(self):
        page, items, _, _ = example(self.engine, 180, "A")
        items[page["bands"][5]["id"]][1]["words"][0]["text"] = ""
        result, assigned = pages.replay(self.engine, page, items)
        self.assertFalse(assigned)
        self.assertEqual(result["pages"]["discarded_lines"], 7)
        self.assertEqual(result["rejected"], {"empty_word": 1})
        self.assertEqual(result["pages"]["content_failed"], 1)
        self.assertEqual(result["lines"]["missed"], 8)
        self.assertEqual(result["words"]["missed"], 16)
        self.assertEqual(result["words"]["digit_words"], 8)

    def test_wrong_text_and_missing_band_do_not_grant_page_credit(self):
        page, items, _, _ = example(self.engine, 270, "B")
        items[page["bands"][4]["id"]][1]["words"][0]["text"] = "৯"
        result, _ = pages.replay(self.engine, page, items)
        self.assertEqual(result["pages"]["content_accepted"], 1)
        self.assertEqual(result["pages"]["positioned_exact"], 0)
        self.assertEqual(result["lines"]["exact"], 7)
        self.assertEqual(result["words"]["digit_script_only"], 1)
        partial = deepcopy(page)
        partial["bands"].pop()
        self.assertEqual(pages.coverage(partial)["missed"], 1)
        result, _ = pages.replay(self.engine, partial, items)
        self.assertEqual(result["words"]["missed"], 2)
        self.assertEqual(result["lines"]["missed"], 1)

    def test_preparation_limits_and_failure_coverage(self):
        nonce = "f" * 32
        cases = []
        for count, why in [(0, "no_lines"), (33, "too_many_lines"), (1, "model_input_size")]:
            image = Image.new("L", (80, 512), 255)
            for i in range(count):
                image.paste(0, (10, 8 + i*12, 60, 340 if count == 1 else 11 + i*12))
            cases.append((self.engine.png.encode(*image.size, image.tobytes()), why))
        cases.append((base64.b64encode(b"bad").decode(), "invalid_image"))
        for encoded, reason in cases:
            page, _, items = pages.prepare(self.engine, encoded, 0, nonce)
            self.assertEqual(page["error"], reason)
            self.assertFalse(items)
            page["gold"] = [dict(text="office", box=[0, 0, 5, 5], words=[dict(text="office", box=[0, 0, 5, 5])])]
            result, _ = pages.replay(self.engine, page, {})
            self.assertEqual(result["pages"]["preparation_failed"], 1)
            self.assertEqual(result["words"]["missed"], 1)
