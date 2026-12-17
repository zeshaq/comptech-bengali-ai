"""Local synthesized positions and artificial scores, without any model calls."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageChops

import reader_formats as f

REPO = Path.home() / "comptech-document-reader"


class Fixture(unittest.TestCase):
    def test_only_one_codepoint_changes_inside_one_number(self):
        f.preflight()
        counts, sizes, pages = Counter(), Counter(), set()
        for i in range(16):
            a, b = [f.design(i, member) for member in (0, 1)]
            left, right = [f.compose(spec) for spec in (a, b)]
            pages.update(f.digest(im.tobytes()) for im in (left[0], right[0]))
            sizes["words"] += sum(len(f.flatten(rows)) for rows in (left[1], right[1]))
            edits = [(x, y) for x, y in zip(f.flatten(left[1]), f.flatten(right[1]), strict=True) if x != y]
            self.assertEqual(len(edits), 1)
            x, y = edits[0]
            self.assertEqual(left[1][a["changed"]]["words"][-1], x)
            self.assertEqual(sum(c != d for c, d in zip(x["text"], y["text"], strict=True)), 1)
            self.assertEqual(int(x["text"]) == int(y["text"]), a["edit"] == "script")
            self.assertIn(x["text"][0], "০0")
            self.assertEqual(x["text"][0], y["text"][0])
            delta = ImageChops.difference(left[0], right[0])
            self.assertIsNotNone(delta.getbbox())
            for edited in edits[0]:
                delta.paste(0, edited["box"])
            self.assertIsNone(delta.getbbox())
            counts[a["exif"], a["white"], a["edit"]] += 1
        self.assertEqual((len(pages), sizes["words"], len(counts), set(counts.values())), (32, 672, 8, {2}))

    def test_single_scan_has_no_text_layer(self):
        scan = f.scan_pdf(f.compose(f.design(3, 1))[0])
        self.assertEqual(scan.count(b"/Subtype /Image"), 1)
        self.assertNotIn(b"/Font", scan)
        self.assertEqual(scan[int(scan.split(b"startxref\n")[1].split()[0]):][:4], b"xref")

    def test_exif_inverse_and_unknown_orientation(self):
        self.assertEqual(f.stored([4, 5, 6, 7], 6), [5, f.W-6, 7, f.W-4])
        self.assertEqual(f.stored([4, 5, 6, 7], 8), [f.H-7, 4, f.H-5, 6])
        with self.assertRaises(ValueError):
            f.jpeg(Image.new("L", (64, 32)), 5)

    def test_lock_and_inputs_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"metadata.json").write_bytes(b"{}\n")
            with self.assertRaises(ValueError):
                f.verify(None, root, "0"*64)
            with self.assertRaises(ValueError):
                f.stage(None, root)


def positioned(page):
    """Artificial exact words for the mapping tests only."""
    triples = {}
    for band, line in zip(page["bands"], page["gold"], strict=True):
        key, top, end = band["id"], band["bounds"][1], band["bounds"][3]
        item = dict(id=key, image_sha256=key, img=key+".png", width=f.W, height=end-top)

        def local(box):
            l, t, r, b = box
            return [l, t-top, r, b-top]

        words = [dict(text=w["text"], box=local(w["box"]), score=.95) for w in line["words"]]
        obs = dict(item, extent=local(line["box"]), words=words, contrast=255,
                   gaps=[[a["box"][2], b["box"][0], .2] for a, b in zip(words, words[1:])])
        scores = dict(id=key, word_scores=[.92]*len(words), line_score=.91)
        triples[key] = item, obs, scores
    return triples


@unittest.skipUnless((REPO / ".git").exists(), "requires local Reader")
class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = cls.enterClassContext(f.pinned(REPO))
        cls.pages, cls.docs, cls.triples, cls.raw = [], [], [], []
        for pair in (0, 3):
            specs = [f.design(pair, i) for i in (0, 1)]
            images, gold = zip(*(f.compose(s) for s in specs), strict=True)
            for kind in f.FORMATS:
                for i, data, doc, error in f.documents(cls.engine, specs, images, kind):
                    page, copy, items = f.prepare(cls.engine, specs[i], images[i], gold[i], f.secrets.token_hex(16),
                                                  kind, data, doc, error)
                    triples = positioned(page)
                    cls.pages.append(page)
                    cls.docs.append(doc)
                    cls.triples.append(triples)
                    cls.raw.append(f.mapped(page, doc, {k: v[1] for k, v in triples.items()}))

    def test_measured_frames_and_source_words_across_both_directions(self):
        self.assertEqual(len(self.docs), 16)
        self.assertEqual({p["orientation"] for p in self.pages}, {1, 6, 8})
        self.assertEqual({p["white_is_zero"] for p in self.pages}, {None, False, True})
        for page, doc, triples, raw in zip(self.pages, self.docs, self.triples, self.raw, strict=True):
            self.assertEqual(f.pages.coverage(page)["complete"], 1)
            self.assertEqual(page["changed_pixels"] == 0, page["format"] in ("png", "tiff"))
            lines, stats, failures = f.validated(self.engine, page, doc, triples, raw)
            self.assertEqual((lines, stats["accepted"], failures), (raw, 1, {}))
        report = f.recognition(self.pages, self.raw)
        for kind in f.FORMATS:
            self.assertEqual(report["groups"][kind]["pages"]["positioned_exact"], 4)
            self.assertEqual(report["edits"][kind]["script"]["both_edits_exact"], 1)
            self.assertEqual(report["edits"][kind]["value"]["both_edits_exact"], 1)

    def test_empty_region_discards_content_only(self):
        p, doc = self.pages[6], self.docs[6]
        triples = deepcopy(self.triples[6])
        triples[p["bands"][1]["id"]][1]["words"][0]["text"] = ""
        raw = f.mapped(p, doc, {k: t[1] for k, t in triples.items()})
        kept, stats, failures = f.validated(self.engine, p, doc, triples, raw)
        self.assertEqual((kept, failures, stats["discarded_lines"]), ([], {"empty_word": 1}, 5))
        self.assertEqual(len(raw), 6)
        self.assertEqual(raw[1]["words"][0]["text"], "")

    def test_script_edits_page_loss_and_missing_lines_stay_in_denominators(self):
        raw = deepcopy(self.raw)
        raw[2][self.pages[2]["changed"]]["words"][-1]["text"] = "০৪৩৭১"
        raw[2][self.pages[2]["changed"]]["text"] = " ".join(w["text"] for w in raw[2][self.pages[2]["changed"]]["words"])
        raw[3] = []
        report = f.recognition(self.pages, raw)
        self.assertEqual(report["groups"]["pdf"]["words"]["digit_script_only"], 1)
        self.assertEqual(report["groups"]["pdf"]["lines"]["missed"], 6)
        self.assertEqual(report["paired_with_png"]["pdf"]["page_lost"], 2)
        self.assertEqual(report["edits"]["pdf"]["value"]["both_edits_located"], 0)
        scores = {k: t[2] for d in self.triples for k, t in d.items()}
        est = f.reliability(self.pages, raw, scores)["pdf"]
        self.assertEqual((est["line_estimate"]["n"], est["line_estimate"]["gold"]), (18, 24))
        self.assertEqual(est["word_estimate"]["selected"]["0.9"]["errors"], 1)
        self.assertNotIn(self.pages[0]["nonce"], json.dumps(report))

    def test_order_and_mismatched_document_rejected(self):
        page, doc = self.pages[7], self.docs[7]
        with self.assertRaises(ValueError):
            f.validated(self.engine, page, self.docs[6], self.triples[7], self.raw[7])
        with self.assertRaises(ValueError):
            f.validated(self.engine, page, self.docs[15], self.triples[7], self.raw[7])
        raw = deepcopy(self.raw)
        raw[7].reverse()
        report = f.recognition(self.pages, raw)
        self.assertEqual(report["groups"]["tiff"]["lines"]["exact"], 24)
        self.assertEqual(report["groups"]["tiff"]["pages"]["positioned_exact"], 3)
        self.assertEqual(doc.page, 2)


if __name__ == "__main__":
    unittest.main()

