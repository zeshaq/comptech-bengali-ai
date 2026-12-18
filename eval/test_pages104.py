"""Checks for the invented pages104 pages, rasters and ledger rows."""
from copy import deepcopy
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re
import unittest

from PIL import Image, ImageChops

import pages104 as p
import pilot_score as pilot
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"


class Pages104(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.pages = []
        for index in range(p.PAGES):
            spec = p.design(index)
            cls.pages.append((spec, *p.compose(spec)))

    def test_design_is_deterministic_and_cycles_every_style(self):
        for index in range(p.PAGES):
            spec = p.design(index)
            self.assertEqual(spec, p.design(index))
            self.assertEqual(spec["layout"], p.LAYOUTS[index % 4])
        for layout in p.LAYOUTS:
            triples = [(s["face"], s["weight"], s["draw"]) for s, _, _ in self.pages if s["layout"] == layout]
            self.assertEqual(sorted(triples), sorted(product(p.FACES, p.WEIGHTS, range(p.DRAWS))))
            self.assertEqual(len(set(triples)), len(p.FACES) * len(p.WEIGHTS) * p.DRAWS)

    def test_every_page_carries_the_numeric_roster(self):
        date = re.compile("[0-9]{2}/[0-9]{2}/[0-9]{4}")
        bn_date = re.compile("[" + p.BN + "]{2}/[" + p.BN + "]{2}/[" + p.BN + "]{4}")
        for spec, image, gold in self.pages:
            tokens = [w["text"] for row in gold for w in row["words"]]
            numeric = [t for t in tokens if p.numeric(t)]
            self.assertTrue(any(t[0] == "0" and all(c in p.EN for c in t) and 5 <= len(t) <= 8 for t in numeric))
            self.assertTrue(any(t[0] == "০" and all(c in p.BN for c in t) and 5 <= len(t) <= 8 for t in numeric))
            self.assertTrue(any("," in t and set(t) <= set(p.EN + ",.") for t in numeric))
            self.assertTrue(any("," in t and set(t) <= set(p.BN + ",.") for t in numeric))
            self.assertTrue(any(a.isdigit() and b.isdigit() and 4 <= len(a) <= 6 and 4 <= len(b) <= 6
                                for row in spec["rows"] for c in row["cells"]
                                for a, b in zip(c["words"], c["words"][1:])))
            self.assertTrue(any(date.fullmatch(t) or bn_date.fullmatch(t) for t in numeric))
            self.assertEqual(len(set(numeric)), len(numeric))
            for t in tokens:
                self.assertFalse(any(c in p.EN for c in t) and any(c in p.BN for c in t))
            for t in numeric:
                self.assertFalse(any(c.isalpha() for c in t))
                self.assertTrue(set(t) <= set(p.EN + p.BN + ",./-"))

    def test_layout_row_counts_and_font_sizes(self):
        counts = {"memo": 10, "ledger": 9, "form": 12, "dense": 14}
        for spec, image, gold in self.pages:
            self.assertEqual(len(spec["rows"]), counts[spec["layout"]])
            self.assertLessEqual(len(spec["rows"]), 32)
            self.assertTrue(all(26 <= row["size"] <= 40 for row in spec["rows"]))
            self.assertTrue(all(sum(len(c["words"]) for c in row["cells"]) <= 7 for row in spec["rows"]))

    def test_compose_keeps_pages_distinct_and_ink_fully_boxed(self):
        seen = set()
        for spec, image, gold in self.pages:
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.size, (p.W, p.H))
            seen.add(image.tobytes())
            tokens = [w for row in spec["rows"] for c in row["cells"] for w in c["words"]]
            self.assertEqual([w["text"] for row in gold for w in row["words"]], tokens)
            blank = image.copy()
            for k, row in enumerate(gold):
                self.assertEqual(row["text"], " ".join(w["text"] for w in row["words"]))
                previous = None
                for w in row["words"]:
                    left, top, right, bottom = w["box"]
                    self.assertTrue(p.MARGIN <= left and p.MARGIN <= top)
                    self.assertTrue(right <= p.W - p.MARGIN and bottom <= p.H - p.MARGIN)
                    if previous:
                        self.assertGreaterEqual(w["box"][0] - previous[2], 8)
                    previous = w["box"]
                    blank.paste(255, tuple(w["box"]))
                if k:
                    self.assertGreaterEqual(row["box"][1], gold[k - 1]["box"][3] + 24)
            self.assertEqual(blank.getextrema(), (255, 255))
        self.assertEqual(len(seen), p.PAGES)

    def test_gold_row_text_never_collides_with_reader_formats(self):
        known = set()
        for pair in range(16):
            for member in (0, 1):
                for row in formats.design(pair, member)["rows"]:
                    known.add(row)
        for spec, image, gold in self.pages:
            for row in gold:
                self.assertNotIn(row["text"], known)

    def test_jpeg_copies_are_deterministic_lossy_and_metadata_free(self):
        for index in (0, 1, 2):
            image = self.pages[index][1]
            data = p.jpeg(image)
            self.assertEqual(data, p.jpeg(image))
            result = Image.open(BytesIO(data))
            self.assertEqual(result.format, "JPEG")
            self.assertEqual(result.mode, "L")
            self.assertEqual(result.size, (p.W, p.H))
            self.assertNotIn(b"Exif\x00\x00", data)
            self.assertIsNotNone(ImageChops.difference(result, image).getbbox())

    def ledger_run(self):
        references, predictions = [], []
        for index in range(8):
            spec, image, gold = self.pages[index]
            references.append(p.reference(spec, gold))
            predictions.append(p.observation(p.name(index), gold))
        return references, predictions

    def test_pilot_scores_a_perfect_ledger_run_as_exact(self):
        references, predictions = self.ledger_run()
        groups = pilot.score(references, predictions, draws=50)["groups"]["printed"]
        fields = sum(p.numeric(w["text"]) for _, _, gold in self.pages[:8] for row in gold for w in row["words"])
        self.assertEqual(groups["counts"]["automatic_correct"], groups["counts"]["words"])
        self.assertEqual(groups["counts"]["exact_pages"], 8)
        self.assertEqual(groups["counts"]["pages"], 8)
        self.assertEqual(groups["counts"]["silent_pages"], 0)
        self.assertEqual(groups["counts"]["referred_pages"], 0)
        self.assertEqual(groups["numeric"]["fields"], fields)

    def test_pilot_flags_each_ledger_error_class(self):
        references, predictions = self.ledger_run()

        def mutate(match, transform):
            broken = deepcopy(predictions)
            found = False
            for lines in broken:
                for row in lines["lines"]:
                    for word in row["words"]:
                        if not found and match(word["text"]):
                            word["text"] = transform(word["text"])
                            found = True
            self.assertTrue(found)
            return broken

        def score(broken):
            return pilot.score(references, broken, draws=50)["groups"]["printed"]

        identifier = lambda t: t[0] == "0" and t.isascii() and t.isdigit()
        groups = score(mutate(identifier, lambda t: t[1:]))
        self.assertEqual(groups["counts"]["exact_pages"], 7)
        self.assertEqual(groups["counts"]["silent_pages"], 1)
        self.assertEqual(groups["numeric"]["silent_zero_loss_fields"], 1)

        groups = score(mutate(identifier, lambda t: t.translate(p.TO_BN)))
        self.assertEqual(groups["counts"]["silent_pages"], 1)
        self.assertEqual(groups["numeric"]["silent_script_change_fields"], 1)

        groups = score(mutate(lambda t: t.isalpha() and t.isascii(), lambda t: t + "x"))
        self.assertEqual(groups["counts"]["exact_pages"], 7)
        self.assertEqual(groups["counts"]["silent_pages"], 0)

        groups = score(deepcopy(predictions)[:-1])
        self.assertEqual(groups["counts"]["exact_pages"], 7)
        self.assertEqual(groups["counts"]["silent_pages"], 1)
        self.assertEqual(groups["counts"]["referred_pages"], 0)

    def test_observation_drops_empty_lines_and_stays_automatic(self):
        empty = dict(text="", box=[0, 0, 0, 0], words=[])
        good = dict(text="ক খ", box=[40, 150, 300, 185],
                    words=[dict(text="ক", box=[40, 150, 140, 185]), dict(text="খ", box=[160, 150, 300, 185])])
        obs = p.observation("pages104-99", [empty, good])
        self.assertEqual(len(obs["lines"]), 1)
        self.assertEqual(obs["lines"][0]["words"][0]["text"], "ক")
        self.assertEqual(obs["page_state"], "auto")
        self.assertEqual(obs["field_states"], {})
        self.assertEqual(obs["output_states"], {})


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.known = p.lexicon()
        cls.ledger, cls.refs = [], []
        for index in range(p.PAGES):
            spec = p.design(index)
            gold = p.compose(spec)[1]
            cls.refs.append(p.reference(spec, gold))
            cls.ledger += [dict(index=index, layout=spec["layout"], format=arm, gold=gold, error=None)
                           for arm in p.ARMS]

    def run_report(self, change=lambda emissions, withheld: None):
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        withheld = [False] * len(emissions)
        change(emissions, withheld)
        report = p.report(self.ledger, emissions, withheld, self.refs, self.known)
        self.assertNotIn("pages104-", json.dumps(report, sort_keys=True, allow_nan=False))
        return report

    def test_reference_words_are_labelled_before_any_reading(self):
        self.assertEqual([p.kind(t, self.known) for t in ("০১২৩৪", "12/03/2024", "Branch", "Branch:", "Voucher")],
                         ["numeric", "numeric", "lexicon", "lexicon", "new"])
        kinds = self.run_report()["groups"]["png"]["kinds"]
        self.assertEqual((kinds["lexicon_words"], kinds["new_words"], kinds["numeric_words"]), (288, 1193, 408))

    def test_identical_arms_are_exact_with_no_paired_change(self):
        report = self.run_report()
        for arm in p.ARMS:
            group, ledger = report["groups"][arm], report["ledger"][arm]
            self.assertEqual((group["words"]["reference"], group["words"]["exact"]), (1889, 1889))
            self.assertEqual((group["pages"]["pages"], group["pages"]["positioned_exact"]), (48, 48))
            self.assertEqual((ledger["counts"]["exact_pages"], ledger["counts"]["silent_pages"],
                              ledger["counts"]["referred_pages"], ledger["withheld_pages"]), (48, 0, 0, 0))
            self.assertEqual(sum(report["groups"][arm + "_" + x]["words"]["reference"] for x in p.LAYOUTS), 1889)
            self.assertEqual(sum(report["ledger"][arm + "_" + x]["counts"]["pages"] for x in p.LAYOUTS), 48)
        paired = report["jpeg_against_png"]["all"]
        self.assertEqual((paired["word_both"], paired["word_lost"], paired["word_gained"], paired["page_both"]),
                         (1889, 0, 0, 48))
        self.assertEqual((paired["digit_both"], paired["digit_lost"], paired["digit_gained"], paired["digit_neither"],
                          paired["line_both"]), (408, 0, 0, 0, 540))
        self.assertEqual(sum(report["jpeg_against_png"][x]["digit_both"] for x in p.LAYOUTS), 408)

    def test_a_copy_only_fault_is_charged_to_the_copy_and_stays_unreferred(self):
        def change(emissions, withheld):
            row, word = next((row, w) for row in emissions[1] for w in row["words"]
                             if w["text"].isascii() and w["text"][0] == "0")
            word["text"] = word["text"][1:]
            row["text"] = " ".join(w["text"] for w in row["words"])
            emissions[3], withheld[3] = [], True
            self.ledger[3]["error"] = "no_lines"

        self.addCleanup(self.ledger[3].update, error=None)
        report = self.run_report(change)
        lost = len(formats.flatten(self.ledger[3]["gold"])) + 1
        png, copy = report["ledger"]["png"], report["ledger"]["jpeg"]
        self.assertEqual((png["counts"]["exact_pages"], png["counts"]["silent_pages"]), (48, 0))
        self.assertEqual((copy["counts"]["exact_pages"], copy["withheld_pages"], copy["counts"]["referred_pages"]),
                         (46, 1, 0))
        self.assertEqual(copy["counts"]["silent_pages"], 2)
        self.assertEqual(copy["numeric"]["silent_zero_loss_fields"], 1)
        self.assertEqual(report["groups"]["jpeg"]["pages"]["withheld"], 1)
        self.assertEqual(report["groups"]["jpeg"]["words"]["exact"], 1889 - lost)
        paired = report["jpeg_against_png"]["all"]
        self.assertEqual((paired["word_lost"], paired["word_gained"], paired["page_lost"]), (lost, 0, 2))
        numbers = sum(p.numeric(w["text"]) for w in formats.flatten(self.ledger[3]["gold"])) + 1
        self.assertEqual((paired["digit_lost"], paired["digit_gained"], paired["digit_both"]),
                         (numbers, 0, 408 - numbers))
        rows = len(self.ledger[3]["gold"]) + 1
        self.assertEqual((paired["line_lost"], paired["line_both"]), (rows, 540 - rows))
        by_layout = report["jpeg_against_png"]
        self.assertEqual(by_layout["memo"]["word_lost"] + by_layout["ledger"]["word_lost"], lost)

    def test_a_reading_on_a_withheld_page_stops_scoring(self):
        def change(emissions, withheld):
            withheld[0] = True

        with self.assertRaisesRegex(ValueError, "withheld"):
            self.run_report(change)


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_both_arms_stage_every_line_and_rebuild_identically(self):
        nonces = ["%032x" % i for i in range(p.PAGES * len(p.ARMS))]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual([page["format"] for page in ledger[:4]], ["png", "jpeg", "png", "jpeg"])
        self.assertEqual((len(ledger), len(refs), meta["errors"]), (96, 48, {}))
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["rendered"], stats["gold_lines"], stats["bands"], stats["complete"],
                              stats["words"]), (48, 48, 540, 540, 48, 1889))
        self.assertEqual(meta["preparation"]["png"]["changed_pixels"], 0)
        self.assertGreater(meta["preparation"]["jpeg"]["changed_pixels"], 0)
        self.assertEqual(meta["unique_inputs"], sum(k.startswith("inputs/") for k in files) - 1)
        self.assertEqual(meta["reference_words"], {"lexicon": 288, "new": 1193, "numeric": 408})
        self.assertEqual({k.split("/")[0] for k in files},
                         {"copies", "inputs", "originals", "metadata.json", "pages.jsonl", "references.jsonl"})
        with self.assertRaisesRegex(ValueError, "occurrence"):
            p.build(None, nonces[:-1])


if __name__ == "__main__":
    unittest.main()