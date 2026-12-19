"""Checks for the six Pages 107 captures and their paired accounting against the original."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import unittest

from PIL import Image, ImageChops

import pages104 as base
import pages107 as p
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"


class Captures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.images = {i: base.compose(base.design(i))[0] for i in (0, 1, 2, 3)}

    def test_levels_match_the_protocol(self):
        self.assertEqual(p.ARMS, ("png", "jpeg48", "contrast", "noise", "blur", "scan"))
        self.assertEqual((p.INK, p.PAPER), (96, 224))
        for index, image in self.images.items():
            arms = list(p.captures(image, index))
            self.assertEqual([(a, q) for a, _, q in arms], list(zip(p.ARMS, (None, 48, None, None, None, 60))))
            rasters = {a: r for a, r, _ in arms}
            self.assertEqual(rasters["png"].tobytes(), image.tobytes())
            self.assertEqual(rasters["jpeg48"].tobytes(), image.tobytes())
            self.assertEqual(rasters["contrast"].getextrema(), (96, 224))
            self.assertEqual(rasters["contrast"].tobytes(), p.weak(image).tobytes())
            noise = ImageChops.difference(image, rasters["noise"]).getextrema()
            self.assertEqual(noise, (0, 24))
            self.assertEqual(rasters["blur"].tobytes(), p.blurred(image, 1.2).tobytes())
            low, high = rasters["scan"].getextrema()
            self.assertTrue(96 - 16 <= low and high <= 224 + 16, (low, high))
            self.assertEqual(rasters["scan"].tobytes(),
                             p.noisy(p.blurred(p.weak(image), 0.8), index, 16, "scan").tobytes())
            self.assertEqual(rasters["noise"].tobytes(), p.noisy(image, index, 24, "noise").tobytes())
            self.assertEqual(len({r.tobytes() for a, r, _ in arms if a != "jpeg48"}), 5)
            for _, raster, _ in arms:
                self.assertEqual((raster.mode, raster.size), ("L", (p.W, p.H)))

    def test_noise_is_seeded_by_page_and_arm_and_spans_both_signs(self):
        image = self.images[0]
        first = p.noisy(image, 0, 24, "noise")
        self.assertEqual(first.tobytes(), p.noisy(image, 0, 24, "noise").tobytes())
        self.assertNotEqual(first.tobytes(), p.noisy(image, 1, 24, "noise").tobytes())
        self.assertNotEqual(first.tobytes(), p.noisy(image, 0, 24, "scan").tobytes())
        grey = image.point([128] * 256)
        values = p.noisy(grey, 0, 24, "noise").histogram()
        self.assertEqual([i for i, n in enumerate(values) if n], list(range(104, 153)))
        # 256 byte values fall onto 49 levels, five or six to a level, so the noise is only nearly uniform.
        self.assertLess(max(values) / min(n for n in values if n), 1.3)
        small = p.noisy(grey, 0, 16, "scan").histogram()
        self.assertEqual([i for i, n in enumerate(small) if n], list(range(112, 145)))
        self.assertAlmostEqual(sum(i * n for i, n in enumerate(values)) / sum(values), 128, delta=0.1)

    def test_weak_contrast_keeps_the_order_of_grey_levels(self):
        ramp = self.images[0].point(list(range(256)))
        table = [p.PAPER - round((255 - v) * (p.PAPER - p.INK) / 255) for v in range(256)]
        self.assertEqual([table[v] for v in (0, 51, 102, 128, 204, 255)], [96, 122, 147, 160, 198, 224])
        self.assertEqual(table, sorted(table))
        self.assertEqual(p.weak(ramp).tobytes(), ramp.point(table).tobytes())


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.known = base.lexicon()
        cls.ledger, cls.refs = [], []
        for index in range(p.PAGES):
            spec = base.design(index)
            gold = base.compose(spec)[1]
            cls.refs.append(p.reference(spec, gold))
            cls.ledger += [dict(index=index, layout=spec["layout"], format=arm, gold=gold, error=None)
                           for arm in p.ARMS]

    def run_report(self, change=lambda emissions, withheld: None):
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        withheld = [False] * len(emissions)
        change(emissions, withheld)
        report = p.report(self.ledger, emissions, withheld, self.refs, self.known)
        json.dumps(report, sort_keys=True, allow_nan=False)
        return report

    def test_exact_readings_are_exact_in_every_arm(self):
        report = self.run_report()
        scopes = ("", *("_" + x for x in p.LAYOUTS))
        self.assertEqual(set(report["against_png"]), {a + s for a in p.ARMS[1:] for s in scopes})
        for arm in p.ARMS:
            group, ledger = report["groups"][arm], report["ledger"][arm]
            self.assertEqual((group["words"]["reference"], group["words"]["exact"]), (1889, 1889))
            self.assertEqual((group["kinds"]["numeric_exact"], group["pages"]["positioned_exact"]), (408, 48))
            self.assertEqual((ledger["counts"]["exact_pages"], ledger["counts"]["silent_pages"],
                              ledger["counts"]["referred_pages"], ledger["withheld_pages"]), (48, 0, 0, 0))
            self.assertEqual(sum(report["groups"][arm + "_" + x]["words"]["reference"] for x in p.LAYOUTS), 1889)
        for arm in p.ARMS[1:]:
            paired = report["against_png"][arm]
            self.assertEqual((paired["word_both"], paired["word_lost"], paired["word_gained"], paired["digit_both"],
                              paired["line_both"], paired["page_both"]), (1889, 0, 0, 408, 540, 48))
            self.assertEqual(sum(report["against_png"][arm + "_" + x]["word_both"] for x in p.LAYOUTS), 1889)

    def test_a_fault_is_charged_only_to_its_own_arm(self):
        scan, noise, png = p.ARMS.index("scan"), p.ARMS.index("noise"), p.ARMS.index("png")
        n = len(p.ARMS)

        def change(emissions, withheld):
            row, word = next((row, w) for row in emissions[0 * n + scan] for w in row["words"]
                             if w["text"].isascii() and w["text"][0] == "0")
            word["text"] = word["text"][1:]
            row["text"] = " ".join(w["text"] for w in row["words"])
            emissions[1 * n + noise], withheld[1 * n + noise] = [], True
            self.ledger[1 * n + noise]["error"] = "no_lines"
            row = emissions[2 * n + png][0]
            row["words"][0]["text"] += "x"
            row["text"] = " ".join(w["text"] for w in row["words"])

        self.addCleanup(self.ledger[1 * n + noise].update, error=None)
        report = self.run_report(change)
        lost = len(formats.flatten(self.ledger[1 * n + noise]["gold"]))
        counts = {arm: report["ledger"][arm]["counts"] for arm in p.ARMS}
        self.assertEqual([counts[a]["exact_pages"] for a in p.ARMS], [47, 48, 48, 47, 48, 47])
        self.assertEqual([counts[a]["silent_pages"] for a in p.ARMS], [0, 0, 0, 1, 0, 1])
        self.assertEqual([report["ledger"][a]["withheld_pages"] for a in p.ARMS], [0, 0, 0, 1, 0, 0])
        self.assertEqual(report["ledger"]["scan"]["numeric"]["silent_zero_loss_fields"], 1)
        self.assertEqual(report["groups"]["noise"]["pages"]["withheld"], 1)
        paired = report["against_png"]
        self.assertEqual((paired["scan"]["word_lost"], paired["scan"]["digit_lost"], paired["scan"]["page_lost"],
                          paired["scan"]["word_gained"], paired["scan"]["page_gained"]), (1, 1, 1, 1, 1))
        self.assertEqual((paired["noise"]["word_lost"], paired["noise"]["page_lost"], paired["noise"]["word_gained"]),
                         (lost, 1, 1))
        self.assertEqual((paired["blur"]["word_lost"], paired["blur"]["word_gained"], paired["blur"]["word_neither"]),
                         (0, 1, 0))
        self.assertEqual(paired["scan_memo"]["word_lost"] + paired["scan_form"]["word_gained"], 2)

    def test_a_reading_on_a_withheld_page_stops_scoring(self):
        def change(emissions, withheld):
            withheld[0] = True

        with self.assertRaisesRegex(ValueError, "withheld"):
            self.run_report(change)


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_every_arm_stages_every_line_and_rebuilds_identically(self):
        nonces = ["%032x" % i for i in range(p.PAGES * len(p.ARMS))]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), len(refs), meta["errors"], meta["version"], meta["arms"]),
                         (288, 48, {}, "pages107-1", list(p.ARMS)))
        self.assertEqual([page["format"] for page in ledger[:6]], list(p.ARMS))
        self.assertEqual([page["container"] for page in ledger[:6]], ["png", "jpeg", "png", "png", "png", "jpeg"])
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["rendered"], stats["gold_lines"], stats["bands"],
                              stats["complete"], stats["words"]), (48, 48, 540, 540, 48, 1889), arm)
            self.assertEqual(stats["changed_from_original"] == 0, arm == "png", arm)
        self.assertEqual(meta["reference_words"], {"lexicon": 288, "new": 1193, "numeric": 408})
        self.assertEqual(meta["unique_inputs"], sum(k.startswith("inputs/") for k in files) - 1)
        self.assertEqual(sum(k.startswith("originals/") for k in files), 288)
        for page, quality in ((ledger[1], 48), (ledger[5], 60), (ledger[6 * 47 + 1], 48), (ledger[6 * 47 + 5], 60)):
            with Image.open(BytesIO(files[f"originals/{page['original_sha256']}.jpeg"])) as stored:
                check = BytesIO()
                Image.new("L", (8, 8)).save(check, "JPEG", quality=quality)
                with Image.open(check) as wanted:
                    self.assertEqual(stored.quantization, wanted.quantization, quality)
                self.assertEqual((stored.mode, stored.size, len(stored.getexif())), ("L", (p.W, p.H), 0))
        self.assertEqual([p.ARMS[i % 6] for i in (1, 5)], ["jpeg48", "scan"])
        with self.assertRaisesRegex(ValueError, "occurrence"):
            p.build(None, nonces[:-1])


if __name__ == "__main__":
    unittest.main()
