"""Checks for the Pages 110 steepness measure, its three locked page referrals and the accounting."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import statistics
import unittest

from PIL import Image, ImageDraw, ImageFilter

import pages104 as base
import pages109 as earlier
import pages110 as p
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"
N = len(p.ARMS)
BLURS = ("blur065", "blur075", "blur085", "blur095", "blur105")


def png(image):
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class Measure(unittest.TestCase):
    def test_rule_constants_match_the_protocol(self):
        self.assertEqual(p.ARMS, ("png", *BLURS, "jpeg48", "noise", "scan06", "scan08"))
        self.assertEqual(list(p.RADII.values()), [0.65, 0.75, 0.85, 0.95, 1.05])
        self.assertEqual((p.SCANS, p.THRESHOLDS, p.OLD, p.POLICIES, p.INK, p.PAPER),
                         (dict(scan06=0.6, scan08=0.8), dict(tight=493, wide=565), 503,
                          ("none", "old", "tight", "wide"), 96, 224))
        self.assertFalse(set(p.RADII.values()) & {0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.6})

    def test_steepness_of_a_known_crop(self):
        crop = Image.new("L", (1000, 40), 250)
        ImageDraw.Draw(crop).rectangle((100, 5, 599, 34), fill=10)
        # The two horizontal edges of 500 pixels each are far more than 0.1% of the 39,000 pairs down the crop.
        self.assertEqual(p.steepness(png(crop)), 1000 * 240 // (250 - 10))
        self.assertLess(p.steepness(png(crop.filter(ImageFilter.GaussianBlur(2)))), 400)
        faint = crop.point([120 + v // 4 for v in range(256)])
        self.assertAlmostEqual(p.steepness(png(faint)), 1000, delta=20)
        self.assertEqual(p.steepness(png(Image.new("L", (50, 20), 255))), 0)

    def test_steepness_takes_the_steeper_direction_and_the_darkest_pixel(self):
        tall = Image.new("L", (400, 40), 240)
        ImageDraw.Draw(tall).rectangle((100, 0, 199, 39), fill=40)
        # Only vertical edges: 80 steps across among 15,960 pairs, and none down. Paper is the median.
        self.assertEqual(p.steepness(png(tall)), 1000)
        wide = tall.filter(ImageFilter.BoxBlur((3, 0)))
        ImageDraw.Draw(wide).line((0, 20, 399, 20), fill=40)
        # The blurred vertical edges are shallow; the crisp line across the crop sets the measure.
        self.assertEqual(p.steepness(png(wide)), 1000)
        spot = tall.copy()
        spot.putpixel((5, 5), 0)
        # One darker pixel widens the span from 200 to 240 and is far too rare to move the 99.9th percentile.
        self.assertEqual(p.steepness(png(spot)), 1000 * 200 // 240)
        spot.putpixel((5, 5), 10)
        # 200,000 / 230 is 869.57: the measure rounds down.
        self.assertEqual(p.steepness(png(spot)), 869)
        # The old measure uses the first percentile and does not move.
        self.assertEqual(earlier.sharpness(png(spot)), earlier.sharpness(png(tall)))

    def test_bold_and_regular_type_score_alike_at_the_same_blur(self):
        formats.preflight()
        marks = {}
        for index in (0, 12, 24, 36):
            spec = p.design(index)
            image, gold = base.compose(spec)
            soft = image.filter(ImageFilter.GaussianBlur(0.9))
            crops = [png(soft.crop((0, row["box"][1] - 6, p.W, row["box"][3] + 6))) for row in gold]
            marks[spec["face"], spec["weight"]] = (statistics.median(map(p.steepness, crops)),
                                                   statistics.median(map(earlier.sharpness, crops)))
        self.assertEqual(len(marks), 4)
        new, old = [m[0] for m in marks.values()], [m[1] for m in marks.values()]
        # The old measure separates the weights by more than the new one separates all four styles.
        self.assertLess(max(new) - min(new), 30)
        self.assertGreater(max(old) - min(old), 60)
        self.assertGreater(min(marks[face, "Regular"][1] - marks[face, "Bold"][1] for face in ("Sans", "Serif")), 40)
        self.assertLess(max(abs(marks[face, "Regular"][0] - marks[face, "Bold"][0]) for face in ("Sans", "Serif")), 10)

    def test_steepness_falls_with_every_step_of_blur_on_a_real_line(self):
        formats.preflight()
        image, gold = base.compose(p.design(0))
        box = gold[2]["box"]
        marks = {}
        for arm, raster, _ in p.captures(image, 0):
            marks[arm] = p.steepness(png(raster.crop((0, box[1] - 10, p.W, box[3] + 10))))
        ordered = [marks[a] for a in ("png", *BLURS)]
        self.assertEqual(ordered, sorted(ordered, reverse=True))
        self.assertEqual(len(set(ordered)), 6)
        self.assertGreater(min(marks["png"], marks["jpeg48"], marks["noise"]), 900)
        self.assertGreater(marks["blur065"], p.THRESHOLDS["wide"])
        self.assertLess(marks["blur105"], p.THRESHOLDS["tight"])

    def test_decisions_apply_each_threshold_and_spare_a_page_with_no_crop(self):
        self.assertEqual(p.decisions(None, None), dict(none=False, old=False, tight=False, wide=False))
        self.assertEqual(p.decisions(503, 565), dict(none=False, old=False, tight=False, wide=False))
        self.assertEqual(p.decisions(502.5, 564.5), dict(none=False, old=True, tight=False, wide=True))
        self.assertEqual(p.decisions(900, 492.5), dict(none=False, old=False, tight=True, wide=True))
        self.assertEqual(list(p.decisions(1, 1)), list(p.POLICIES))

    def test_captures_follow_the_earlier_recipes_with_new_noise_seeds(self):
        formats.preflight()
        image = base.compose(p.design(1))[0]
        new = {a: r for a, r, _ in p.captures(image, 1)}
        old = {a: r for a, r, _ in earlier.captures(image, 1)}
        self.assertEqual(list(new), list(p.ARMS))
        self.assertEqual([q for _, _, q in p.captures(image, 1)], [None] * 6 + [48, None, 60, 60])
        self.assertEqual(new["png"].tobytes(), image.tobytes())
        self.assertEqual(new["jpeg48"].tobytes(), image.tobytes())
        for arm, radius in p.RADII.items():
            self.assertEqual(new[arm].tobytes(), image.filter(ImageFilter.GaussianBlur(radius)).tobytes())
        self.assertNotEqual(new["noise"].tobytes(), old["noise"].tobytes())
        self.assertNotEqual(new["scan08"].tobytes(), old["scan"].tobytes())
        self.assertNotEqual(new["scan06"].tobytes(), new["scan08"].tobytes())
        for arm, radius in (("scan06", 0.6), ("scan08", 0.8)):
            soft = earlier.weak(image).filter(ImageFilter.GaussianBlur(radius))
            self.assertEqual(new[arm].tobytes(), p.noisy(soft, 1, 16, arm).tobytes())
            difference = [a - b for a, b in zip(new[arm].tobytes(), soft.tobytes())]
            self.assertEqual((min(difference), max(difference)), (-16, 16))


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.known = base.lexicon()
        cls.ledger, cls.refs = [], []
        # (old sharpness, new steepness) for page 0 of each arm; each later page is one lower.
        level = dict(png=(940, 1000), blur065=(700, 660), blur075=(640, 590), blur085=(560, 520), blur095=(520, 480),
                     blur105=(470, 400), jpeg48=(930, 1000), noise=(950, 1000), scan06=(700, 640), scan08=(620, 530))
        for index in range(p.PAGES):
            spec = p.design(index)
            gold = base.compose(spec)[1]
            cls.refs.append(p.reference(spec, gold))
            for arm in p.ARMS:
                sharp, steep = (v - index for v in level[arm])
                cls.ledger.append(dict(index=index, layout=spec["layout"], face=spec["face"], weight=spec["weight"],
                                       format=arm, gold=gold, error=None, page_sharpness=sharp,
                                       page_steepness=steep, referred=p.decisions(sharp, steep)))
        # Pages referred in each arm by (old, tight, wide) under those levels.
        cls.referred = dict(png=(0, 0, 0), blur065=(0, 0, 0), blur075=(0, 0, 22), blur085=(0, 20, 48),
                            blur095=(30, 48, 48), blur105=(48, 48, 48), jpeg48=(0, 0, 0), noise=(0, 0, 0),
                            scan06=(0, 0, 0), scan08=(0, 10, 48))

    def run_report(self, change=lambda emissions: None):
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        change(emissions)
        report = p.report(self.ledger, emissions, [False] * len(emissions), self.refs, self.known)
        self.assertNotIn("pages110-", json.dumps(report, sort_keys=True, allow_nan=False))
        return report

    def test_new_pages_keep_the_grid_and_repeat_no_earlier_page(self):
        seen = {tuple(w for r in module.design(i)["rows"] for c in r["cells"] for w in c["words"])
                for module in (base, earlier) for i in range(p.PAGES)}
        numbers = 0
        for index in range(p.PAGES):
            spec, old = p.design(index), base.design(index)
            self.assertEqual(spec, p.design(index))
            self.assertEqual([spec[k] for k in ("layout", "face", "weight", "draw")],
                             [old[k] for k in ("layout", "face", "weight", "draw")])
            words = tuple(w for r in spec["rows"] for c in r["cells"] for w in c["words"])
            self.assertNotIn(words, seen)
            numeric = [w for w in words if base.numeric(w)]
            self.assertTrue(all(set(w) <= set(base.EN + ",./-") or set(w) <= set(base.BN + ",./-") for w in numeric))
            numbers += len(numeric)
        self.assertEqual(numbers, 408)
        self.assertEqual([r["id"] for r in self.refs[:2]], ["pages110-00", "pages110-01"])

    def test_exact_readings_cost_only_the_referred_pages(self):
        ledger = self.run_report()["ledger"]
        self.assertEqual(set(ledger), set(p.ARMS) | {"ranking"})
        for arm in p.ARMS:
            entry = ledger[arm]
            self.assertEqual(set(entry), {"outcomes", "styles", "page_sharpness", "page_steepness", "ranking",
                                          *p.POLICIES, *(q + "_" + x for q in p.POLICIES for x in p.LAYOUTS)})
            self.assertEqual(set(entry["outcomes"]), set(p.POLICIES))
            for measure in ("page_sharpness", "page_steepness"):
                self.assertEqual(entry[measure]["high"] - entry[measure]["low"], 47)
                self.assertEqual(entry[measure]["median"], entry[measure]["low"] + 23.5)
            self.assertEqual(set(entry["styles"]), {"Sans Regular", "Sans Bold", "Serif Regular", "Serif Bold"})
            for style in entry["styles"].values():
                self.assertEqual((style["pages"], style["error"], style["complete"]), (12, 0, 12))
            for policy, count in zip(p.POLICIES, (0, *self.referred[arm]), strict=True):
                table, counts = entry["outcomes"][policy], entry[policy]["counts"]
                self.assertEqual({k: v for k, v in table.items() if v},
                                 {k: v for k, v in dict(pages=48, referred_clean=count, referred_complete=count,
                                                        automatic_clean=48 - count,
                                                        automatic_complete=48 - count).items() if v}, (arm, policy))
                self.assertEqual((counts["referred_pages"], counts["exact_pages"], counts["raw_exact_pages"],
                                  counts["silent_pages"]), (count, 48 - count, 48, 0), (arm, policy))
                self.assertEqual(sum(entry[policy + "_" + x]["counts"]["referred_pages"] for x in p.LAYOUTS), count)
                if policy != "none":
                    self.assertEqual(sum(s["referred_" + policy] for s in entry["styles"].values()), count)
            self.assertNotIn("referred_none", next(iter(entry["styles"].values())))
        for measure in ("sharpness", "steepness"):
            self.assertEqual(ledger["ranking"][measure], dict(pages=480, with_error=0, without_error=480,
                                                              error_page_scores_lower=None))

    def test_an_error_is_covered_only_by_the_rules_that_referred_its_page(self):
        arms = {a: i for i, a in enumerate(p.ARMS)}
        planted = ((0, "blur085"), (40, "blur085"), (0, "blur095"), (0, "scan08"), (5, "blur065"))

        def change(emissions):
            for page, arm in planted:
                lines = emissions[page * N + arms[arm]]
                row, word = next((row, w) for row in lines for w in row["words"]
                                 if w["text"].isascii() and w["text"][0] == "0")
                word["text"] = word["text"][1:]
                row["text"] = " ".join(w["text"] for w in row["words"])

        ledger = self.run_report(change)["ledger"]
        # blur085: page 0 has steepness 520 and page 40 has 480; old sharpness 560 and 520 refer neither.
        tables = ledger["blur085"]["outcomes"]
        self.assertEqual((tables["old"]["automatic_error"], tables["old"]["referred_error"]), (2, 0))
        self.assertEqual((tables["tight"]["automatic_error"], tables["tight"]["referred_error"]), (1, 1))
        self.assertEqual((tables["wide"]["automatic_error"], tables["wide"]["referred_error"]), (0, 2))
        self.assertEqual((tables["tight"]["referred_clean"], tables["tight"]["referred_complete"],
                          tables["tight"]["automatic_complete"]), (19, 19, 27))
        expected = dict(blur085=(2, 2, 1, 0), blur095=(1, 1, 0, 0), scan08=(1, 1, 1, 0), blur065=(1, 1, 1, 1),
                        png=(0, 0, 0, 0))
        for arm, silent in expected.items():
            self.assertEqual(tuple(ledger[arm][q]["counts"]["silent_pages"] for q in p.POLICIES), silent, arm)
            self.assertEqual(ledger[arm]["none"]["numeric"]["raw_error_fields"], silent[0], arm)
        styles = ledger["blur085"]["styles"]
        self.assertEqual(sum(s["error"] for s in styles.values()), 2)
        self.assertEqual(sum(s["complete"] for s in styles.values()), 46)
        for measure, key in (("sharpness", "page_sharpness"), ("steepness", "page_steepness")):
            ranking = ledger["ranking"][measure]
            self.assertEqual((ranking["pages"], ranking["with_error"], ranking["without_error"]), (480, 5, 475))
            marks = [(pg[key], (pg["index"], pg["format"]) in planted) for pg in self.ledger]
            wins = sum((b < g) + (b == g) / 2 for b, e in marks if e for g, f in marks if not f)
            self.assertAlmostEqual(ranking["error_page_scores_lower"], wins / (5 * 475))
        within = ledger["blur085"]["ranking"]["steepness"]
        self.assertEqual((within["pages"], within["with_error"]), (48, 2))
        # Page 0 is the steepest page of its arm. Page 40 is below clean pages 1 to 39: 39 of 2 x 46 pairs.
        self.assertAlmostEqual(within["error_page_scores_lower"], 39 / 92)
        self.assertIsNone(ledger["png"]["ranking"]["steepness"]["error_page_scores_lower"])

    def test_recognition_counts_words_pages_and_numbers_for_each_arm(self):
        arms = {a: i for i, a in enumerate(p.ARMS)}
        words = sum(len(row["words"]) for ref in self.refs for row in ref["lines"])

        def change(emissions):
            lines = emissions[0 * N + arms["blur085"]]
            row, word = next((row, w) for row in lines for w in row["words"]
                             if w["text"].isascii() and w["text"][0] == "0")
            word["text"] = word["text"][1:]
            row["text"] = " ".join(w["text"] for w in row["words"])

        clean, changed = self.run_report(), self.run_report(change)
        self.assertEqual(set(clean), {"groups", "against_png", "ledger"})
        for arm in p.ARMS:
            for report, lost in ((clean, 0), (changed, int(arm == "blur085"))):
                group = report["groups"][arm]
                self.assertEqual((group["pages"]["pages"], group["pages"]["positioned_exact"],
                                  group["pages"]["text_exact"], group["pages"]["withheld"]),
                                 (48, 48 - lost, 48 - lost, 0), arm)
                self.assertEqual((group["kinds"]["numeric_words"], group["kinds"]["numeric_exact"]),
                                 (408, 408 - lost), arm)
                self.assertEqual(sum(group["kinds"][k + "_words"] for k in ("numeric", "lexicon", "new")), words)
                self.assertEqual(sum(group["kinds"][k + "_exact"] for k in ("numeric", "lexicon", "new")),
                                 words - lost)
                self.assertEqual(sum(report["groups"][arm + "_" + x]["pages"]["pages"] for x in p.LAYOUTS), 48)
                if arm != "png":
                    paired = report["against_png"][arm]
                    self.assertEqual((paired["word_both"], paired["word_lost"], paired["word_gained"],
                                      paired["page_lost"], paired["digit_lost"], paired["line_lost"]),
                                     (words - lost, lost, 0, lost, lost, lost), arm)
                    self.assertEqual(paired["digit_both"] + paired["digit_lost"], 408)

    def test_a_withheld_page_counts_as_an_error_and_keeps_its_referral(self):
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        arms = {a: i for i, a in enumerate(p.ARMS)}
        held = [False] * len(emissions)
        for page, arm in ((3, "blur105"), (3, "png")):
            held[page * N + arms[arm]] = True
            emissions[page * N + arms[arm]] = []
        ledger = p.report(self.ledger, emissions, held, self.refs, self.known)["ledger"]
        self.assertEqual(ledger["blur105"]["outcomes"]["wide"]["referred_error"], 1)
        self.assertEqual(ledger["png"]["outcomes"]["wide"]["automatic_error"], 1)
        for arm in ("blur105", "png"):
            for policy in p.POLICIES:
                self.assertEqual(ledger[arm][policy]["withheld_pages"], 1)


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_the_stage_locks_both_measures_and_every_referral_before_any_reading(self):
        nonces = ["%032x" % i for i in range(p.PAGES * N)]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), meta["errors"], meta["version"], meta["thresholds"], meta["arms"]),
                         (48 * N, {}, "pages110-1", dict(tight=493, wide=565, old=503), list(p.ARMS)))
        self.assertEqual(meta["scripts"]["pages109.py"], p.PINS["pages109.py"])
        rows = [json.loads(line) for line in files["pages.jsonl"].splitlines()]
        keys = ("sharpness", "steepness", "page_sharpness", "page_steepness", "referred")
        for page, row in zip(ledger, rows, strict=True):
            self.assertEqual([row[k] for k in keys], [page[k] for k in keys])
            crops = [files["inputs/" + band["id"] + ".png"] for band in page["bands"]]
            self.assertEqual([p.steepness(raw) for raw in crops], page["steepness"])
            self.assertEqual([earlier.sharpness(raw) for raw in crops], page["sharpness"])
            for measure in ("sharpness", "steepness"):
                ranked, half = sorted(page[measure]), len(crops) // 2
                middle = ranked[half] if len(crops) % 2 else (ranked[half - 1] + ranked[half]) / 2
                self.assertEqual(page["page_" + measure], middle)
            self.assertEqual(page["referred"], dict(none=False, old=page["page_sharpness"] < 503,
                                                    tight=page["page_steepness"] < 493,
                                                    wide=page["page_steepness"] < 565))
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["rendered"], stats["gold_lines"]), (48, 48, 540), arm)
            for policy in p.POLICIES[1:]:
                self.assertEqual(stats.get("referred_" + policy, 0),
                                 sum(pg["referred"][policy] for pg in ledger if pg["format"] == arm))
        for policy in p.POLICIES[1:]:
            self.assertEqual(meta["preparation"]["png"].get("referred_" + policy, 0), 0)
            self.assertEqual(meta["preparation"]["blur105"]["referred_" + policy], 48)
        manifest = [json.loads(line) for line in files["inputs/manifest.jsonl"].splitlines()]
        self.assertTrue(all(set(item) == {"id", "image_sha256", "img", "width", "height"} for item in manifest))


if __name__ == "__main__":
    unittest.main()
