"""Checks for the Pages 109 sharpness measure, its locked page referral and the accounting."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import unittest

from PIL import Image, ImageDraw, ImageFilter

import pages104 as base
import pages107 as earlier
import pages109 as p
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"
N = len(p.ARMS)


def png(image):
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class Measure(unittest.TestCase):
    def test_rule_constants_match_the_protocol(self):
        self.assertEqual(p.ARMS, ("png", "blur05", "blur07", "blur09", "blur11", "blur13", "jpeg48", "noise", "scan"))
        self.assertEqual(list(p.RADII.values()), [0.5, 0.7, 0.9, 1.1, 1.3])
        self.assertEqual((p.THRESHOLD, p.POLICIES, p.INK, p.PAPER), (503, ("none", "sharpness"), 96, 224))
        self.assertFalse(set(p.RADII.values()) & {0.4, 0.6, 0.8, 1.0, 1.2, 1.6})

    def test_percentile_is_the_smallest_level_reaching_the_share(self):
        histogram = [0] * 256
        histogram[10], histogram[200] = 990, 10
        self.assertEqual([p.percentile(histogram, q) for q in (0.01, 0.5, 0.99, 0.991, 1)], [10, 10, 10, 200, 200])
        self.assertEqual(p.percentile([5, 0, 0, 5], 0.5), 0)
        self.assertEqual(p.percentile([5, 0, 0, 5], 0.51), 3)

    def test_sharpness_of_a_known_crop(self):
        crop = Image.new("L", (1000, 40), 250)
        ImageDraw.Draw(crop).rectangle((100, 5, 599, 34), fill=10)
        # Two vertical edges of 30 pixels each among 39,960 neighbour pairs: more than 0.1% of them step by 240.
        self.assertEqual(p.sharpness(png(crop)), 1000 * 240 // (250 - 10))
        soft = crop.filter(ImageFilter.GaussianBlur(2))
        self.assertLess(p.sharpness(png(soft)), 400)
        faint = crop.point([120 + v // 4 for v in range(256)])
        self.assertAlmostEqual(p.sharpness(png(faint)), 1000, delta=20)
        self.assertEqual(p.sharpness(png(Image.new("L", (50, 20), 255))), 0)

    def test_sharpness_falls_with_every_step_of_blur_on_a_real_line(self):
        formats.preflight()
        image, gold = base.compose(p.design(0))
        box = gold[2]["box"]
        marks = {}
        for arm, raster, _ in p.captures(image, 0):
            marks[arm] = p.sharpness(png(raster.crop((0, box[1] - 10, p.W, box[3] + 10))))
        ordered = [marks[a] for a in ("png", "blur05", "blur07", "blur09", "blur11", "blur13")]
        self.assertEqual(ordered, sorted(ordered, reverse=True))
        self.assertEqual(len(set(ordered)), 6)
        self.assertGreater(min(marks["png"], marks["jpeg48"], marks["noise"]), 850)
        self.assertGreater(marks["blur05"], p.THRESHOLD)
        self.assertLess(marks["blur13"], p.THRESHOLD)

    def test_captures_follow_the_earlier_recipes_with_a_new_noise_seed(self):
        formats.preflight()
        image = base.compose(p.design(1))[0]
        new = {a: r for a, r, _ in p.captures(image, 1)}
        old = {a: r for a, r, _ in earlier.captures(image, 1)}
        self.assertEqual([q for _, _, q in p.captures(image, 1)], [None] * 6 + [48, None, 60])
        self.assertEqual(new["png"].tobytes(), image.tobytes())
        self.assertEqual(new["jpeg48"].tobytes(), image.tobytes())
        for arm, radius in p.RADII.items():
            self.assertEqual(new[arm].tobytes(), image.filter(ImageFilter.GaussianBlur(radius)).tobytes())
        self.assertNotEqual(new["noise"].tobytes(), old["noise"].tobytes())
        self.assertNotEqual(new["scan"].tobytes(), old["scan"].tobytes())
        self.assertEqual(new["scan"].tobytes(), p.noisy(p.blurred(p.weak(image), 0.8), 1, 16, "scan").tobytes())
        self.assertEqual(p.weak(image).tobytes(), earlier.weak(image).tobytes())


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.known = base.lexicon()
        cls.ledger, cls.refs = [], []
        level = dict(png=940, blur05=750, blur07=620, blur09=510, blur11=420, blur13=360, jpeg48=930, noise=950,
                     scan=620)
        for index in range(p.PAGES):
            spec = p.design(index)
            gold = base.compose(spec)[1]
            cls.refs.append(p.reference(spec, gold))
            for arm in p.ARMS:
                mark = level[arm] - index
                cls.ledger.append(dict(index=index, layout=spec["layout"], format=arm, gold=gold, error=None,
                                       page_sharpness=mark, referred=mark < p.THRESHOLD))

    def run_report(self, change=lambda emissions: None):
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        change(emissions)
        report = p.report(self.ledger, emissions, [False] * len(emissions), self.refs, self.known)
        self.assertNotIn("pages109-", json.dumps(report, sort_keys=True, allow_nan=False))
        return report

    def test_new_pages_keep_the_grid_and_repeat_no_earlier_page(self):
        earlier_pages = {tuple(w for r in base.design(i)["rows"] for c in r["cells"] for w in c["words"])
                         for i in range(p.PAGES)}
        numbers = 0
        for index in range(p.PAGES):
            spec, old = p.design(index), base.design(index)
            self.assertEqual(spec, p.design(index))
            self.assertEqual([spec[k] for k in ("layout", "face", "weight", "draw")],
                             [old[k] for k in ("layout", "face", "weight", "draw")])
            words = tuple(w for r in spec["rows"] for c in r["cells"] for w in c["words"])
            self.assertNotIn(words, earlier_pages)
            numeric = [w for w in words if base.numeric(w)]
            self.assertTrue(all(set(w) <= set(base.EN + ",./-") or set(w) <= set(base.BN + ",./-") for w in numeric))
            numbers += len(numeric)
        self.assertEqual(numbers, 408)
        self.assertEqual([r["id"] for r in self.refs[:2]], ["pages109-00", "pages109-01"])

    def test_exact_readings_cost_only_the_referred_pages(self):
        ledger = self.run_report()["ledger"]
        self.assertEqual(set(ledger), set(p.ARMS) | {"ranking"})
        referred = dict(png=0, blur05=0, blur07=0, blur09=40, blur11=48, blur13=48, jpeg48=0, noise=0, scan=0)
        for arm in p.ARMS:
            entry = ledger[arm]
            self.assertEqual(set(entry), {"outcomes", "page_sharpness", *p.POLICIES,
                                          *(q + "_" + x for q in p.POLICIES for x in p.LAYOUTS)})
            self.assertEqual(entry["page_sharpness"]["high"] - entry["page_sharpness"]["low"], 47)
            self.assertEqual((entry["outcomes"]["pages"], entry["outcomes"]["referred_clean"],
                              entry["outcomes"]["automatic_clean"], entry["outcomes"]["referred_complete"]),
                             (48, referred[arm], 48 - referred[arm], referred[arm]), arm)
            none, rule = entry["none"]["counts"], entry["sharpness"]["counts"]
            self.assertEqual((none["referred_pages"], none["exact_pages"], none["silent_pages"]), (0, 48, 0))
            self.assertEqual((rule["referred_pages"], rule["exact_pages"], rule["raw_exact_pages"],
                              rule["silent_pages"]), (referred[arm], 48 - referred[arm], 48, 0), arm)
            self.assertEqual(sum(entry["sharpness_" + x]["counts"]["referred_pages"] for x in p.LAYOUTS), referred[arm])
        self.assertEqual(ledger["ranking"], dict(pages=432, with_error=0, without_error=432,
                                                 error_page_is_less_sharp=None))

    def test_an_error_on_a_referred_page_is_covered_and_elsewhere_stays_silent(self):
        arms = {a: i for i, a in enumerate(p.ARMS)}

        def change(emissions):
            for page, arm in ((0, "blur11"), (0, "blur07"), (5, "blur13")):
                lines = emissions[page * N + arms[arm]]
                row, word = next((row, w) for row in lines for w in row["words"]
                                 if w["text"].isascii() and w["text"][0] == "0")
                word["text"] = word["text"][1:]
                row["text"] = " ".join(w["text"] for w in row["words"])

        ledger = self.run_report(change)["ledger"]
        self.assertEqual({k: v for k, v in ledger["blur11"]["outcomes"].items() if v},
                         dict(pages=48, referred_error=1, referred_clean=47, referred_complete=47))
        self.assertEqual({k: v for k, v in ledger["blur07"]["outcomes"].items() if v},
                         dict(pages=48, automatic_error=1, automatic_clean=47))
        for arm, none, rule in (("blur11", 1, 0), ("blur13", 1, 0), ("blur07", 1, 1), ("png", 0, 0)):
            self.assertEqual((ledger[arm]["none"]["counts"]["silent_pages"],
                              ledger[arm]["sharpness"]["counts"]["silent_pages"]), (none, rule), arm)
            self.assertEqual(ledger[arm]["none"]["numeric"]["raw_error_fields"], none, arm)
        ranking = ledger["ranking"]
        self.assertEqual((ranking["pages"], ranking["with_error"], ranking["without_error"]), (432, 3, 429))
        marks = [(pg["page_sharpness"], (pg["index"], pg["format"]) in {(0, "blur11"), (0, "blur07"), (5, "blur13")})
                 for pg in self.ledger]
        wins = sum((b < g) + (b == g) / 2 for b, e in marks if e for g, f in marks if not f)
        self.assertAlmostEqual(ranking["error_page_is_less_sharp"], wins / (3 * 429))
        self.assertGreater(ranking["error_page_is_less_sharp"], 0.5)


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_the_stage_locks_sharpness_and_referral_before_any_reading(self):
        nonces = ["%032x" % i for i in range(p.PAGES * N)]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), meta["errors"], meta["version"], meta["threshold"], meta["arms"]),
                         (48 * N, {}, "pages109-1", 503, list(p.ARMS)))
        rows = [json.loads(line) for line in files["pages.jsonl"].splitlines()]
        for page, row in zip(ledger, rows, strict=True):
            self.assertEqual((row["sharpness"], row["page_sharpness"], row["referred"]),
                             (page["sharpness"], page["page_sharpness"], page["referred"]))
            self.assertEqual(len(page["sharpness"]), len(page["bands"]))
            marks = [p.sharpness(files["inputs/" + band["id"] + ".png"]) for band in page["bands"]]
            self.assertEqual(marks, page["sharpness"])
            ranked, half = sorted(marks), len(marks) // 2
            middle = ranked[half] if len(marks) % 2 else (ranked[half - 1] + ranked[half]) / 2
            self.assertEqual((page["page_sharpness"], page["referred"]), (middle, middle < 503))
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["rendered"], stats["gold_lines"]), (48, 48, 540), arm)
            self.assertEqual(stats.get("referred", 0), sum(pg["referred"] for pg in ledger if pg["format"] == arm))
        self.assertEqual(meta["preparation"]["png"].get("referred", 0), 0)
        self.assertEqual(meta["preparation"]["blur13"]["referred"], 48)
        manifest = [json.loads(line) for line in files["inputs/manifest.jsonl"].splitlines()]
        self.assertTrue(all(set(item) == {"id", "image_sha256", "img", "width", "height"} for item in manifest))


if __name__ == "__main__":
    unittest.main()
