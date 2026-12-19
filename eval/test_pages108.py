"""Checks for the seven Pages 108 blur arms and their accounting by size and typeface."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from PIL import ImageChops, ImageFilter

import pages104 as base
import pages107 as earlier
import pages108 as p
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"
N = len(p.ARMS)


class Captures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.images = {i: base.compose(base.design(i))[0] for i in (0, 3)}

    def test_arms_are_the_original_and_six_fixed_radii(self):
        self.assertEqual(p.ARMS, ("png", "blur04", "blur06", "blur08", "blur10", "blur12", "blur16"))
        self.assertEqual(list(p.RADII.values()), [0.4, 0.6, 0.8, 1.0, 1.2, 1.6])
        self.assertEqual(p.BANDS, ((26, 29), (30, 33), (34, 40)))
        for index, image in self.images.items():
            arms = list(p.captures(image, index))
            self.assertEqual([(a, q) for a, _, q in arms], [(a, None) for a in p.ARMS])
            self.assertEqual(arms[0][1].tobytes(), image.tobytes())
            harm = []
            for (arm, raster, _), radius in zip(arms[1:], p.RADII.values(), strict=True):
                self.assertEqual(raster.tobytes(), image.filter(ImageFilter.GaussianBlur(radius)).tobytes(), arm)
                self.assertEqual((raster.mode, raster.size), ("L", (p.W, p.H)))
                harm.append(sum(i * n for i, n in enumerate(ImageChops.difference(image, raster).histogram())))
            self.assertEqual(harm, sorted(harm))
            self.assertEqual(len(set(harm)), 6)
            repeat = dict((a, r) for a, r, _ in earlier.captures(image, index))["blur"]
            self.assertEqual(dict((a, r) for a, r, _ in arms)["blur12"].tobytes(), repeat.tobytes())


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

    def run_report(self, change=lambda emissions: None):
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        change(emissions)
        report = p.report(self.ledger, emissions, [False] * len(emissions), self.refs, self.known)
        json.dumps(report, sort_keys=True, allow_nan=False)
        return report

    def test_exact_readings_fill_every_arm_band_and_typeface(self):
        report = self.run_report()
        sizes = [row["size"] for i in range(p.PAGES) for row in base.design(i)["rows"]
                 for part in row["cells"] for _ in part["words"]]
        bands = {f"size_{a}_{b}": sum(a <= s <= b for s in sizes) for a, b in p.BANDS}
        self.assertEqual(sum(bands.values()), 1889)
        self.assertTrue(all(bands.values()))
        faces = [f"{f}_{w}" for f in base.FACES for w in base.WEIGHTS]
        for arm in p.ARMS:
            table = report["styles"][arm]
            self.assertEqual(set(table), set(bands) | set(faces) | {f"{b}_{f}" for b in bands for f in faces})
            self.assertEqual({k: table[k]["words"] for k in bands}, bands)
            self.assertEqual(sum(table[k]["words"] for k in faces), 1889)
            self.assertTrue(all(v["words"] == v["exact"] for v in table.values()))
            for band in bands:
                self.assertEqual(sum(table[f"{band}_{f}"]["words"] for f in faces), bands[band])
            self.assertEqual(report["groups"][arm]["words"]["exact"], 1889)
            self.assertEqual(report["ledger"][arm]["counts"]["exact_pages"], 48)
        scopes = ("", *("_" + x for x in p.LAYOUTS))
        self.assertEqual(set(report["against_png"]), {a + s for a in p.ARMS[1:] for s in scopes})

    def test_a_miss_lands_in_its_own_arm_band_and_typeface(self):
        arm = p.ARMS.index("blur10")
        spec = base.design(0)
        band = next(f"size_{a}_{b}" for a, b in p.BANDS if a <= spec["rows"][0]["size"] <= b)
        face = f"{spec['face']}_{spec['weight']}"

        def change(emissions):
            row = emissions[0 * N + arm][0]
            row["words"][0]["text"] += "x"
            row["text"] = " ".join(w["text"] for w in row["words"])
            del emissions[1 * N + arm][0]["words"][-1]

        report = self.run_report(change)
        table = report["styles"]["blur10"]
        self.assertEqual(table[band]["words"] - table[band]["exact"], 1 + (band == self.band_of(1, 0)))
        self.assertEqual(table[face]["words"] - table[face]["exact"], 2)
        self.assertEqual(sum(v["words"] - v["exact"] for k, v in table.items() if k.count("_") == 1), 2)
        combined = {k: v["words"] - v["exact"] for k, v in table.items() if k.count("_") == 4}
        self.assertEqual(len(combined), 12)
        self.assertEqual(sum(combined.values()), 2)
        self.assertEqual(combined[band + "_" + face], 1 + (band == self.band_of(1, 0)))
        for other in p.ARMS:
            if other != "blur10":
                self.assertTrue(all(v["words"] == v["exact"] for v in report["styles"][other].values()), other)
        paired = report["against_png"]["blur10"]
        self.assertEqual((paired["word_lost"], paired["word_gained"], paired["page_lost"]), (2, 0, 2))
        self.assertEqual(report["groups"]["blur10"]["words"]["missed"], 1)

    @staticmethod
    def band_of(index, row):
        size = base.design(index)["rows"][row]["size"]
        return next(f"size_{a}_{b}" for a, b in p.BANDS if a <= size <= b)


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_every_arm_stages_and_rebuilds_identically(self):
        nonces = ["%032x" % i for i in range(p.PAGES * N)]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), len(refs), meta["errors"], meta["version"], meta["arms"]),
                         (48 * N, 48, {}, "pages108-1", list(p.ARMS)))
        self.assertEqual([page["format"] for page in ledger[:N]], list(p.ARMS))
        self.assertEqual({page["container"] for page in ledger}, {"png"})
        harm = [meta["preparation"][arm]["absolute_difference"] for arm in p.ARMS]
        self.assertEqual((harm[0], harm), (0, sorted(harm)))
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["rendered"], stats["gold_lines"], stats["words"]),
                             (48, 48, 540, 1889), arm)
        self.assertEqual(meta["preparation"]["png"]["bands"], 540)
        self.assertEqual(sum(k.startswith("originals/") for k in files), 48 * N)
        self.assertEqual(meta["unique_inputs"], sum(k.startswith("inputs/") for k in files) - 1)


if __name__ == "__main__":
    unittest.main()
