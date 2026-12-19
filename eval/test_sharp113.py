"""Checks for the Sharp 113 panel, its word lists, the model lock, the counts and the three lines fixed in advance."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from random import Random
import tempfile
import unittest

from PIL import ImageFilter

import blur111 as previous
import pages104 as base
import pages109 as earlier
import reader_formats as formats
import sharp113 as p

REPO = Path.home() / "comptech-document-reader"
N = len(p.ARMS)


def model(i, arm, seed, exact=4700):
    return dict(model_sha256="%064x" % i, config_sha256="%064x" % (i + 100), training_sha256="%064x" % (i + 200),
                development_exact=exact, development_words=4736, seed=seed,
                stage=("a" if arm == "control" else "b") * 64)


class Plan(unittest.TestCase):
    def test_constants_match_the_protocol(self):
        self.assertEqual((p.PAGES, p.DRAWS, p.ARMS, p.SHARP, p.BLUR),
                         (96, 6, ("png", "jpeg48", "noise", "blur095"), ("png", "jpeg48", "noise"), "blur095"))
        self.assertEqual((p.PARENT, p.SEEDS), ("syllable-27", (1217, 1218, 1219, 1220, 1221, 1222)))
        self.assertEqual(len(p.FITS), 12)
        self.assertEqual(p.FITS[:2] + p.FITS[-2:], ("control-1217", "blur-1217", "control-1222", "blur-1222"))
        self.assertEqual(set(p.FITS[:6]), set(previous.FITS))

    def test_word_lists_are_the_training_lists_split_as_training_split_them(self):
        pools = p.pools()
        self.assertEqual({k: len(v) for k, v in pools.items()},
                         {("held", "bengali"): 149, ("held", "latin"): 148, ("seen", "bengali"): 690,
                          ("seen", "latin"): 507})
        known = base.lexicon()
        for (group, script), words in pools.items():
            self.assertTrue(all(w in known and not base.numeric(w) and w.isascii() == (script == "latin")
                                for w in words))
        self.assertFalse(set(pools["held", "bengali"]) & set(pools["seen", "bengali"]))
        self.assertFalse(set(pools["held", "latin"]) & set(pools["seen", "latin"]))
        self.assertEqual(p.kind(pools["held", "bengali"][0] + ":"), "held")
        self.assertEqual(p.kind(pools["seen", "latin"][3]), "seen")
        self.assertEqual(p.kind("১২,৩৪৫"), "numeric")
        with self.assertRaises(ValueError):
            p.kind("Zzyzxq")

    def test_swapped_keeps_numbers_scripts_and_label_colons(self):
        rng, pools = Random(7), p.pools()
        self.assertEqual(p.swapped(rng, "০৪৫৬৭", pools), "০৪৫৬৭")
        self.assertEqual(p.swapped(rng, "12/03/2025", pools), "12/03/2025")
        groups = Counter()
        for _ in range(400):
            new = p.swapped(rng, "Office:", pools)
            self.assertTrue(new.endswith(":") and new.isascii())
            groups[p.kind(new)] += 1
            new = p.swapped(rng, "শাখা", pools)
            self.assertFalse(new.isascii() or new.endswith(":"))
            groups[p.kind(new)] += 1
        self.assertTrue(330 < groups["held"] < 470 and groups["held"] + groups["seen"] == 800)

    def test_new_pages_keep_the_grid_and_draw_many_forms(self):
        formats.preflight()
        seen = {tuple(w for r in module.design(i)["rows"] for c in r["cells"] for w in c["words"])
                for module in (base, earlier, previous) for i in range(48)}
        styles, kinds, forms, numbers = Counter(), Counter(), Counter(), 0
        for index in range(p.PAGES):
            spec = p.design(index)
            self.assertEqual(spec, p.design(index))
            self.assertEqual(spec["layout"], base.LAYOUTS[index % 4])
            styles[spec["face"], spec["weight"], spec["layout"]] += 1
            words = [w for r in spec["rows"] for c in r["cells"] for w in c["words"]]
            self.assertNotIn(tuple(words), seen)
            numeric = [w for w in words if base.numeric(w)]
            self.assertTrue(all(set(w) <= set(base.EN + ",./-") or set(w) <= set(base.BN + ",./-") for w in numeric))
            numbers += len(numeric)
            for w in words:
                kinds[p.kind(w)] += 1
                if not base.numeric(w):
                    forms[w.rstrip(":")] += 1
            base.compose(spec)
        self.assertEqual(set(styles.values()), {6})
        self.assertEqual(len(styles), 16)
        self.assertEqual((numbers, kinds["numeric"], kinds["held"], kinds["seen"]), (816, 816, 1498, 1549))
        self.assertEqual((len(forms), max(forms.values())), (1174, 15))
        spec = p.design(0)
        spec["rows"][0]["cells"][0]["words"][0] = "changed"
        self.assertNotEqual(spec, p.design(0))
        self.assertEqual(p.name(7), "sharp113-07")

    def test_captures_are_three_sharp_arms_and_one_blur(self):
        formats.preflight()
        image = base.compose(p.design(1))[0]
        new = {a: r for a, r, _ in p.captures(image, 1)}
        self.assertEqual(list(new), list(p.ARMS))
        self.assertEqual([q for _, _, q in p.captures(image, 1)], [None, 48, None, None])
        self.assertEqual(new["png"].tobytes(), image.tobytes())
        self.assertEqual(new["jpeg48"].tobytes(), image.tobytes())
        self.assertEqual(new["blur095"].tobytes(), image.filter(ImageFilter.GaussianBlur(0.95)).tobytes())
        self.assertEqual(new["noise"].tobytes(), p.noisy(image, 1, 24, "noise").tobytes())
        difference = [a - b for a, b in zip(new["noise"].tobytes(), image.tobytes())]
        self.assertTrue(-24 <= min(difference) and max(difference) <= 24 and len(set(difference)) > 20)


class Lock(unittest.TestCase):
    def write(self, models, version="sharp113-models-1"):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "models.lock"
        path.write_bytes(p.encode(dict(version=version, models=models)))
        return path, p.digest(path.read_bytes())

    def models(self):
        return {tag: model(i, tag.split("-")[0], int(tag.split("-")[1])) for i, tag in enumerate(p.FITS)}

    def test_a_complete_lock_is_accepted(self):
        path, pin = self.write(self.models())
        self.assertEqual(list(p.lock(path, pin)), list(p.FITS))
        with self.assertRaises(ValueError):
            p.lock(path, "0" * 64)

    def test_an_incomplete_or_mislabelled_lock_is_refused(self):
        cases = []
        for change in ("missing", "repeated", "seed", "stage", "version"):
            models = self.models()
            if change == "missing":
                models.pop("blur-1222")
            if change == "repeated":
                models["blur-1220"]["model_sha256"] = models["control-1217"]["model_sha256"]
            if change == "seed":
                models["blur-1221"]["seed"] = 1217
            if change == "stage":
                models["blur-1219"]["stage"] = models["control-1219"]["stage"]
            cases.append((models, "blur111-models-1" if change == "version" else "sharp113-models-1"))
        for models, version in cases:
            path, pin = self.write(models, version)
            with self.assertRaises(ValueError):
                p.lock(path, pin)


class Counts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.ledger, cls.refs = [], []
        for index in range(p.PAGES):
            spec = p.design(index)
            gold = base.compose(spec)[1]
            cls.refs.append(p.reference(spec, gold))
            for arm in p.ARMS:
                cls.ledger.append(dict(index=index, layout=spec["layout"], face=spec["face"], weight=spec["weight"],
                                       format=arm, gold=gold, error=None))
        cls.arms = {a: i for i, a in enumerate(p.ARMS)}

    def read(self, changes=()):
        """Exact readings, except the listed (page, arm, what) changes to the first fitting word."""
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        for page, arm, what in changes:
            lines = emissions[page * N + self.arms[arm]]
            pick = dict(number=lambda t: t.isascii() and t[0] == "0", held=lambda t: p.kind(t) == "held",
                        seen=lambda t: p.kind(t) == "seen",
                        case=lambda t: p.kind(t) != "numeric" and t[0].isupper())[what]
            row, word = next((row, w) for row in lines for w in row["words"] if pick(w["text"]))
            word["text"] = (word["text"][1:] if what == "number" else word["text"][0].lower() + word["text"][1:]
                            if what == "case" else word["text"] + "x")
            row["text"] = " ".join(w["text"] for w in row["words"])
        return p.recognition(self.ledger, emissions, [False] * len(emissions), self.refs)

    def test_exact_readings_fill_every_count(self):
        groups, outcomes, forms = self.read()
        self.assertEqual(len(outcomes), p.PAGES * N)
        for arm in p.ARMS:
            self.assertEqual(p.totals(groups, (arm,)), dict(
                ordinary_words=3047, ordinary_exact=3047, held_words=1498, held_exact=1498, seen_words=1549,
                seen_exact=1549, numeric_words=816, numeric_exact=816, case_only=0, pages=96, complete=96,
                numeric_error_pages=0))
        sharp = p.totals(groups, p.SHARP)
        self.assertEqual((sharp["ordinary_words"], sharp["numeric_words"], sharp["pages"]), (9141, 2448, 288))
        stable = p.stability(forms)
        self.assertEqual(stable["held"]["forms"] + stable["seen"]["forms"], 1174)
        self.assertEqual(stable["held"]["occurrences"] + stable["seen"]["occurrences"], 9141)
        self.assertEqual(sum(stable[g][k] for g in p.GROUPS for k in ("missed_once", "missed_mostly", "missed_always")),
                         0)

    def test_each_kind_of_error_lands_in_the_right_count(self):
        changes = [(0, "png", "number"), (1, "png", "held"), (2, "jpeg48", "seen"), (3, "noise", "case"),
                   (4, "blur095", "number"), (5, "blur095", "held")]
        groups, outcomes, forms = self.read(changes)
        sharp, blur = p.totals(groups, p.SHARP), p.totals(groups, (p.BLUR,))
        self.assertEqual((sharp["numeric_exact"], sharp["held_exact"] + sharp["seen_exact"], sharp["ordinary_exact"],
                          sharp["case_only"], sharp["numeric_error_pages"], sharp["complete"]),
                         (2447, 9138, 9138, 1, 1, 284))
        self.assertEqual((blur["numeric_exact"], blur["ordinary_exact"], blur["numeric_error_pages"], blur["complete"],
                          blur["case_only"]), (815, 3046, 1, 94, 0))
        stable = p.stability(forms)
        self.assertEqual(sum(stable[g]["missed_once"] for g in p.GROUPS), 3)
        self.assertEqual(sum(stable[g]["occurrences"] for g in p.GROUPS), 9141)
        clean = self.read()[1]
        change = p.paired(clean, outcomes)
        self.assertEqual(set(change), set(p.ARMS) | {"sharp"})
        self.assertEqual((change["sharp"]["number_lost"], change["sharp"]["held_lost"] + change["sharp"]["seen_lost"],
                          change["sharp"]["sound_lost"], change["sharp"]["page_lost"]), (1, 3, 1, 4))
        self.assertEqual((change["blur095"]["number_lost"], change["blur095"]["held_lost"],
                          change["blur095"]["sound_lost"], change["blur095"]["page_lost"]), (1, 1, 1, 2))
        back = p.paired(outcomes, clean)
        self.assertEqual((back["sharp"]["number_gained"], back["sharp"]["page_gained"], back["sharp"]["page_lost"]),
                         (1, 4, 0))

    def test_stability_grades_a_form_by_its_share_of_misses(self):
        forms = {("held", "a"): [4, 4], ("held", "b"): [4, 3], ("held", "c"): [4, 1], ("seen", "d"): [2, 0],
                 ("seen", "e"): [2, 1]}
        stable = p.stability(forms)
        self.assertEqual(dict(stable["held"]), dict(forms=3, occurrences=12, missed_once=2, missed_mostly=1,
                                                    missed_always=0))
        self.assertEqual(dict(stable["seen"]), dict(forms=2, occurrences=4, missed_once=2, missed_mostly=1,
                                                    missed_always=1))

    def fits(self, lost=(0,) * 6, numbers=(0,) * 6, knee=((40, 10),) * 6):
        models = {}
        for seed, gone, change, (before, after) in zip(p.SEEDS, lost, numbers, knee, strict=True):
            models[f"control-{seed}"] = dict(sharp=dict(ordinary_words=9141, ordinary_exact=9000, numeric_exact=2440),
                                             blur095=dict(numeric_error_pages=before))
            models[f"blur-{seed}"] = dict(sharp=dict(ordinary_words=9141, ordinary_exact=9000 - gone,
                                                     numeric_exact=2440 + change),
                                          blur095=dict(numeric_error_pages=after))
        return models

    def test_the_verdict_applies_each_line(self):
        verdict = p.verdict(self.fits())
        self.assertTrue(verdict["met"])
        self.assertEqual(set(verdict["lines"]), {"sharp_words", "sharp_numbers", "blur"})
        self.assertEqual(verdict["lines"]["sharp_words"]["words_per_fit"], 9141)
        # Line 1, first half: 137 words over six seeds is within a quarter of a percent of 54,846; 138 is not.
        self.assertTrue(p.verdict(self.fits(lost=(23, 23, 23, 23, 23, 22)))["lines"]["sharp_words"]["met"])
        self.assertFalse(p.verdict(self.fits(lost=(23, 23, 23, 23, 23, 23)))["lines"]["sharp_words"]["met"])
        # Line 1, second half: one seed may be more than half a percent down (46 words or more), two may not.
        self.assertTrue(p.verdict(self.fits(lost=(46, 0, 0, 0, 0, 0)))["lines"]["sharp_words"]["met"])
        self.assertTrue(p.verdict(self.fits(lost=(45, 45, 45, 0, 0, 0)))["lines"]["sharp_words"]["met"])
        self.assertFalse(p.verdict(self.fits(lost=(46, 46, 0, 0, 0, 0)))["lines"]["sharp_words"]["met"])
        self.assertTrue(p.verdict(self.fits(lost=(46, -60, 0, 0, 0, 0)))["met"])
        self.assertEqual(p.verdict(self.fits(lost=(46, 46, 0, 0, 0, 0)))["lines"]["sharp_words"]
                         ["seeds_beyond_half_a_percent"], 2)
        # Line 2: no net loss of sharp numbers over the six seeds.
        self.assertTrue(p.verdict(self.fits(numbers=(-2, 2, 0, 0, 0, 0)))["lines"]["sharp_numbers"]["met"])
        self.assertFalse(p.verdict(self.fits(numbers=(-2, 1, 0, 0, 0, 0)))["lines"]["sharp_numbers"]["met"])
        # Line 3: at most half the control's pages in at least five seeds.
        five = ((40, 20),) * 5 + ((40, 21),)
        four = ((40, 20),) * 4 + ((40, 21),) * 2
        self.assertTrue(p.verdict(self.fits(knee=five))["lines"]["blur"]["met"])
        self.assertFalse(p.verdict(self.fits(knee=four))["lines"]["blur"]["met"])
        self.assertEqual(p.verdict(self.fits(knee=four))["lines"]["blur"]["seeds_halved"], 4)
        self.assertFalse(p.verdict(self.fits(knee=four))["met"])


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_the_panel_is_rebuilt_byte_for_byte(self):
        nonces = ["%032x" % i for i in range(p.PAGES * N)]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), meta["errors"], meta["version"], meta["models"], meta["arms"]),
                         (96 * N, {}, "sharp113-1", ["syllable-27", *p.FITS], list(p.ARMS)))
        words = meta["reference_words"]
        self.assertEqual((words["held"], words["seen"], words["numeric"], words.get("redrawn_pages", 0)),
                         (1498, 1549, 816, 0))
        self.assertEqual(sum(v for k, v in words.items() if k.endswith("_forms")), 1174)
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["rendered"], stats["complete"]), (96, 96, 96), arm)
        manifest = [json.loads(line) for line in files["inputs/manifest.jsonl"].splitlines()]
        self.assertEqual(len(manifest), meta["unique_inputs"])
        self.assertTrue(all(set(item) == {"id", "image_sha256", "img", "width", "height"} for item in manifest))


if __name__ == "__main__":
    unittest.main()
