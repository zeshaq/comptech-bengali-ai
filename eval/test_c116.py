"""Checks for the C116 panel, its word lists, the model lock, the counts and the three lines fixed in advance."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from random import Random
import tempfile
import unittest

from PIL import ImageFilter

import c116 as p
import pages104 as base
import pages109 as earlier
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"
N = len(p.ARMS)


def model(i, arm, seed, exact=4700):
    return dict(model_sha256="%064x" % i, config_sha256="%064x" % (i + 100), training_sha256="%064x" % (i + 200),
                development_exact=exact, development_words=4736, seed=seed,
                stage=p.STAGES[arm + "_words"])


class Plan(unittest.TestCase):
    def test_constants_match_the_protocol(self):
        self.assertEqual((p.PAGES, p.DRAWS, p.ARMS, p.SHARP, p.BLUR),
                         (96, 6, ("png", "jpeg48", "noise", "blur095"), ("png", "jpeg48", "noise"), "blur095"))
        self.assertEqual((p.PARENT, p.SEEDS, p.MIX), ("syllable-27", (1223, 1224, 1225), (4, 3, 3)))
        self.assertEqual(len(p.FITS), 6)
        self.assertEqual(p.FITS[:2] + p.FITS[-2:], ("control-1223", "blur-1223", "control-1225", "blur-1225"))
        self.assertEqual(p.SHARP113_BLUR_CASE_MIN, 3)
        self.assertEqual(set(p.STAGES), {"control_words", "control_syllables", "blur_words", "blur_syllables"})

    def test_word_lists_are_the_training_lists_split_as_training_split_them(self):
        pools = p.pools()
        self.assertEqual({k: len(v) for k, v in pools.items()},
                         {("held", "bengali"): 149, ("held", "latin"): 148, ("seen", "bengali"): 690,
                          ("seen", "latin"): 507})
        for (group, script), words in pools.items():
            self.assertTrue(all(not base.numeric(w) and ":" not in w and w.isascii() == (script == "latin")
                                for w in words))
        self.assertFalse(set(pools["held", "bengali"]) & set(pools["seen", "bengali"]))
        self.assertFalse(set(pools["held", "latin"]) & set(pools["seen", "latin"]))
        self.assertEqual(p.kind(pools["held", "bengali"][0] + ":"), "held")
        self.assertEqual(p.kind(pools["seen", "latin"][3].upper()), "seen")
        self.assertEqual(p.kind(pools["held", "latin"][5].title()), p.kind(pools["held", "latin"][5]))
        self.assertEqual(p.kind("১২,৩৪৫"), "numeric")
        with self.assertRaises(ValueError):
            p.kind("Zzyzxq")

    def test_decks_overrepresent_same_shape_words_as_training_does(self):
        decks, module = p.decks(), p._lexicon()
        for (group, script), words in decks.items():
            if script == "latin":
                base_words = p.pools()[group, script]
                same = sum(1 for w in base_words if module.same_shape(w))
                self.assertEqual(len(words), len(base_words) + same)
                self.assertGreater(sum(1 for w in words if module.same_shape(w)), len(words) / 2)
            else:
                self.assertEqual(words, p.pools()[group, script])

    def test_drawn_keeps_numbers_scripts_and_label_colons_and_carries_the_case_mix(self):
        rng = Random(7)
        self.assertEqual(p.drawn(rng, "০৪৫৬৭"), "০৪৫৬৭")
        self.assertEqual(p.drawn(rng, "12/03/2025"), "12/03/2025")
        groups = Counter()
        for _ in range(600):
            new = p.drawn(rng, "Office:")
            self.assertTrue(new.endswith(":") and new.isascii())
            groups[p.kind(new)] += 1
            new = p.drawn(rng, "শাখা")
            self.assertFalse(new.isascii() or new.endswith(":"))
            groups[p.kind(new)] += 1
        self.assertTrue(540 < groups["held"] < 660 and groups["held"] + groups["seen"] == 1200)
        # English words carry the case mix: capital-bearing forms at least half, both cases of same-shape letters.
        latin = [p.drawn(rng, "Office") for _ in range(2000)]
        capital = sum(1 for w in latin if any(c.isupper() for c in w))
        self.assertGreaterEqual(capital, 1000)
        small_same = sum(1 for w in latin if not any(c.isupper() for c in w) and p._lexicon().same_shape(w))
        self.assertGreater(small_same, 100)

    def test_case_split_sorts_flipped_letters(self):
        self.assertEqual(p.case_split("Xena", "xena"), "same_shape")
        self.assertEqual(p.case_split("SIX", "six"), "same_shape")
        self.assertEqual(p.case_split("WIDE", "wIDE"), "same_shape")
        self.assertEqual(p.case_split("Helen", "helen"), "other")
        # A whole-word flip of a word mixing same-shape and other letters involves both.
        self.assertEqual(p.case_split("XENA", "xena"), "mixed")
        self.assertEqual(p.case_split("Xena", "xENA"), "mixed")
        self.assertEqual(p.case_split("Xena", "Xenax"), "other")
        self.assertEqual(p.case_split("Xena", "Xena"), None)

    def test_new_pages_keep_the_grid_and_draw_many_forms(self):
        formats.preflight()
        seen = {tuple(w for r in module.design(i)["rows"] for c in r["cells"] for w in c["words"])
                for module in (base, earlier) for i in range(48)}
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
                    forms[w.rstrip(":").casefold()] += 1
            base.compose(spec)
        self.assertEqual(set(styles.values()), {6})
        self.assertEqual(len(styles), 16)
        self.assertEqual((numbers, kinds["numeric"], kinds["held"], kinds["seen"]), (816, 816, 1524, 1529))
        self.assertEqual(len(forms), 1134)
        spec = p.design(0)
        spec["rows"][0]["cells"][0]["words"][0] = "changed"
        self.assertNotEqual(spec, p.design(0))
        self.assertEqual(p.name(7), "c116-07")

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
    def write(self, models, stages=None, version="c116-models-1"):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "models.lock"
        path.write_bytes(p.encode(dict(version=version, models=models,
                                       stages=p.STAGES if stages is None else stages)))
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
        for change in ("missing", "repeated", "seed", "stage", "version", "stages"):
            models, stages, version = self.models(), p.STAGES, "c116-models-1"
            if change == "missing":
                models.pop("blur-1225")
            if change == "repeated":
                models["blur-1224"]["model_sha256"] = models["control-1223"]["model_sha256"]
            if change == "seed":
                models["blur-1224"]["seed"] = 1223
            if change == "stage":
                models["blur-1223"]["stage"] = models["control-1223"]["stage"]
            if change == "version":
                version = "sharp113-models-1"
            if change == "stages":
                stages = dict(p.STAGES, blur_words="0" * 64)
            cases.append((models, stages, version))
        for models, stages, version in cases:
            path, pin = self.write(models, stages, version)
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
                        case=lambda t: p.kind(t) != "numeric" and t[0].isupper()
                        and t[0].lower() in p._same_shape_letters())[what]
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
                ordinary_words=3053, ordinary_exact=3053, held_words=1524, held_exact=1524, seen_words=1529,
                seen_exact=1529, numeric_words=816, numeric_exact=816, case_only=0, case_same_shape=0,
                case_other=0, case_mixed=0, pages=96, complete=96, numeric_error_pages=0))
        sharp = p.totals(groups, p.SHARP)
        self.assertEqual((sharp["ordinary_words"], sharp["numeric_words"], sharp["pages"]), (9159, 2448, 288))
        stable = p.stability(forms)
        self.assertEqual(stable["held"]["forms"] + stable["seen"]["forms"], 1134)
        self.assertEqual(stable["held"]["occurrences"] + stable["seen"]["occurrences"], 9159)
        self.assertEqual(sum(stable[g][k] for g in p.GROUPS
                             for k in ("missed_once", "missed_mostly", "missed_always")), 0)

    def test_each_kind_of_error_lands_in_the_right_count(self):
        changes = [(0, "png", "number"), (1, "png", "held"), (2, "jpeg48", "seen"), (3, "noise", "case"),
                   (4, "blur095", "number"), (5, "blur095", "held")]
        groups, outcomes, forms = self.read(changes)
        sharp, blur = p.totals(groups, p.SHARP), p.totals(groups, (p.BLUR,))
        self.assertEqual((sharp["numeric_exact"], sharp["ordinary_exact"], sharp["case_only"],
                          sharp["case_same_shape"], sharp["case_other"], sharp["numeric_error_pages"],
                          sharp["complete"]),
                         (2447, 9156, 1, 1, 0, 1, 284))
        self.assertEqual((blur["numeric_exact"], blur["ordinary_exact"], blur["case_only"],
                          blur["numeric_error_pages"], blur["complete"]),
                         (815, 3052, 0, 1, 94))
        stable = p.stability(forms)
        self.assertEqual(sum(stable[g]["missed_once"] for g in p.GROUPS), 3)
        self.assertEqual(sum(stable[g]["occurrences"] for g in p.GROUPS), 9159)
        clean = self.read()[1]
        change = p.paired(clean, outcomes)
        self.assertEqual(set(change), set(p.ARMS) | {"sharp"})
        self.assertEqual((change["sharp"]["number_lost"], change["sharp"]["held_lost"] + change["sharp"]["seen_lost"],
                          change["sharp"]["case_gained"], change["sharp"]["sound_lost"],
                          change["sharp"]["page_lost"]), (1, 3, 1, 1, 4))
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

    def fits(self, case_control=(0,) * 3, case_blur=(0,) * 3, lost=(0,) * 3, numbers=(0,) * 3,
             knee=((40, 10),) * 3):
        models = {}
        for seed, (cc, cb), gone, change, (before, after) in zip(p.SEEDS, zip(case_control, case_blur), lost,
                                                                  numbers, knee, strict=True):
            models[f"control-{seed}"] = dict(
                sharp=dict(ordinary_words=9159, ordinary_exact=9000, numeric_exact=2440, case_same_shape=cc,
                           case_other=0),
                blur095=dict(numeric_error_pages=before))
            models[f"blur-{seed}"] = dict(
                sharp=dict(ordinary_words=9159, ordinary_exact=9000 - gone, numeric_exact=2440 + change,
                           case_same_shape=cb, case_other=0),
                blur095=dict(numeric_error_pages=after))
        return models

    def test_the_verdict_applies_each_line(self):
        verdict = p.verdict(self.fits())
        self.assertTrue(verdict["met"])
        self.assertEqual(set(verdict["lines"]), {"case", "blur", "sharp"})
        # Line 1: summed no more than the controls, and each blur fit fewer than the Sharp 113 minimum of 3.
        self.assertTrue(p.verdict(self.fits(case_control=(2, 2, 2), case_blur=(1, 2, 0)))["lines"]["case"]["met"])
        self.assertFalse(p.verdict(self.fits(case_control=(2, 2, 2), case_blur=(3, 0, 0)))["lines"]["case"]["met"])
        self.assertFalse(p.verdict(self.fits(case_control=(1, 1, 1), case_blur=(2, 2, 2)))["lines"]["case"]["met"])
        self.assertEqual(p.verdict(self.fits(case_control=(2, 2, 2), case_blur=(1, 2, 0)))["lines"]["case"]
                         ["blur_sum"], 3)
        # Line 2: at most half the control's pages in at least two of the three seeds.
        self.assertTrue(p.verdict(self.fits(knee=((40, 20),) * 2 + ((40, 21),)))["lines"]["blur"]["met"])
        self.assertFalse(p.verdict(self.fits(knee=((40, 21),) * 2 + ((40, 20),)))["lines"]["blur"]["met"])
        self.assertEqual(p.verdict(self.fits(knee=((40, 21),) * 2 + ((40, 20),)))["lines"]["blur"]["seeds_halved"], 1)
        # Line 3: no net loss of sharp numbers and at most 0.25% of the ordinary words lost.
        self.assertTrue(p.verdict(self.fits(numbers=(-2, 2, 0)))["lines"]["sharp"]["met"])
        self.assertFalse(p.verdict(self.fits(numbers=(-2, 1, 0)))["lines"]["sharp"]["met"])
        self.assertTrue(p.verdict(self.fits(lost=(23, 23, 22)))["lines"]["sharp"]["met"])
        self.assertFalse(p.verdict(self.fits(lost=(23, 23, 23)))["lines"]["sharp"]["met"])
        self.assertFalse(p.verdict(self.fits(lost=(23, 23, 23)))["met"])


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_the_panel_is_rebuilt_byte_for_byte(self):
        nonces = ["%032x" % i for i in range(p.PAGES * N)]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), meta["errors"], meta["version"], meta["models"], meta["arms"]),
                         (96 * N, {}, "c116-1", ["syllable-27", *p.FITS], list(p.ARMS)))
        words = meta["reference_words"]
        self.assertEqual((words["held"], words["seen"], words["numeric"], words.get("redrawn_pages", 0)),
                         (1524, 1529, 816, 0))
        self.assertEqual((words["latin_capital_words"], words["latin_small_words"],
                          words["same_shape_capital_words"], words["same_shape_small_words"]),
                         (877, 351, 814, 322))
        self.assertEqual(sum(v for k, v in words.items() if k.endswith("_forms")), 1134)
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["rendered"], stats["complete"]), (96, 96, 96), arm)
        manifest = [json.loads(line) for line in files["inputs/manifest.jsonl"].splitlines()]
        self.assertEqual(len(manifest), meta["unique_inputs"])
        self.assertTrue(all(set(item) == {"id", "image_sha256", "img", "width", "height"} for item in manifest))


if __name__ == "__main__":
    unittest.main()