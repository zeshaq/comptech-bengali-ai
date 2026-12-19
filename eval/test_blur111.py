"""Checks for the Blur 111 test panel, the model lock, the paired counts and the three lines fixed in advance."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from PIL import ImageFilter

import blur111 as p
import pages104 as base
import pages109 as earlier
import pages110 as previous
import reader_formats as formats

REPO = Path.home() / "comptech-document-reader"
N = len(p.ARMS)
BLURS = ("blur065", "blur075", "blur085", "blur095", "blur105", "blur125")


def model(i, arm, seed, exact=4700):
    return dict(model_sha256="%064x" % i, config_sha256="%064x" % (i + 100), training_sha256="%064x" % (i + 200),
                development_exact=exact, development_words=4736, seed=seed,
                stage=("a" if arm == "control" else "b") * 64)


class Plan(unittest.TestCase):
    def test_constants_match_the_protocol(self):
        self.assertEqual(p.ARMS, ("png", *BLURS, "jpeg48", "noise", "scan08"))
        self.assertEqual(list(p.RADII.values()), [0.65, 0.75, 0.85, 0.95, 1.05, 1.25])
        self.assertEqual((p.SHARP, p.KNEE), (("png", "jpeg48", "noise"), ("blur085", "blur095", "blur105")))
        self.assertEqual((p.PARENT, p.SEEDS, p.WORD_MARGIN, p.DEV_MARGIN), ("syllable-27", (1217, 1218, 1219), 6, 10))
        self.assertEqual(p.FITS, ("control-1217", "blur-1217", "control-1218", "blur-1218", "control-1219",
                                  "blur-1219"))

    def test_captures_follow_the_earlier_recipes_with_new_noise_seeds(self):
        formats.preflight()
        image = base.compose(p.design(1))[0]
        new = {a: r for a, r, _ in p.captures(image, 1)}
        old = {a: r for a, r, _ in previous.captures(image, 1)}
        self.assertEqual(list(new), list(p.ARMS))
        self.assertEqual([q for _, _, q in p.captures(image, 1)], [None] * 7 + [48, None, 60])
        self.assertEqual(new["png"].tobytes(), image.tobytes())
        self.assertEqual(new["jpeg48"].tobytes(), image.tobytes())
        for arm, radius in p.RADII.items():
            self.assertEqual(new[arm].tobytes(), image.filter(ImageFilter.GaussianBlur(radius)).tobytes())
        self.assertNotEqual(new["noise"].tobytes(), old["noise"].tobytes())
        self.assertNotEqual(new["scan08"].tobytes(), old["scan08"].tobytes())
        soft = earlier.weak(image).filter(ImageFilter.GaussianBlur(0.8))
        self.assertEqual(new["scan08"].tobytes(), p.noisy(soft, 1, 16, "scan08").tobytes())
        difference = [a - b for a, b in zip(new["scan08"].tobytes(), soft.tobytes())]
        self.assertEqual((min(difference), max(difference)), (-16, 16))

    def test_new_pages_keep_the_grid_and_repeat_no_earlier_page(self):
        seen = {tuple(w for r in module.design(i)["rows"] for c in r["cells"] for w in c["words"])
                for module in (base, earlier, previous) for i in range(p.PAGES)}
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
        self.assertEqual(p.name(7), "blur111-07")


class Lock(unittest.TestCase):
    def write(self, models, version="blur111-models-1"):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "models.lock"
        path.write_bytes(p.encode(dict(version=version, models=models)))
        return path, p.digest(path.read_bytes())

    def models(self):
        return {tag: model(i, *tag.split("-")[:1], int(tag.split("-")[1])) for i, tag in enumerate(p.FITS)}

    def test_a_complete_lock_is_accepted_in_the_planned_order(self):
        path, pin = self.write(self.models())
        self.assertEqual(list(p.lock(path, pin)), list(p.FITS))
        with self.assertRaises(ValueError):
            p.lock(path, "0" * 64)

    def test_reproduction_compares_the_control_weights_with_the_frozen_reader(self):
        models = self.models()
        self.assertFalse(p.reproduced(models))
        models["control-1217"]["model_sha256"] = "ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2"
        self.assertTrue(p.reproduced(models))
        models["control-1217"], models["blur-1217"] = models["blur-1217"], models["control-1217"]
        self.assertFalse(p.reproduced(models))

    def test_a_lock_with_a_missing_repeated_or_mislabelled_fit_is_refused(self):
        cases = []
        missing = self.models()
        missing.pop("blur-1219")
        cases.append(missing)
        repeated = self.models()
        repeated["blur-1218"]["model_sha256"] = repeated["control-1218"]["model_sha256"]
        cases.append(repeated)
        seed = self.models()
        seed["blur-1218"]["seed"] = 1217
        cases.append(seed)
        stage = self.models()
        stage["blur-1219"]["stage"] = stage["control-1219"]["stage"]
        cases.append(stage)
        same = self.models()
        for tag in same:
            same[tag]["stage"] = "a" * 64
        cases.append(same)
        extra = self.models()
        extra["blur-1220"] = model(9, "blur", 1220)
        cases.append(extra)
        words = self.models()
        words["control-1217"]["development_words"] = 4000
        cases.append(words)
        for models in cases:
            path, pin = self.write(models)
            with self.assertRaises(ValueError):
                p.lock(path, pin)
        path, pin = self.write(self.models(), version="other")
        with self.assertRaises(ValueError):
            p.lock(path, pin)


class Counts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.known = base.lexicon()
        cls.ledger, cls.refs = [], []
        for index in range(p.PAGES):
            spec = p.design(index)
            gold = base.compose(spec)[1]
            cls.refs.append(p.reference(spec, gold))
            for arm in p.ARMS:
                cls.ledger.append(dict(index=index, layout=spec["layout"], face=spec["face"], weight=spec["weight"],
                                       format=arm, gold=gold, error=None))
        cls.arms = {a: i for i, a in enumerate(p.ARMS)}
        cls.words = sum(len(row["words"]) for ref in cls.refs for row in ref["lines"])

    def read(self, wrong=(), ordinary=()):
        """Exact readings, except one number on each (page, arm) in `wrong` and one plain word in `ordinary`."""
        emissions = [deepcopy(page["gold"]) for page in self.ledger]
        for page, arm in wrong:
            lines = emissions[page * N + self.arms[arm]]
            row, word = next((row, w) for row in lines for w in row["words"]
                             if w["text"].isascii() and w["text"][0] == "0")
            word["text"] = word["text"][1:]
            row["text"] = " ".join(w["text"] for w in row["words"])
        for page, arm in ordinary:
            lines = emissions[page * N + self.arms[arm]]
            row, word = next((row, w) for row in lines for w in row["words"] if not base.numeric(w["text"]))
            word["text"] += "x"
            row["text"] = " ".join(w["text"] for w in row["words"])
        return p.recognition(self.ledger, emissions, [False] * len(emissions), self.known, self.refs)

    def test_recognition_counts_words_pages_and_numbers_for_each_arm(self):
        groups, outcomes = self.read(wrong=[(0, "blur085"), (3, "blur085")], ordinary=[(5, "png")])
        self.assertEqual(len(outcomes), 48 * N)
        for arm in p.ARMS:
            lost = 2 if arm == "blur085" else 0
            plain = 1 if arm == "png" else 0
            total = p.totals(groups, (arm,))
            self.assertEqual(total, dict(words=self.words, words_exact=self.words - lost - plain, numeric_words=408,
                                         numeric_exact=408 - lost, pages=48, complete=48 - lost - plain,
                                         numeric_error_pages=lost), arm)
            self.assertEqual(sum(groups[arm + "_" + x]["pages"]["pages"] for x in p.LAYOUTS), 48)
            styles = [arm + "_" + s for s in ("Sans Regular", "Sans Bold", "Serif Regular", "Serif Bold")]
            self.assertEqual([groups[s]["pages"]["pages"] for s in styles], [12] * 4)
            self.assertEqual(sum(groups[s]["pages"]["numeric_error"] for s in styles), lost)
            self.assertEqual(groups[arm]["numeric"]["raw_error_fields"], lost)
        pooled = p.totals(groups, p.KNEE)
        self.assertEqual((pooled["pages"], pooled["numeric_error_pages"], pooled["numeric_exact"]), (144, 2, 3 * 408 - 2))
        self.assertEqual(p.totals(groups, p.SHARP)["words_exact"], 3 * self.words - 1)
        self.assertEqual(outcomes["blur085", 0]["sound"], [False])
        self.assertEqual(outcomes["blur085", 1]["sound"], [True])
        self.assertEqual((sum(outcomes["blur085", 0]["number"]), len(outcomes["blur085", 0]["number"])),
                         (len(outcomes["png", 0]["number"]) - 1, len(outcomes["png", 0]["number"])))

    def test_paired_counts_what_the_second_model_lost_and_gained(self):
        first = self.read(wrong=[(0, "blur085"), (3, "blur095"), (4, "png")])[1]
        second = self.read(wrong=[(0, "blur085"), (7, "blur105"), (9, "blur125")], ordinary=[(2, "noise")])[1]
        out = p.paired(first, second)
        self.assertEqual(set(out), set(p.ARMS) | {"sharp", "knee"})
        knee = out["knee"]
        self.assertEqual((knee["sound_both"], knee["sound_lost"], knee["sound_gained"], knee["sound_neither"]),
                         (141, 1, 1, 1))
        self.assertEqual((knee["number_lost"], knee["number_gained"], knee["number_neither"]), (1, 1, 1))
        self.assertEqual(knee["number_both"], 3 * 408 - 3)
        sharp = out["sharp"]
        self.assertEqual((sharp["word_lost"], sharp["word_gained"], sharp["number_gained"], sharp["page_lost"],
                          sharp["page_gained"]), (1, 1, 1, 1, 1))
        self.assertEqual(sharp["word_both"], 3 * self.words - 2)
        self.assertEqual((out["blur125"]["sound_lost"], out["blur125"]["number_lost"]), (1, 1))
        self.assertEqual(out["blur065"]["word_both"], self.words)
        self.assertEqual(sum(out["scan08"][k] for k in ("page_both", "page_lost", "page_gained", "page_neither")), 48)

    def summary(self, knee, sharp_words=5000, sharp_numeric=1224):
        return dict(knee=dict(numeric_error_pages=knee), sharp=dict(words_exact=sharp_words,
                                                                    numeric_exact=sharp_numeric))

    def test_the_verdict_applies_each_line_to_each_seed(self):
        models = {}
        for seed in p.SEEDS:
            models[f"control-{seed}"] = self.summary(40)
            models[f"blur-{seed}"] = self.summary(20, 4994)
        development = {tag: 4700 if tag.startswith("control") else 4690 for tag in p.FITS}
        verdict = p.verdict(models, development)
        self.assertTrue(verdict["met"])
        self.assertEqual(set(verdict["seeds"]), {"1217", "1218", "1219"})
        self.assertEqual(verdict["seeds"]["1218"]["knee_error_pages"], dict(control=40, blur=20, met=True))
        for change, line in ((("blur-1218", self.summary(21, 4994)), "knee_error_pages"),
                             (("blur-1219", self.summary(20, 4993)), "sharp"),
                             (("blur-1217", self.summary(20, 5000, 1223)), "sharp")):
            trial = dict(models)
            trial[change[0]] = change[1]
            result = p.verdict(trial, development)
            self.assertFalse(result["met"])
            seed = change[0].split("-")[1]
            self.assertEqual({k: v["met"] for k, v in result["seeds"][seed].items()},
                             {k: k != line for k in ("knee_error_pages", "sharp", "development")})
            self.assertTrue(all(v["met"] for s, lines in result["seeds"].items() if s != seed for v in lines.values()))
        worse = dict(development, **{"blur-1219": 4689})
        result = p.verdict(models, worse)
        self.assertFalse(result["met"])
        self.assertEqual(result["seeds"]["1219"]["development"], dict(control=4700, blur=4689, met=False))
        # A blur fit that is better on sharp pages and on development words still meets those lines.
        better = dict(models, **{"blur-1217": self.summary(0, 5010, 1224)})
        self.assertTrue(p.verdict(better, dict(development, **{"blur-1217": 4720}))["met"])


@unittest.skipUnless((REPO / ".git").exists(), "needs the local Reader archive")
class Stage(unittest.TestCase):
    def test_the_panel_is_rebuilt_byte_for_byte_and_carries_no_rule(self):
        nonces = ["%032x" % i for i in range(p.PAGES * N)]
        with formats.pinned(REPO) as engine:
            files, ledger, docs, refs, meta = p.build(engine, nonces)
            again = p.build(engine, nonces)[0]
        self.assertEqual(files, again)
        self.assertEqual((len(ledger), meta["errors"], meta["version"], meta["models"], meta["arms"]),
                         (48 * N, {}, "blur111-1", ["syllable-27", *p.FITS], list(p.ARMS)))
        self.assertNotIn("thresholds", meta)
        rows = [json.loads(line) for line in files["pages.jsonl"].splitlines()]
        self.assertTrue(all("referred" not in row and "steepness" not in row for row in rows))
        for arm in p.ARMS:
            stats = meta["preparation"][arm]
            self.assertEqual((stats["pages"], stats["rendered"], stats["gold_lines"]), (48, 48, 540), arm)
        manifest = [json.loads(line) for line in files["inputs/manifest.jsonl"].splitlines()]
        self.assertEqual(len(manifest), meta["unique_inputs"])
        self.assertTrue(all(set(item) == {"id", "image_sha256", "img", "width", "height"} for item in manifest))


if __name__ == "__main__":
    unittest.main()
