"""Invented examples only. No image, model or lab fixtures."""
from copy import deepcopy
from decimal import Decimal
from itertools import product
import json
from random import Random
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if __package__:
    from . import print_captures83_metrics as m
else:
    import print_captures83_metrics as m


VALUE = "৳০১,২৩৪.৫৬"
LEFT, RIGHT = (20, 10, 120, 40), (140, 10, 240, 40)


def read(text=VALUE, box=LEFT, score="0.99"):
    return dict(text=text, box=list(box), score=Decimal(score))


def ref(kind="single", group="a", capture="original"):
    meta = dict(face="Sans", size=17, contrast=104, script="bengali", first="bengali",
                format="grouped", leading=True, length=7)
    words = [dict(text=VALUE, box=list(LEFT))]
    if kind == "pair":
        words = [dict(text="০১২৩৪.৫৬", box=list(LEFT)), dict(text="৫৬৭৮৯.১০", box=list(RIGHT))]
        meta["format"] = "bare"
    elif kind == "blank":
        words, meta = [], dict.fromkeys(meta)
    return dict(meta, kind=kind, words=words, id=group+capture, group=group,
                capture=capture, width=512, height=80)


def streams(n):
    return {mode: {s: [[] for _ in range(n)] for s in m.SEEDS} for mode in m.MODES}


class OutcomeTests(unittest.TestCase):
    def test_half_open_location_and_multiplicity(self):
        def outcome(*words):
            return m.measure(ref(), list(words))
        self.assertEqual(outcome(read(box=(20, 10, 70, 40)))["exact"], 1)
        shy = outcome(read(box=(20, 10, 69, 40)))
        self.assertEqual((shy["exact"], shy["missed"], shy["extras"], shy["digit_exact"]), (0, 1, 1, 0))
        self.assertEqual((shy["high_wrong"], shy["high_mislocated"], shy["high_wrong_text"]), (1, 1, 0))
        self.assertEqual((outcome()["missed"], outcome()["extras"]), (1, 0))
        duplicate = outcome(read(), read())
        self.assertEqual((duplicate["exact"], duplicate["matched"], duplicate["extras"]), (0, 1, 1))
        split = outcome(read(VALUE[:3], (20, 10, 40, 40)), read(VALUE[3:], (40, 10, 120, 40)))
        self.assertEqual((split["multiple"], split["text_exact"], split["digit_value"]), (1, 0, 0))

    def test_script_punctuation_zero_and_currency_are_distinct(self):
        expected = {"৳০1,2৩৪.৫৬": (0, 1, 1, 1, 0, 0, 0, 0),
                    "৳০১,২৩.৪৫৬": (1, 1, 0, 0, 1, 1, 0, 0),
                    "৳০1,২৩৪৫৬": (0, 1, 1, 0, 1, 0, 0, 0),
                    "০১,২৩৪.৫৬": (1, 1, 0, 0, 0, 0, 1, 0),
                    "৳১,২৩৪.৫৬": (0, 0, 0, 0, 0, 0, 0, 1)}
        keys = ("digit_exact", "digit_value", "digit_script_changed", "script_only",
                "punctuation_changed", "punctuation_only", "currency_changed", "dropped_zero")
        for text, flags in expected.items():
            with self.subTest(text=text):
                c = m.measure(ref(), [read(text)])
                self.assertEqual((c["exact"], c["high_wrong_answer"], c["positions"]), (0, 1, 1))
                self.assertEqual(tuple(c[k] for k in keys), flags)

    def test_score_boundary_and_empty_detection(self):
        empty = m.measure(ref(), [read("")])
        self.assertEqual((empty["matched"], empty["nonempty"], empty["empty_regions"]), (1, 0, 1))
        self.assertEqual((empty["high_wrong"], empty["high_wrong_answer"]), (1, 0))
        self.assertEqual(m.measure(ref(), [read("x", score=".989999")])["high_wrong"], 0)
        self.assertEqual(m.measure(ref(), [read("x")])["high_wrong"], 1)

    def test_correct_pair_requires_order_and_no_extras(self):
        pair = ref("pair")
        both = [dict(w, score=1) for w in pair["words"]]
        self.assertEqual(m.measure(pair, both)["exact"], 1)
        reverse = m.measure(pair, both[::-1])
        self.assertEqual((reverse["matched"], reverse["positions"], reverse["exact"]), (2, 0, 0))
        wrong = m.measure(pair, [dict(a, text=b["text"]) for a, b in zip(both, both[::-1])])
        self.assertEqual((wrong["matched"], wrong["positions"], wrong["exact"]), (2, 1, 0))
        self.assertEqual(m.measure(pair, both + [read("")])["exact"], 0)

    def test_pair_overlap_is_descriptive(self):
        pair = ref("pair")
        touch = read("x", (20, 10, 140, 40))
        sliver = read("x", (20, 10, 141, 40))
        self.assertEqual(m.measure(pair, [touch])["overlaps_both"], 0)
        for words in ([sliver], [sliver, read("y", RIGHT)]):
            c = m.measure(pair, words)
            self.assertEqual((c["overlaps_both"], c["exact"]), (1, 0))
            self.assertEqual((c["singleton_overlaps_both"], c["high_wrong_answer"]),
                             (int(len(words) == 1),)*2)

    def test_blank_controls(self):
        for words, flags in [([], (1, 0, 0)), ([read("")], (0, 1, 0)),
                             ([read(""), read("x")], (0, 1, 1))]:
            c = m.measure(ref("blank"), words)
            self.assertEqual((c["exact"], c["detected"], c["nonempty"]), flags)

    def test_agree_on_one_exact_box_and_nonempty_spelling(self):
        cases = ([], [read("")], [read(score=".98")], [read(box=(21, 10, 120, 40))],
                 [read("another")], [read(), read()])
        for last in cases:
            self.assertFalse(m.agrees([[read()], [read()], last]))
        self.assertFalse(m.agrees([[read("")]]*3))
        self.assertTrue(m.agrees([[read("A\u0301")], [read("Á")], [read("Á", score="1")]]))
        wrong = [[read("wrong")]]*3
        self.assertEqual(m.agreement(wrong, [m.measure(ref(), w) for w in wrong])["errors"], 1)
        with self.assertRaises(ValueError):
            m.agrees(wrong[:2])

    def test_coverage_and_conditional_error_use_different_denominators(self):
        table = m._table()
        for observations in ([[read()]]*3, [[read("x")]]*3, [[], [read()], [read()]]):
            counts = [m.measure(ref(), words) for words in observations]
            m._add(table, ["single"], counts, m.agreement(observations, counts))
        rule = m._finish(table)["agreement"]["single"]
        self.assertEqual((rule["covered"], rule["errors"]), (2, 1))
        self.assertEqual((rule["coverage"], rule["error_fraction"], rule["error_given_covered"]),
                         (2/3, 1/3, .5))

    def test_identical_box_checks_consume_duplicates_once(self):
        left = [read("Á"), read("b", RIGHT)]
        right = [read("A\u0301", score="1"), read("z"), read("c", RIGHT)]
        c = m.compare(left, right, m.measure(ref(), left), m.measure(ref(), right))
        self.assertEqual((c["same_box"], c["same_positions"], c["changed_raw"]), (2, 0, 2))
        self.assertEqual((c["changed_text"], c["changed_score"]), (1, 1))


class DesignTests(unittest.TestCase):
    def test_captures_must_retain_words_and_factors(self):
        triple = [ref(capture=c) for c in m.CAPTURES]
        self.assertEqual(m._groups(triple), {"a": {"original": 0, "jpeg78": 1, "jpeg48": 2}})
        for change in (dict(id=triple[0]["id"]), dict(capture="jpeg78"), dict(group="b"),
                       dict(leading=1), dict(contrast=200), dict(words=[dict(text=VALUE, box=list(RIGHT))])):
            with self.assertRaises(ValueError):
                m._groups(triple[:2] + [dict(triple[2], **change)])
        with self.assertRaises(ValueError):
            m._groups(triple[:2])
        with self.assertRaises(ValueError):
            m.score(triple, streams(3))

    def test_exact_population_including_controls(self):
        sources = [ref("blank") for _ in range(64)]
        for script in m.DESIGN["script"]:
            sources += [dict(ref("pair"), script=script) for _ in range(64)]
        for levels in product(*m.DESIGN.values()):
            for j in range(12):
                first = ("ascii", "bengali")[j % 2]
                label = ("0" if j < 6 else "1") + "1" * (4+j%4) + ".11"
                r = dict(ref(), **dict(zip(m.DESIGN, levels)))
                r.update(first=first, length=7+j%4, leading=j < 6)
                r["words"][0]["text"] = label
                sources.append(r)
        m._population(sources)
        for i, bad in [(0, sources[-1]), (64, sources[-1]), (256, sources[-1]),
                       (256, dict(sources[256], leading=False))]:
            changed = sources.copy()
            changed[i] = bad
            with self.assertRaises(ValueError):
                m._population(changed)

    def test_no_missing_reader_or_seed_or_capture(self):
        predictions = streams(2)
        m._streams(predictions, 2)
        bad = deepcopy(predictions)
        bad.pop("line")
        with self.assertRaises(ValueError):
            m._streams(bad, 2)
        for replace in ({"1217": [[], []]}, {1217.: [[], []]}, {1217: [[]]}, {1217: [None, []]}):
            bad = deepcopy(predictions)
            bad["original"].pop(1217)
            bad["original"].update(replace)
            with self.assertRaises(ValueError):
                m._streams(bad, 2)

    def test_observations_use_exact_scores_and_integer_boxes(self):
        predictions = streams(1)
        predictions["line"][1219][0] = [read()]
        m._streams(predictions, 1)
        for invalid in ({"box": [0, 0, 513, 1]}, {"box": [0, 0, 10., 10]}, {"unused": 1},
                        {"score": Decimal("NaN")}, {"score": Decimal("0.98999999999999999999")},
                        {"score": .99}, {"score": -1}):
            predictions["line"][1219][0] = [dict(read(), **invalid)]
            with self.assertRaises(ValueError):
                m._streams(predictions, 1)


@unittest.skipIf(np is None, "NumPy required for paired intervals")
class ContrastTests(unittest.TestCase):
    def test_joint_resampling_including_nonuniform_strata(self):
        # Compare to explicit shared source indices, independently of the
        # multiplicity matrix. Reverse insertion order and mix reader effects.
        x = np.random.default_rng(123).integers(0, 2, size=(10, 9, 3))
        sample = {j: (("single", "sample") if j < 8 else ("single",), x[j]) for j in reversed(range(10))}
        stats = m.estimate(sample, draws=500)
        index = np.random.Generator(np.random.PCG64(8301)).integers(0, 10, (500, 10))
        for name, (new, old) in m.CONTRASTS.items():
            dif = x[:, m.CELLS.index(new)] - x[:, m.CELLS.index(old)]
            for label, count in (("single", 10), ("sample", 8)):
                mask = index < count
                for j, reader in enumerate((*m.SEEDS, None)):
                    item = stats[name]["seeds"][reader] if reader else stats[name]["pooled"]
                    point = item[label]
                    selected = dif[:, j:j+1] if reader else dif
                    net = selected.sum(axis=1)
                    raw = 100 * (net[index]*mask).sum(axis=1) / (mask.sum(axis=1)*selected.shape[1])
                    self.assertEqual(point["interval_pp"], np.percentile(raw, [2.5, 97.5]).tolist())
                    self.assertEqual(point["up"], (net[:count] > 0).sum())
                    self.assertEqual(point["down"], (net[:count] < 0).sum())
                    self.assertEqual(point["tied"], (net[:count] == 0).sum())
                    self.assertEqual(point["gained"], (selected[:count] > 0).sum())
                    self.assertEqual(point["lost"], (selected[:count] < 0).sum())
        x[-1, 0, 0] = 2
        with self.assertRaises(ValueError):
            m.estimate(sample, draws=2)

    def test_unbalanced_scope_fails_if_a_draw_loses_it(self):
        rows = {i: (("single", "stratum") if i else ("single",), np.zeros((9, 3))) for i in (0, 1)}
        with self.assertRaisesRegex(ValueError, "Empty stratum"):
            m.estimate(rows, draws=100)

    def test_small_all_paths_with_agreement_and_all_controls(self):
        # Only replace the expected roster size and the fixed design gate,
        # leaving ID and triple checks, directions, denominators and draws intact.
        refs = [ref(kind, g, c) for g, kind in zip("abcd", ("single", "single", "pair", "blank"))
                for c in m.CAPTURES]
        Random(39).shuffle(refs)
        predictions = streams(len(refs))
        for mode, seeds in predictions.items():
            for seed, stream in seeds.items():
                for i, r in enumerate(refs):
                    if r["kind"] == "single":
                        wrong = mode == "original" and (r["capture"] == "jpeg78"
                                                       or (r["capture"] == "jpeg48" and r["group"] == "a"))
                        stream[i] = [read("x" if wrong else VALUE)]
                    elif r["kind"] == "pair":
                        stream[i] = [read("x", (20, 10, 240, 40))]
                    elif seed == 1219:
                        stream[i] = [read("x")]
        with patch.object(m, "COUNTS", {"single": 2, "pair": 1, "blank": 1}), patch.object(m, "_population"):
            out = m.score(refs, predictions)
            # A zero upper bound cannot establish a compression loss.
            for stream in predictions["original"].values():
                for i, r in enumerate(refs):
                    if r["group"] == "b" and r["capture"] == "jpeg78":
                        stream[i] = [read()]
            zero = m.score(refs, predictions)["primary"]
        self.assertEqual(zero["interval_pp"], [-100., 0.])
        self.assertFalse(zero["compression_loss"])
        json.dumps(out, sort_keys=True, allow_nan=False)
        primary = out["primary"]
        self.assertEqual((primary["n"], primary["sources"], primary["lost"]), (6, 2, 6))
        self.assertEqual(primary["interval_pp"], [-100., -100.])
        self.assertTrue(primary["compression_loss"])
        self.assertEqual(len(out["paired"]), 9)
        self.assertEqual(out["bootstrap"]["draws"], 5000)
        paired = out["paired"]["robust-original/jpeg48"]
        self.assertEqual(paired["pooled"]["single"]["gained_same_positions"], 3)
        self.assertEqual(paired["agreement"]["single"]["errors_lost"], 1)
        table = out["methods"]["original"]["jpeg48"]
        self.assertEqual(table["pooled"]["blank"]["detected"], 1)
        self.assertEqual(table["pooled"]["pair"]["singleton_overlaps_both"], 3)
        rules = table["agreement"]
        self.assertEqual(rules["single"]["coverage"], 1.)
        self.assertEqual(rules["single"]["error_given_covered"], .5)
        self.assertEqual(rules["pair"]["errors"], 1)
        self.assertEqual(rules["blank"]["coverage"], 0.)
        self.assertIsNone(rules["blank"]["error_given_covered"])


if __name__ == "__main__":
    unittest.main()
