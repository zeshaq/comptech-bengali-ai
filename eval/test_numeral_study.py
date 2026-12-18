import unittest

import numpy as np

import numeral_study as study


class NumberStudyTests(unittest.TestCase):
    def setUp(self):
        self.ref = dict(label="০1.২", words=[dict(text="০1.২", box=[1, 1, 11, 11])], value_index=0, script_index=1)
        self.word = dict(text="০1.২", box=[1, 1, 11, 11], score=.99)

    def result(self, **kw):
        return study.observation(self.ref, [{**self.word, **kw}])

    def test_position_is_part_of_success(self):
        self.assertEqual(self.result(box=[1, 1, 6, 11])["exact"], 1)
        r = self.result(box=[1, 1, 5, 11])
        self.assertEqual((r["exact"], r["misplaced"], r["high"]), (0, 1, 0))
        self.assertEqual(study.observation(self.ref, [])["omitted"], 1)
        r = study.observation(self.ref, [self.word, self.word])
        self.assertEqual((r["exact"], r["value"], r["split"]), (0, 0, 1))

    def test_separate_value_script_and_punctuation(self):
        self.assertEqual(self.result()["exact"], 1)
        r = self.result(text="০১.২")
        self.assertEqual((r["exact"], r["value"], r["script_only"], r["script_slot"]), (0, 1, 1, 0))
        self.assertEqual((r["high_wrong"], r["high_value_error"]), (1, 0))
        r = self.result(text="০1,২")
        self.assertEqual((r["digit_string"], r["punctuation_or_letters"], r["leading_exact"]), (1, 1, 0))
        r = self.result(text="1.২")
        self.assertEqual((r["value"], r["drop_zero"], r["high_value_error"], r["script_slot"]), (0, 1, 1, 0))
        self.assertFalse(self.result(text="", score=.98999)["high"])
        self.assertEqual(self.result(text="০১.২")["slot_1_to_১"], 1)
        self.assertNotIn("aligned_slots", self.result(text="1.২"))

    def test_pairs_require_both_endpoints(self):
        grid = {v+"_"+s: self.result() for s in study.SPELLINGS for v in ("a", "b")}
        self.assertEqual(set(study.interventions(grid).values()), {4})
        grid["a_bengali_flip"] = self.result(text="০১.২")
        z = study.interventions(grid)
        self.assertEqual((z["value_pair_exact"], z["script_pair_exact"], z["value_pair_value"]), (3, 3, 4))
        self.assertEqual((z["script_pair_edited_digit"], z["value_pair_edited_digit"]), (3, 4))

    def test_resample_groups_and_average_seeds(self):
        grid = {v+"_"+s: self.result() for s in study.SPELLINGS for v in ("a", "b")}
        wrong = {k: self.result(text="1.২") if k.endswith("_flip") else v for k, v in grid.items()}
        a, b = {1: grid, 2: grid}, {1: wrong, 2: wrong}
        draws = np.array([[1, 1], [0, 0]])
        for scope, delta in (("homogeneous", 0), ("mixed", -100/3)):
            summary = study.compare([a, a, b], [b, b, a], scope, "exact", draws)
            self.assertAlmostEqual(summary["mean_pp"], delta)
            self.assertAlmostEqual(summary["paired_95_pp"][0], delta)
            self.assertAlmostEqual(summary["paired_95_pp"][1], delta)
        self.assertEqual(summary["added"], [0, 0, 8])
        self.assertEqual(summary["lost"], [8, 8, 0])
        with self.assertRaises(ValueError):
            study.compare([a, a, b], [b, b, {1: grid, 5: grid}], scope, "exact", draws)

    def test_invalid_safetensors_header(self):
        with self.assertRaises(ValueError):
            study.checkpoint((1000000).to_bytes(8, "little"), b"", {})
