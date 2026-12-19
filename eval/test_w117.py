"""Checks for the W117 harness: the pinned Pages 110 measure, the two lines and the counts."""
from pathlib import Path
import unittest

import w117
import pages110

EVAL = Path(w117.__file__).resolve().parent


class Pins(unittest.TestCase):
    def test_the_measure_and_scorer_are_the_pinned_pages110_and_real114_code(self):
        # _pins() raises unless every pinned file hashes to its pin, so passing proves the formula
        # and the scorer are the exact Pages 110 and Real 114 code the protocol names.
        w117._pins()
        self.assertEqual(w117.PINS["pages110.py"],
                         "bcdb886cdedf99738e2744279d910c367ce5cc0075b3859db65795f1f6ac33a2")
        self.assertEqual(w117.PINS["pages109.py"],
                         "ebacb8560540227e979c80a07529d8f2d6ad765f1deb2ff940be8fab0f170752")
        self.assertEqual(w117.PINS["pages104.py"],
                         "71145385038e810e803278b0ad850011b5e2934314e3fc01614ffba0d9f7d86f")
        self.assertEqual(w117.PINS["real114_text.py"],
                         "31bc7da34ea6260cfb83e0f5bc78f3ea61a0a12498809672c87ba4ca601929b7")
        self.assertEqual(sorted(p.name for p in EVAL.glob("*.py") if p.name in w117.PINS),
                         sorted(w117.PINS))

    def test_the_threshold_and_bound_are_pages110s(self):
        self.assertEqual(w117.WIDE, 565)
        self.assertEqual(w117.WIDE, pages110.THRESHOLDS["wide"])
        self.assertEqual(w117.WIDE_FALSE_BOUND, (146, 424))
        self.assertEqual(w117.REAL114_TEST_LOCK,
                         "a461ee0471cea64aeaec25d6a92169c4668505a6fec81dfd39a5ad37fe8f156f")
        self.assertEqual(w117.MEASURE_VERSION, "w117-measure-1")


def fact(error, referred, complete=False, steepness=None):
    return dict(error=error, referred=referred, complete=complete, steepness=steepness)


class Lines(unittest.TestCase):
    def test_no_referral_catches_nothing_and_fails_coverage(self):
        facts = [fact(True, False) for _ in range(10)] + [fact(False, False) for _ in range(90)]
        outcomes, lines = w117._tally(facts)
        self.assertEqual((outcomes["referred_error"], outcomes["automatic_error"]), (0, 10))
        self.assertEqual((outcomes["referred_clean"], outcomes["automatic_clean"]), (0, 90))
        self.assertEqual(lines["coverage"]["rate"], 0.0)
        self.assertFalse(lines["coverage"]["met"])
        self.assertEqual(lines["false_referral"]["rate"], 0.0)
        self.assertTrue(lines["false_referral"]["met"])
        self.assertFalse(lines["met"])

    def test_nine_in_ten_coverage_passes_and_eight_in_ten_fails(self):
        nine = [fact(True, True, True) for _ in range(9)] + [fact(True, False)] + \
            [fact(False, False) for _ in range(90)]
        self.assertTrue(w117._tally(nine)[1]["coverage"]["met"])
        eight = [fact(True, True) for _ in range(8)] + [fact(True, False) for _ in range(2)] + \
            [fact(False, False) for _ in range(90)]
        outcomes, lines = w117._tally(eight)
        self.assertEqual(lines["coverage"]["rate"], 0.8)
        self.assertFalse(lines["coverage"]["met"])
        self.assertFalse(lines["met"])

    def test_false_referral_at_the_bound_passes_and_above_it_fails(self):
        at = [fact(False, True) for _ in range(146)] + [fact(False, False) for _ in range(278)]
        _, lines = w117._tally(at)
        self.assertEqual(lines["false_referral"]["rate"], 146 / 424)
        self.assertTrue(lines["false_referral"]["met"])
        over = [fact(False, True) for _ in range(147)] + [fact(False, False) for _ in range(277)]
        _, lines = w117._tally(over)
        self.assertGreater(lines["false_referral"]["rate"], 146 / 424)
        self.assertFalse(lines["false_referral"]["met"])

    def test_referred_complete_counts_only_complete_clean_referred_pages(self):
        facts = [fact(True, True, True), fact(True, True, False), fact(False, True, True),
                 fact(True, False, True)]
        outcomes, _ = w117._tally(facts)
        self.assertEqual(outcomes["referred_complete"], 1)
        self.assertEqual(outcomes["referred_error"], 2)
        self.assertEqual(outcomes["referred_clean"], 1)

    def test_aside_counts_report_the_set_asides_and_the_kept_total(self):
        ledger = [{"aside": True, "aside_reason": "lines"}, {"aside": True, "aside_reason": "lines"},
                  {"aside": True, "aside_reason": "width"}, {"aside": True, "aside_reason": "both"},
                  {"aside": False, "aside_reason": None}, {"aside": False, "aside_reason": None}]
        self.assertEqual(w117._aside_counts(ledger), {"lines": 2, "width": 1, "both": 1, "kept": 2})


class Statistics(unittest.TestCase):
    def test_ranking_counts_a_tie_as_half_a_win(self):
        facts = [dict(error=True, steepness=100), dict(error=True, steepness=200),
                 dict(error=False, steepness=150), dict(error=False, steepness=250)]
        r = w117._ranking(facts)
        self.assertEqual((r["with_error"], r["without_error"]), (2, 2))
        self.assertEqual(r["error_page_scores_lower"], 0.75)
        tie = [dict(error=True, steepness=100), dict(error=False, steepness=100)]
        self.assertEqual(w117._ranking(tie)["error_page_scores_lower"], 0.5)

    def test_ranking_is_none_without_both_kinds(self):
        self.assertIsNone(w117._ranking([dict(error=True, steepness=1)])["error_page_scores_lower"])

    def test_spread_ignores_missing_steepness(self):
        facts = [dict(steepness=v) for v in (300, 100, 200, None)]
        self.assertEqual(w117._spread(facts), dict(low=100, median=200, high=300))

    def test_complete_requires_everything_matched_and_nothing_extra(self):
        base = dict(words=5, words_read=5, numbers=2, numbers_read=2, marks=1, marks_read=1,
                    extra_words=0, extra_numbers=0, extra_marks=0)
        self.assertTrue(w117._complete(base))
        self.assertFalse(w117._complete(dict(base, words_read=4)))
        self.assertFalse(w117._complete(dict(base, numbers_read=1)))
        self.assertFalse(w117._complete(dict(base, extra_numbers=1)))


if __name__ == "__main__":
    unittest.main()