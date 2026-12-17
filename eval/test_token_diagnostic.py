"""Invented predictions only. No model, archived run or source documents."""
import json
import unittest
from unittest.mock import patch

from PIL import features

import field_contrast
import token_diagnostic as t


def row(i, ref="x", hyp="x", probs=(0.9, 1.0), first=0.0, capped=False):
    return dict(id=f"synthetic-{i}", ref=ref, hyp=hyp, tokens=len(probs), truncated=capped,
                token_probs=list(probs), first_eos=first)


class DiagnosticTests(unittest.TestCase):
    def test_exact_uses_the_development_normalizers(self):
        rows = [row(1, "‘কলম’ ।", "কলম৷"), row(2, "x y", "x  y"), row(3, "x", "‘’")]
        for kind in ("bn", "bps", "print"):
            result = t.metrics(rows, kind)
            values = result["positive"]
            self.assertEqual(values["exact"], 1 if kind == "print" else 2)
            self.assertEqual(values["empty"], 0 if kind == "print" else 1)
            self.assertIsNone(result["stop"]["auroc"])
            dumped = json.dumps(result, ensure_ascii=False, allow_nan=False)
            for forbidden in ("synthetic-", "কলম", "token_probs", "hyp"):
                self.assertNotIn(forbidden, dumped)

    def test_probability_scores_and_inclusive_thresholds(self):
        rows = [row(1), row(2, hyp="y", probs=[.99, .99]),
                row(3, probs=[.5, .5]), row(4, hyp="y", probs=[.49, 1.])]
        out = t.metrics(rows, "print")["positive"]
        self.assertAlmostEqual(out["avg_mean"], (.95 + .99 + .5 + .745) / 4)
        self.assertAlmostEqual(out["avg_min"], (.90 + .99 + .5 + .49) / 4)
        self.assertEqual((out["auroc_mean"], out["auroc_min"]), (.25, .5))
        for key, n in (("0.50", 3), ("0.90", 2), ("0.99", 1)):
            counts = out["thresholds"][key]
            self.assertEqual((counts["n"], counts["wrong"], counts["wrong_nonempty"]), (n, 1, 1))
            self.assertEqual((counts["coverage"], counts["risk"]), (n / 4, 1 / n))

    def test_auroc_ties_and_undefined_cases(self):
        # The lower positive wins once and ties twice. The higher wins three times.
        pairs = [(.7, 1), (.3, 0), (.7, 0), (.7, 0), (1., 1)]
        self.assertEqual(t._auroc(pairs), 5 / 6)
        self.assertEqual(t._auroc([(0., 1), (0., 0)]), .5)
        self.assertEqual(t._auroc([(1., 0), (0., 1)]), 0.)
        single = t.metrics([row(1)], "bn")["positive"]
        self.assertIsNone(single["auroc_mean"])
        self.assertIsNone(single["auroc_min"])
        self.assertIsNone(single["thresholds"]["0.99"]["risk"])
        self.assertEqual(single["thresholds"]["0.99"]["coverage"], 0.)
        self.assertIsNone(single["length"]["1-1"]["thresholds"]["0.50"]["coverage"])

    def test_omissions_caps_and_long_answers_remain_in_denominators(self):
        rows = [row(n, probs=[.99] * n) for n in (2, 16, 17, 64, 65, 256)]
        rows.extend([row(1, hyp="", probs=[.999], first=.999),
                     row(257, probs=[.99] * 256, capped=True)])
        out = t.metrics(rows, "bps")
        self.assertEqual(out["stop"]["fp"], 1)
        values = out["positive"]["thresholds"]["0.99"]
        self.assertEqual((values["n"], values["wrong"], values["caps"]), (8, 2, 1))
        self.assertEqual((values["empty"], values["eos_only"], values["wrong_nonempty"]), (1, 1, 1))
        by_length = out["positive"]["length"]
        self.assertEqual([b["n"] for b in by_length.values()], [1, 2, 2, 3])
        self.assertEqual(by_length["65-256"]["exact"], 2)

    def test_script_changes_value_changes_and_inventions(self):
        rows = [row(1, "০০৭", "007"), row(2, "007", "07"), row(3, "ঘর", "ঘর৩"),
                row(4, "০ ১", "০-১"), row(5, "০", "", [.999], first=.999)]
        v = t.metrics(rows, "bn")["positive"]
        self.assertEqual((v["digit_lines"], v["digit_changes"], v["script_only"]), (4, 3, 1))
        self.assertEqual((v["digit_value_changes"], v["invented_digits"]), (2, 1))
        self.assertEqual(v["thresholds"]["0.99"]["digit_value_changes"], 1)

    def test_reject_incoherent_trace_and_labels(self):
        good = row(1)
        for bad in (dict(tokens=0), dict(tokens=True), dict(tokens=3), dict(truncated=1),
                    dict(truncated=True), dict(token_probs=[]), dict(token_probs=[1., float("nan")]),
                    dict(token_probs=[0., .1]), dict(token_probs=[.9, True]), dict(first_eos=.95),
                    dict(first_eos=-.5), dict(first_eos=float("inf")), dict(ref="‘’"), dict(hyp=None),
                    dict(tokens=1, token_probs=[.9], first_eos=.9),
                    dict(tokens=1, token_probs=[.9], hyp="", first_eos=.8)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                t.metrics([dict(good, **bad)], "bn")
        for invalid in ([], [good, good]):
            with self.assertRaises(ValueError):
                t.metrics(invalid, "print")
        with self.assertRaises(ValueError):
            t.metrics([good], "unknown")


@unittest.skipUnless(field_contrast.FONT.exists() and features.check("raqm"), "needs Noto and RAQM")
class ContrastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = field_contrast.build()
        cls.rows = []
        for item, _, (_, value, mode) in cls.cases:
            if mode in ("blank", "faint"):
                prediction = row(0, hyp="", probs=[.5], first=.5)
            elif mode == "small":
                prediction = row(0, hyp="?", probs=[.4, 1.], first=.3)
            else:
                prediction = row(0, hyp=value)
            prediction.pop("ref")
            cls.rows.append(dict(prediction, **item))

    def test_blind_scoring_and_stop_orientation(self):
        score = t.metrics(self.rows, "contrast")
        self.assertEqual(score["paired"], dict(n=48, all_four_correct=0))
        self.assertEqual((score["blank"]["exact"], score["positive"]["exact"]), (48, 48))
        self.assertEqual(score["positive"]["empty"], 48)
        self.assertEqual(score["positive"]["digit_lines"], 108)
        self.assertEqual(score["modes"]["faint"]["lost_to_empty"], 48)
        self.assertEqual(score["modes"]["small"]["lost_exact"], 48)
        self.assertEqual(score["modes"]["normal"]["exact_and_blank_rejected"], 48)
        stop = score["stop"]
        self.assertEqual([stop[k] for k in ("tp", "fp", "tn", "fn")], [48, 48, 96, 0])
        self.assertAlmostEqual(stop["brier"], (.25 + 0 + .25 + .09) / 4)
        self.assertEqual(stop["auroc"], 5 / 6)
        self.assertEqual(score["modes"]["faint"]["stop"]["auroc"], .5)

    def test_high_scoring_blank_failures_and_pairing(self):
        changed = self.rows.copy()
        for i, (_, _, (_, value, mode)) in enumerate(self.cases):
            hyp = "9" if mode == "blank" else value
            changed[i] = dict(changed[i], hyp=hyp, tokens=2, token_probs=[.99, 1.], first_eos=.001)
        with patch.object(field_contrast, "build", return_value=self.cases):
            score = t.metrics(changed, "contrast")
            self.assertEqual(score["blank"]["thresholds"]["0.99"]["wrong_nonempty"], 48)
            self.assertEqual(score["stop"]["fn"], 48)
            self.assertEqual(score["paired"]["all_four_correct"], 0)
            for bad in (changed[:1], changed[::-1], [dict(changed[0], ref="")] + changed[1:],
                        [dict(changed[0], image_sha256="0" * 64)] + changed[1:]):
                with self.assertRaises(ValueError):
                    t.metrics(bad, "contrast")
            with patch.object(t, "CONTRAST", "0" * 64), self.assertRaises(ValueError):
                t.metrics(changed, "contrast")

    def test_greedy_eos_can_win_below_the_blank_threshold(self):
        rows = []
        for item, (_, _, (_, value, mode)) in zip(self.rows, self.cases, strict=True):
            if mode == "blank":
                rows.append(dict(item, first_eos=.40, token_probs=[.40]))
            else:
                rows.append(dict(item, hyp=value, tokens=2, first_eos=.02, token_probs=[.90, 1.]))
        with patch.object(field_contrast, "build", return_value=self.cases):
            out = t.metrics(rows, "contrast")
        self.assertEqual(out["paired"]["all_four_correct"], 48)
        self.assertEqual(out["blank"]["eos_only"], 48)
        self.assertEqual((out["stop"]["fn"], out["stop"]["auroc"]), (48, 1.))


if __name__ == "__main__":
    unittest.main()
