"""Entirely invented references, candidate strings and choices. No files or models."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

if __package__:
    from . import line_rerank82_metrics as study
    from . import test_line_variation_metrics as old
else:
    import line_rerank82_metrics as study
    import test_line_variation_metrics as old


def fixture():
    refs, runs, _ = old.panel()
    lines = list(refs.lines)
    lines[184] = replace(lines[184], text="ক্ত")
    refs = replace(refs, lines=tuple(lines))
    candidates = [[r.text if r.text != "ঘ" else ""]*16 for r in lines]
    ranks = {k: [0]*len(lines) for k in study.ARMS}
    for i in range(8):
        candidates[i][0] = candidates[i][15] = "খ"
        ranks["blend"][i], ranks["neural"][i] = 1, 15
    candidates[8][4], ranks["blend"][8] = "ক ", 4
    ranks["blend"][9] = 5
    candidates[10][2], ranks["blend"][10] = "খ", 2
    candidates[11] = ["খ"]*15+["ক"]
    ranks["neural"][11] = 15
    candidates[12][1], ranks["neural"][12] = "ক৭", 1
    for i, pair in enumerate((("ক৭", "ক"), ("কত 07", "ক্ত ০৭"), ("০৭", "৭"),
                              ("ক ।", "ক।"), ("ক", "ক৭"), ("ক্ত", "কত")), 179):
        candidates[i][0], candidates[i][1] = pair
        ranks["blend"][i] = 1
    for arm, source in zip(("original", "shape", "stroke", "both"), (*study.ARMS, "original"), strict=True):
        runs[arm]["prior"] = [options[i] for options, i in zip(candidates, ranks[source], strict=True)]
    return refs, candidates, ranks, runs


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs, cls.paths, cls.ranks, runs = fixture()
        cls.report = study.score(cls.refs, cls.paths, cls.ranks)
        cls.scopes = cls.report["scopes"]
        cls.previous = study.prior.score(cls.refs, runs)

    def test_exact_legacy_results_for_same_readings(self):
        for name, data in self.scopes.items():
            old_data = self.previous["scopes"][name]["prior"]
            self.assertEqual(data["arms"]["original"], old_data["arms"]["both"])
            for treatment, alias in (("blend", "shape"), ("neural", "stroke")):
                self.assertEqual(data["arms"][treatment], old_data["arms"][alias])
                self.assertEqual(data["contrasts"][treatment], old_data["contrasts"][alias])
        for arm in study.ARMS:
            strict, overlap, total = (self.scopes[k]["arms"][arm] for k in ("strict", "overlap", "all"))
            self.assertEqual((strict["n"], overlap["n"], total["n"]), (564, 138, 702))
            for key in total.keys()-{"percent"}:
                self.assertEqual(total[key], strict.get(key, 0)+overlap.get(key, 0))
            self.assertEqual((total["unseen_lines"], total["unseen_cp"], total["unseen_wrong"]), (1, 1, 1))
        text = json.dumps(self.report, ensure_ascii=False, allow_nan=False)
        for hidden in ("ক", "ঘ", "০৭", '"text"', '"slot"', '"characters"'):
            self.assertNotIn(hidden, text)

    def test_rank_changes_and_locked_original(self):
        self.assertEqual(self.report["primary"], "scopes/strict/contrasts/blend/delta_pp/ger")
        ranks = self.scopes["strict"]["ranks"]
        self.assertEqual(ranks["original"]["histogram"], [564]+[0]*15)
        b = ranks["blend"]
        self.assertEqual(b["histogram"], [553, 8, 1, 0, 1, 1]+[0]*10)
        self.assertEqual((b["moved"], b["rank_sum"], b["mean_rank"]), (11, 19, 19/564))
        self.assertEqual((b["moved_same_logical"], b["moved_same_normalized"]), (1, 2))
        self.assertEqual(ranks["neural"]["histogram"][15], 9)
        self.assertEqual(ranks["neural"]["moved_same_logical"], 8)
        c = self.scopes["strict"]["contrasts"]["blend"]
        self.assertEqual((c["exact_gained"], c["exact_lost"]), (8, 1))
        self.assertEqual((c["literal_gained"], c["literal_lost"]), (8, 2))
        self.assertEqual(c["delta_pp"]["ger"], -700/564)
        self.assertTrue(self.report["gates"]["advance"])

    def test_ceiling_retains_unselected_last_path_and_unknown(self):
        strict = self.scopes["strict"]
        limit = strict["ceiling"]
        self.assertEqual((limit["n"], limit["g_err"], limit["g_ref"], limit["exact"]), (564, 1, 564, 563))
        self.assertEqual(limit["paths"], 16*564)
        self.assertEqual(limit["ger"], 100/564)
        self.assertEqual(limit["distinct_logical"], limit["distinct_normalized"]+1)
        self.assertEqual(limit["literal"], 563)
        for arm, excess in zip(study.ARMS, (9, 2, 9), strict=True):
            r = strict["ranks"][arm]
            self.assertEqual((r["excess_g_err"], r["missed_available_exact"]), (excess, excess))
            self.assertEqual(r["at_minimum"], 564-excess)
        for scope, data in self.scopes.items():
            pilot = study.pilot
            min_edits = exact = 0
            for r, choices in zip(self.refs.lines, self.paths, strict=True):
                if scope != "all" and r.strict != (scope == "strict"):
                    continue
                measured = [pilot.measure(r.text, raw, self.refs.characters) for raw in set(choices)]
                min_edits += min(c["g_err"] for c in measured)
                exact += any(c["exact"] for c in measured)
            self.assertEqual((data["ceiling"]["g_err"], data["ceiling"]["exact"]), (min_edits, exact))

    def test_changes_keep_cancelling_losses(self):
        c = self.scopes["overlap"]["contrasts"]["blend"]
        for key in ("digits_ok", "invented_digits", "conj"):
            self.assertEqual((c[key+"_gained"], c[key+"_lost"]), (1, 1))
        self.assertEqual((c["value_ok_gained"], c["value_ok_lost"], c["changed_script_only"]), (0, 1, 1))
        self.assertEqual((c["changed_values"], c["changed_normalized"], c["changed_raw"]), (3, 5, 6))
        self.assertEqual(c["delta_counts"]["digits_ok"], 0)
        self.assertEqual(c["delta_counts"]["conj_ok"], 0)

    def test_ranks_preserve_zero_denominator_folders(self):
        for scope, report in self.scopes.items():
            for k, c in report["contrasts"].items():
                self.assertEqual(c["bootstrap"]["draws"], 8**8)
                self.assertEqual(len(report["folders"]), 8)
                den = [row["g_ref"] for row in report["folders"]]
                top = [row["g_err"][k]-row["g_err"]["original"] for row in report["folders"]]
                self.assertEqual(c["bootstrap"]["metrics"]["ger"], old.ordered_interval(top, den))
        metric = self.scopes["overlap"]["contrasts"]["blend"]["bootstrap"]["metrics"]
        self.assertEqual(metric["ger"]["undefined_draws"], 7**8)
        self.assertEqual(metric["digit_value"], dict(undefined_draws=7**8, paired_95_pp=[-50., -50.]))
        self.assertEqual(self.scopes["strict"]["contrasts"]["neural"]["bootstrap"]["metrics"]["digit_script"],
                         dict(undefined_draws=8**8, paired_95_pp=None))

    def test_strict_primary_safeguards(self):
        contrast = self.scopes["strict"]["contrasts"]["blend"]
        for key in ("exact", "conj_ok", "digits_ok", "value_ok", "invented_digits"):
            other = deepcopy(contrast)
            other["delta_counts"][key] = 1 if key == "invented_digits" else -1
            status = study.gates(other)
            self.assertTrue(status["primary_supported"])
            self.assertFalse(status["safeguards"][key] or status["advance"])
        for bounds in ([-1, 0], [-1, 0.001], None):
            other = deepcopy(contrast)
            other["bootstrap"]["metrics"]["ger"]["paired_95_pp"] = bounds
            self.assertFalse(study.gates(other)["advance"])

    def test_malformed_choices_or_unselected_logical_paths(self):
        for invalid in (dict(self.ranks, extra=[]), {"original": self.ranks["original"]},
                        dict(self.ranks, original=[1]*702), dict(self.ranks, neural=[0]*701),
                        *(dict(self.ranks, blend=[0]*701+[x]) for x in (-1, 16, None, False, 1.0))):
            self.assertRaises(ValueError, study.score, self.refs, self.paths, invalid)
        for first in ([""]*17, [""]*15, "", None, *([""]*14+[bad, ""] for bad in (False, "ঘ", "ক"*129))):
            self.assertRaises(ValueError, study.score, self.refs, [first, *self.paths[1:]], self.ranks)
        self.assertRaises(ValueError, study.score, self.refs, self.paths[:-1], self.ranks)
        for mutation in (dict(strict=False), dict(strict=1), dict(bucket=768), dict(slot=False),
                         dict(folder=8), dict(folder=-1), dict(text="")):
            rows = (replace(self.refs.lines[0], **mutation), *self.refs.lines[1:])
            self.assertRaises(ValueError, study.score, replace(self.refs, lines=rows), self.paths, self.ranks)


if __name__ == "__main__":
    unittest.main()
