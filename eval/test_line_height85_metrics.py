"""Invented full-size paired panels. No original data, files or models."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

if __package__:
    from . import line_height85_metrics as m, test_line_variation_metrics as fixture
else:
    import line_height85_metrics as m
    import test_line_variation_metrics as fixture


def panel():
    refs, samples, _ = fixture.panel()
    runs = dict(uniform=samples["original"], adaptive=samples["both"])
    return refs, runs, samples["shape"]


def correct(refs):
    return {k: [r.text if r.text != "ঘ" else "" for r in refs.lines] for k in m.METHODS}


class Height(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs, cls.runs, cls.archived = panel()
        cls.report = m.score(cls.refs, cls.runs, archived=cls.archived)
        cls.scopes = cls.report["scopes"]
        # Independently apply #61 to the same invented streams, with its own
        # fixed four arm names. Shared measurements must agree exactly.
        old_runs = dict(original=cls.runs["uniform"], both=cls.runs["adaptive"],
                        shape=cls.archived, stroke=cls.archived)
        cls.legacy = m.old.score(cls.refs, old_runs, archived={k: cls.archived[k] for k in m.SEEDS})

    def test_legacy_totals_directions_and_coverage(self):
        self.assertEqual(self.report["primary"], "scopes/strict/pooled/contrasts/adaptive/delta_pp/ger")
        for scope, n in (("strict",564), ("overlap",138), ("all",702)):
            for method in ("pooled", *m.METHODS):
                new = self.scopes[scope][method]
                old = self.legacy["scopes"][scope][method]
                for arm, alias in (("uniform","original"), ("adaptive","both")):
                    self.assertEqual(new["arms"][arm], old["arms"][alias])
                    self.assertEqual(new["arms"][arm]["n"], n*(3 if method == "pooled" else 1))
                delta = new["contrasts"]["adaptive"]
                self.assertEqual({k:delta[k] for k in old["contrasts"]["both"]}, old["contrasts"]["both"])
                hist = self.report["archived"][scope][method]
                self.assertEqual(hist["baseline"], old["arms"]["shape"])
                self.assertEqual(hist["delta_counts"], {k:-v for k,v in old["contrasts"]["shape"]["delta_counts"].items()})
                if method in self.legacy["archived"][scope]:
                    expected = self.legacy["archived"][scope][method]
                    self.assertEqual({k:hist[k] for k in expected}, expected)

    def test_primary_folders_and_undefined_draws(self):
        strict = self.scopes["strict"]["pooled"]
        self.assertEqual([strict["arms"][arm]["g_err"] for arm in m.ARMS], [6,5])
        self.assertEqual([r["n"] for r in strict["folders"]],
                         [3*sum(r.strict and r.folder == j for r in self.refs.lines) for j in range(8)])
        stats = strict["arms"]["adaptive"]
        self.assertEqual((stats["unseen_lines"], stats["unseen_cp"], stats["empty_on_nonempty"]), (3,3,3))
        primary = strict["contrasts"]["adaptive"]
        self.assertEqual(primary["folder_ger"], [-1,0,-1,0,0,0,0,1])
        self.assertEqual(primary["delta_pp"]["ger"], -100/1692)
        self.assertEqual(primary["bootstrap"]["metrics"]["digit_script"],
                         dict(undefined_draws=8**8, paired_95_pp=None))
        overlap = self.scopes["overlap"]["pooled"]["contrasts"]["adaptive"]
        self.assertEqual(overlap["bootstrap"]["metrics"]["ger"]["undefined_draws"], 7**8)
        self.assertEqual(overlap["folder_ger_pp"][1:], [None]*7)
        for scope in self.scopes.values():
            for method in scope.values():
                folder = method["folders"]
                top = [x["g_err"]["adaptive"]-x["g_err"]["uniform"] for x in folder]
                denom = [x["g_ref"] for x in folder]
                bs = method["contrasts"]["adaptive"]["bootstrap"]
                self.assertEqual(bs["draws"], 8**8)
                self.assertEqual(bs["metrics"]["ger"], fixture.ordered_interval(top, denom))

    def test_cancelling_changes_and_normalization(self):
        events = self.scopes["overlap"]["pooled"]["contrasts"]["adaptive"]
        self.assertEqual((events["digits_ok_gained"], events["digits_ok_lost"]), (1,1))
        self.assertEqual((events["value_ok_lost"], events["changed_script_only"]), (1,1))
        self.assertEqual((events["conj_gained"], events["invented_digits_gained"]), (1,1))
        self.assertEqual((events["changed_raw"], events["changed_normalized"]), (4,3))
        self.assertEqual((events["literal_gained"], events["literal_lost"], events["exact_lost"]), (1,3,2))
        text = json.dumps(self.report, allow_nan=False, ensure_ascii=False)
        for private in ("খ", "ঘ", "ক্ত", "০৭", '"text"', '"slot"', '"characters"'):
            self.assertNotIn(private, text)

    def test_position_recovery_is_not_edit_reduction(self):
        rows = list(self.refs.lines)
        rows[0] = replace(rows[0], text="ক ত")
        rows[1] = replace(rows[1], text="ক খ")
        refs = replace(self.refs, lines=tuple(rows))
        base, treatment = correct(refs), correct(refs)
        # Removing an insertion changes edit distance with every reference
        # unit correct already. A shifted substitution changes which unit is
        # correct while leaving edit distance unchanged.
        base["beam"][0] = "ক ত খ"
        base["prior"][1], treatment["prior"][1] = "ক ত", "ত খ"
        result = m.score(refs, dict(uniform=base, adaptive=treatment), archived=correct(refs))
        beam = result["scopes"]["strict"]["beam"]["contrasts"]["adaptive"]
        prior = result["scopes"]["strict"]["prior"]["contrasts"]["adaptive"]
        for kind, prefix, removed in (("cp","cp",2), ("word","w",1)):
            self.assertEqual((beam[kind+"_gained"],beam[kind+"_lost"]), (0,0))
            self.assertEqual((prior[kind+"_gained"],prior[kind+"_lost"]), (1,1))
            self.assertEqual((beam[prefix+"_err_removed"], beam[prefix+"_err_added"]), (removed,0))
            self.assertEqual((prior[prefix+"_err_removed"], prior[prefix+"_err_added"]), (0,0))

    def test_registered_gates_and_boundaries(self):
        # Two seeds improve in all eight strict folders. The third seed ties.
        runs = {k:correct(self.refs) for k in m.ARMS}
        for seed in m.SEEDS[:2]:
            runs["uniform"][seed][:8] = ["খ"]*8
        result = m.score(self.refs, runs, archived=self.archived)
        strict = result["scopes"]["strict"]
        status = result["gates"]
        self.assertTrue(status["advance"])
        self.assertEqual(status["decision"], "independent_comparison")
        self.assertEqual((status["improved_seeds"],status["prior_g_err_change"],status["failed"]), (2,0,[]))
        self.assertLess(status["paired_95_pp"][1], 0)
        self.assertFalse(self.report["gates"]["advance"])
        self.assertEqual(self.report["gates"]["decision"], "keep_existing")
        for key in ("exact","conj_ok","digits_ok","invented_digits","prior_g_err","two_seeds_improve"):
            trial = deepcopy(strict)
            pooled = trial["pooled"]["contrasts"]["adaptive"]
            if key == "two_seeds_improve":
                trial[m.SEEDS[1]]["contrasts"]["adaptive"]["delta_counts"]["g_err"] = 0
            elif key == "prior_g_err":
                trial["prior"]["contrasts"]["adaptive"]["delta_counts"]["g_err"] = 1
            else:
                pooled["delta_counts"][key] = 1 if key == "invented_digits" else -1
            decision = m.gates(trial)
            self.assertFalse(decision["advance"])
            self.assertEqual(decision["failed"], [key])
        for interval in (None, [-1., 0.], [-1., .001]):
            trial = deepcopy(strict)
            ger = trial["pooled"]["contrasts"]["adaptive"]["bootstrap"]["metrics"]["ger"]
            ger["paired_95_pp"] = interval
            self.assertEqual(m.gates(trial)["failed"], ["primary_upper_below_zero"])
        # Value-only safety is reported. Only exact digit sequences gate #85.
        strict["pooled"]["contrasts"]["adaptive"]["delta_counts"]["value_ok"] = -1
        self.assertTrue(m.gates(strict)["advance"])

    def test_invalid_streams_and_mappings(self):
        a = self.runs["adaptive"]
        for invalid in (dict(self.runs, third=a), dict(adaptive=a), dict(self.runs, uniform={}),
                        dict(self.runs, adaptive=dict(a, other=[]))):
            with self.assertRaises(ValueError):
                m.score(self.refs, invalid, archived=self.archived)
        for bad in (None, {}, {k:self.archived[k] for k in m.SEEDS}, dict(self.archived, prior=[""]*701)):
            with self.assertRaises(ValueError):
                m.score(self.refs, self.runs, archived=bad)
        for seq in ([""]*701, [""]*703, "ক"*702, *([x]+[""]*701 for x in (False,None,"ঘ","ক"*129))):
            with self.assertRaises(ValueError):
                m.score(self.refs, dict(self.runs, adaptive=dict(a, beam=seq)), archived=self.archived)
        for change in (dict(slot=True),dict(strict=False),dict(folder=8),dict(bucket=768),dict(text="")):
            refs = replace(self.refs, lines=(replace(self.refs.lines[0], **change), *self.refs.lines[1:]))
            with self.assertRaises(ValueError):
                m.score(refs, self.runs, archived=self.archived)


if __name__ == "__main__":
    unittest.main()
