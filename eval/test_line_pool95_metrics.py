"""Invented 702-line CTC pools, predeclared decisions and independent aggregate checks."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

if __package__:
    from . import line_pool95_metrics as m, test_line_variation_metrics as old
else:
    import line_pool95_metrics as m
    import test_line_variation_metrics as old


def fixture():
    refs, _, _ = old.panel()
    lines = list(refs.lines)
    lines[9] = replace(lines[9], text=refs.characters[130])
    lines[12] = replace(lines[12], text="কক")
    lines[184] = replace(lines[184], text="ক্ত")
    refs = replace(refs, lines=tuple(lines))

    def spell(text):
        return [refs.characters.index(c)+1 for c in text]

    # The filler paths are all Cyrillic symbols absent from the synthetic references.
    filler = [[j] for j in range(5, 67)]
    paths = [[spell(r.text if r.text != "ঘ" else ""), *filler[:15]] for r in lines]
    ranks = {k: [0]*len(lines) for k in m.ARMS}
    for i in range(8):
        paths[i] = [spell("খ"), *filler[:62 if i == 0 else 15], spell("ক")]
        ranks["sequence"][i] = len(paths[i])-1
        if i < 4:
            ranks["frame"][i] = ranks["sequence"][i]
    # Two new paths preserve normalized readings. The second changes only a reserved ID.
    paths[8].append(spell("ক "))
    paths[9].append([162])
    ranks["sequence"][8:10] = [16, 16]
    paths[10][0], paths[10][15] = spell("খ"), spell("ক")
    ranks["sequence16"][10] = ranks["sequence"][10] = 15
    paths[11][0] = spell("খ")
    paths[11].append(spell("ক"))
    paths[12][0] = spell("খখ")
    paths[12].append(spell("ক"))
    ranks["sequence"][12] = 16
    for i, pair in enumerate((("ক৭", "ক"), ("কত 07", "ক্ত ০৭"), ("০৭", "৭"),
                              ("ক ।", "ক।"), ("ক", "ক৭"), ("ক্ত", "কত")), 179):
        paths[i][:2] = list(map(spell, pair))
        ranks["sequence16"][i] = ranks["sequence"][i] = 1
    return refs, paths, ranks


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs, cls.paths, cls.ranks = fixture()
        cls.report = m.score(cls.refs, cls.paths, cls.ranks)
        cls.scopes = cls.report["scopes"]
        cls.strict = cls.scopes["strict"]

    def test_original_pool_equals_study82(self):
        chars = self.refs.characters
        original = [["".join(chars[c-1] for c in path) for path in choices[:16]] for choices in self.paths]
        choices = dict(original=self.ranks["original"], blend=self.ranks["frame16"], neural=self.ranks["sequence16"])
        other = m.previous.score(self.refs, original, choices)
        for name, data in self.scopes.items():
            ref = other["scopes"][name]
            self.assertEqual(data["ceiling16"], ref["ceiling"])
            self.assertEqual(data["arms"]["original"], ref["arms"]["original"])
            for new, alias in (("frame16", "blend"), ("sequence16", "neural")):
                self.assertEqual(data["arms"][new], ref["arms"][alias])
                result = data["contrasts"][new].copy()
                result.pop("changed_path")
                self.assertEqual(result, ref["contrasts"][alias])

    def test_pool_limits_and_unselected_options(self):
        first, full = self.strict["ceiling16"], self.strict["ceiling"]
        self.assertEqual((first["exact"], first["g_err"], first["paths"]), (553, 12, 564*16))
        self.assertEqual((full["exact"], full["g_err"], full["paths"]), (562, 2, 564*16+59))
        self.assertEqual((full["duplicate_logical_lines"], full["distinct_logical"]-full["distinct_normalized"]),
                         (1, 1))
        self.assertEqual(full["distinct_logical"], full["paths"]-1)
        for scope, data in self.scopes.items():
            minimum = exact = 0
            for r, options in zip(self.refs.lines, self.paths, strict=True):
                if scope != "all" and r.strict != (scope == "strict"):
                    continue
                # Independent minimum, with one marker alias and no normalization deduplication.
                texts = ["".join(self.refs.characters[(131 if k == 162 else k)-1] for k in p) for p in options]
                units = [m.pilot.measure(r.text, s, self.refs.characters) for s in texts]
                minimum += min(c["g_err"] for c in units)
                exact += any(c["exact"] for c in units)
            self.assertEqual((data["ceiling"]["g_err"], data["ceiling"]["exact"]), (minimum, exact))

    def test_changed_path_and_changed_text(self):
        ranks = self.strict["ranks"]
        self.assertEqual(ranks["original"]["histogram"], [564]+[0]*63)
        seq = ranks["sequence"]
        self.assertEqual(seq["histogram"], [552]+[0]*14+[1, 10]+[0]*46+[1])
        self.assertEqual((seq["outside16"], seq["new_exact"], seq["moved"]), (11, 8, 12))
        self.assertEqual((seq["moved_same_logical"], seq["moved_same_normalized"]), (1, 2))
        self.assertEqual((seq["excess_g_err"], seq["missed_available_exact"], seq["at_minimum"]), (1, 1, 563))
        self.assertEqual((ranks["frame"]["outside16"], ranks["frame"]["new_exact"]), (4, 4))
        c = self.strict["contrasts"]
        self.assertEqual((c["sequence"]["changed_path"], c["sequence"]["changed_raw"],
                          c["sequence"]["changed_normalized"]), (12, 11, 10))
        self.assertEqual((c["sequence"]["exact_gained"], c["sequence"]["exact_lost"]), (9, 0))
        self.assertEqual((c["sequence"]["literal_gained"], c["sequence"]["literal_lost"]), (9, 1))
        self.assertEqual(c["sequence"]["delta_pp"]["ger"], -1000/565)
        for key in ("frame", "sequence"):
            self.assertEqual(c[key+"-"+key+"16"]["changed_path"], ranks[key]["outside16"])

    def test_all_contrasts_and_bootstraps(self):
        changes = {"frame16": 0, "sequence16": -1, "frame": -4, "sequence": -10,
                   "frame-frame16": -4, "sequence-sequence16": -9, "sequence-frame": -6, "sequence16-frame16": -1}
        self.assertEqual({k: v["delta_counts"]["g_err"] for k, v in self.strict["contrasts"].items()}, changes)
        for scope, data in self.scopes.items():
            self.assertEqual(len(data["folders"]), 8)
            den = [row["g_ref"] for row in data["folders"]]
            for name, result in data["contrasts"].items():
                a, b = m.PAIRS[name]
                top = [row["g_err"][b]-row["g_err"][a] for row in data["folders"]]
                self.assertEqual(result["folder_ger"], top)
                self.assertEqual(result["bootstrap"]["draws"], 8**8)
                self.assertEqual(result["bootstrap"]["metrics"]["ger"], old.ordered_interval(top, den))
        metrics = self.scopes["overlap"]["contrasts"]["sequence-frame"]["bootstrap"]["metrics"]
        self.assertEqual(metrics["ger"]["undefined_draws"], 7**8)
        self.assertEqual(metrics["digit_value"], dict(undefined_draws=7**8, paired_95_pp=[-50., -50.]))
        self.assertEqual(self.strict["contrasts"]["frame"]["bootstrap"]["metrics"]["digit_script"],
                         dict(undefined_draws=8**8, paired_95_pp=None))

    def test_aggregate_only_and_missing_character(self):
        for arm in m.ARMS:
            strict, familiar, total = (self.scopes[k]["arms"][arm] for k in ("strict", "overlap", "all"))
            self.assertEqual((strict["n"], familiar["n"], total["n"]), (564, 138, 702))
            self.assertEqual((total["unseen_lines"], total["unseen_cp"], total["unseen_wrong"]), (1, 1, 1))
            for key in total.keys()-{"percent"}:
                self.assertEqual(total[key], strict.get(key, 0)+familiar.get(key, 0))
        text = json.dumps(self.report, ensure_ascii=False, allow_nan=False)
        for hidden in ("ক", "ঘ", "০৭", '"text"', '"slot"', '"characters"'):
            self.assertNotIn(hidden, text)

    def test_lost_and_gained_digits_and_conjuncts(self):
        c = self.scopes["overlap"]["contrasts"]["sequence-frame"]
        for key in ("digits_ok", "invented_digits", "conj"):
            self.assertEqual((c[key+"_gained"], c[key+"_lost"]), (1, 1))
        self.assertEqual((c["value_ok_gained"], c["value_ok_lost"], c["changed_script_only"]), (0, 1, 1))
        self.assertEqual((c["changed_values"], c["changed_normalized"], c["changed_raw"]), (3, 5, 6))

    def test_strict_primary_safeguards(self):
        self.assertEqual(self.report["primary"], "scopes/strict/contrasts/sequence/delta_pp/ger")
        self.assertTrue(self.report["gates"]["advance"])
        primary = self.strict["contrasts"]["sequence"]
        for key in ("exact", "conj_ok", "digits_ok", "value_ok", "invented_digits"):
            other = deepcopy(primary)
            other["delta_counts"][key] = 1 if key == "invented_digits" else -1
            status = m.gates(other)
            self.assertTrue(status["primary_supported"])
            self.assertFalse(status["safeguards"][key] or status["advance"])
        for bounds in ([-1, 0], [-1, 0.001], None):
            other = deepcopy(primary)
            other["bootstrap"]["metrics"]["ger"]["paired_95_pp"] = bounds
            self.assertFalse(m.gates(other)["advance"])

    def test_invalid_or_inconsistent_rank(self):
        for invalid in (dict(self.ranks, extra=[]), {"original": self.ranks["original"]},
                        dict(self.ranks, original=[1]*702), dict(self.ranks, sequence=[0]*701),
                        dict(self.ranks, frame=[1]*702), dict(self.ranks, frame16=[16]+[0]*701),
                        *(dict(self.ranks, sequence16=[x]+self.ranks["sequence16"][1:])
                          for x in (-1, 16, None, False, 1.0)),
                        *(dict(self.ranks, sequence=self.ranks["sequence"][:-1]+[x])
                          for x in (16, 64, None, False, .5))):
            self.assertRaises(ValueError, m.score, self.refs, self.paths, invalid)

    def test_invalid_path_and_changed_inventory(self):
        first = self.paths[0]
        for bad in ([0], [True], [2.], [165], [-1], ["ক"], "ক", None, first[0], [1]*65, [1, 2]*65):
            options = first[:1]+[bad]+first[2:]
            self.assertRaises(ValueError, m.score, self.refs, [options, *self.paths[1:]], self.ranks)
        for row in ([*first, []], first[:15], None, "x"):
            self.assertRaises(ValueError, m.score, self.refs, [row, *self.paths[1:]], self.ranks)
        self.assertRaises(ValueError, m.score, self.refs, self.paths[:-1], self.ranks)
        for mutation in (dict(strict=False), dict(strict=1), dict(bucket=768), dict(slot=False),
                         dict(folder=8), dict(folder=-1), dict(text="")):
            rows = (replace(self.refs.lines[0], **mutation), *self.refs.lines[1:])
            self.assertRaises(ValueError, m.score, replace(self.refs, lines=rows), self.paths, self.ranks)

    def test_repeated_labels_and_markers(self):
        chars = self.refs.characters
        paths = [[], [1]*64, [1, 2]*64, [131, 162], [162, 163, 164]]
        self.assertEqual(m._decode(paths, 128, chars), ["", chars[0]*64, chars[:2]*64, chars[130]*2,
                                                      chars[130]+chars[135]+chars[136]])


if __name__ == "__main__":
    unittest.main()
