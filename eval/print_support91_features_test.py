"""Use only invented observations to test feature isolation, risk fitting and tie handling."""
from copy import deepcopy
import unittest

import numpy as np

if __package__:
    from . import print_support91_features as risk
else:
    import print_support91_features as risk


def observed(index, strings=(), score=.98):
    key = f"{index:064x}"
    words = [dict(text=s, box=[20+i*100, 3, 90+i*100, 24], score=score)
             for i, s in enumerate(strings)]
    return dict(id=key, img=key+".png", image_sha256=key, width=512, height=48,
                extent=[20, 3, words[-1]["box"][2], 24] if words else [], contrast=190,
                words=words, gaps=[[90+100*i, 120+100*i, 3.] for i in range(len(strings)-1)])


class Features(unittest.TestCase):
    def test_blank(self):
        empty, word = (risk.output(observed(1, t)) for t in ([], [""]))
        self.assertEqual(set(empty), set(word))
        self.assertEqual((empty["no_words"], word["no_words"], word["empty"]), (1, 0, 1))
        self.assertEqual(empty["contrast"], word["contrast"])
        self.assertEqual(empty["numeric_failure"], 0)

    def test_numeric(self):
        row = observed(2, ["০২.30", "a১", "বাংলা", "Ⅶ"])
        row["gaps"].insert(0, [50, 52, -.5])
        row["gaps"][-1][-1] = .4
        features = risk.output(row)
        for name, val in dict(initial_zero=1, decimals=5, point=1, letter_code=1,
                              digit=2, smallest_aspect=70/21, longest_number=4, mixed_digits=1,
                              near_cut=3, inside_gap=.5, gap_low=-.5, internal_gaps=1).items():
            self.assertEqual(features[name], val)
        for key in ("group", "words_truth"):
            with self.assertRaises(ValueError):
                risk.output(dict(row, **{key: "synthetic"}))

    def test_maps(self):
        row = observed(1, ["১", "2", "x"])
        maps = risk.data.targets(row["words"], 512)[0].astype("<f4")
        right = risk.visual(row, maps)
        self.assertEqual(right["area_discrepancy"], 0)
        self.assertEqual(right["end_weakest"], 1)
        maps[0, 60:64] = 0
        maps[1, 20] = 0
        maps[1, 22] = 1
        maps[2, 230] = 1
        altered = risk.visual(row, maps)
        self.assertEqual(altered["area_any_split"], 1)
        self.assertEqual(altered["start_discrepancy"], 2)
        self.assertEqual(altered["start_absent"], 0)
        self.assertEqual(altered["end_missed_peak"], 1)
        maps[0, 60:160] = 1
        self.assertEqual(risk.visual(row, maps)["area_any_merge"], 1)
        self.assertEqual(risk.visual(observed(2), maps)["area_unmatched"], 1)
        maps[1, 2] = np.nan
        with self.assertRaises(ValueError):
            risk.visual(row, maps)

    def test_rank(self):
        blank = [observed(i) for i in range(12)]
        maps = np.zeros((12, 3, 512), dtype=np.float32)
        maps[::2, :, 10:25] = .99
        model = risk.fit(blank, maps, [1, 0]*6)
        original = deepcopy(blank)
        decisions = risk.rank(blank, maps, model, 3)
        self.assertEqual(original, blank)
        for method in risk.ARMS:
            flagged = [i for i, d in enumerate(decisions) if not d["accept"][method]]
            self.assertEqual(flagged, [0, 2, 4] if method == "visual" else [0, 1, 2])
        blank[-1] = observed(11, [""])
        blank[-2] = observed(10, ["x"], .625)
        decisions = risk.rank(blank, maps, model, 2)
        self.assertEqual([r["risk"]["confidence"] for r in decisions], [0.]*10+[.375, 1.])
        with self.assertRaises(ValueError):
            risk.rank(blank[::-1], maps, model, 2)
        with self.assertRaises(ValueError):
            risk.fit(blank, maps[:-1], [1, 0]*6)
        with self.assertRaises(ValueError):
            risk.fit(blank[::-1], maps, [1, 0]*6)
        for budget in (True, 0, 1.5, 12):
            with self.assertRaises(ValueError):
                risk.rank(blank, maps, model, budget)
