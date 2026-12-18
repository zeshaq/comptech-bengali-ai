"""Training-only field position validation. No files from the private panel."""
import unittest
from . import print_letter100_prepare as prep


class Supervision(unittest.TestCase):
    def test_first_last_and_interior(self):
        for s,x in [("K১২৩৪৫৬৭",20.), ("০১২৩৪৫৬o",121.), ("123i৪৫৬৭",63.999)]:
            word = dict(text=s, box=[15,20,148,60])
            row = dict(kind="single", length=8, words=[word], view="letter", center_x=x)
            self.assertEqual(prep.target(row), int(x//4))
            for key, val in [("center_x", float("nan")), ("center_x", False), ("center_x", 14.),
                             ("center_x",148.), ("kind","pair"), ("view","digits"), ("length",9)]:
                with self.assertRaises(ValueError):
                    prep.target(dict(row, **{key:val}))

    def test_forbid_false_targets(self):
        for view,text in (("amount","৳১২,৩৪৫.৬৭"),("digits","০০১২৩৪৫৬")):
            row = dict(kind="single", length=8, words=[dict(text=text)], view=view)
            self.assertEqual(prep.target(row), -1)
            with self.assertRaises(ValueError):
                prep.target(dict(row,center_x=None))
        for token in ("AB123456", "012৩৪৫৬৭", "0a@45678", "আমি৮০১২৩"):
            row = dict(kind="single", length=8, words=[dict(text=token, box=[15,20,148,60])],
                       view="letter", center_x=80.)
            with self.assertRaises(ValueError):
                prep.target(row)

    def test_fit_and_dev_cannot_load_labels(self):
        for stage in ("fit","dev"):
            with self.assertRaises(ValueError):
                prep.labels(prep.Path(stage), "8"*64, [])


if __name__ == "__main__":
    unittest.main()
