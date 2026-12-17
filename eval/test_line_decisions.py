"""Small, invented unit checks for the paired CTC experiment."""
import unittest

import numpy as np

import line_decisions as d


class Decoding(unittest.TestCase):
    def test_array_validation(self):
        x = np.zeros((2,128,165),dtype=np.float32)
        d.run.verify_array(x,512,2)
        for invalid in (x[:1], x[:,:-1], x[:,:,:-1], x.astype(np.float16), x[:,::-1], x+np.nan):
            with self.assertRaises(ValueError):
                d.run.verify_array(invalid,512,2)

    def test_changes(self):
        gold, a, b = "ক্ত ০৭", "কত 07", "ক্ত ০৭"
        left,right = (d.units(gold,v,gold) for v in (a,b))
        change = d.transition(a,b,left,right)
        self.assertEqual(change["conj_gained"],1)
        self.assertEqual(change["conj_lost"],0)
        self.assertEqual(change["digits_ok_gained"],1)
        self.assertEqual(change["value_ok_gained"],0)
        self.assertEqual(change["changed_script_only"],1)
        self.assertEqual(change["exact_gained"],1)

    def test_cleanup_kept_separate(self):
        gold, raw = "ঘর", " ঘর "
        counts,parts = d.units(gold,raw,gold)
        self.assertEqual(parts,())
        self.assertTrue(counts["exact"])
        self.assertFalse(counts["literal"])


if __name__ == "__main__":
    unittest.main()
