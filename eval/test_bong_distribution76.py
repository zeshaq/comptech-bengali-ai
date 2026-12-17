"""Invented page changes. No reference data or model weights."""
import unittest
from eval import bong_distribution76 as study


class Effects(unittest.TestCase):
    def test_weight_and_leave_out(self):
        rows = [(100,-20,4,0),(20,1,0,1),(10,2,-1,1),(10,0,0,2)]
        d = study.influence(rows)
        self.assertEqual((d["overall"]["edits_saved"],d["overall"]["edits_added"]),(20,3))
        self.assertEqual(d["groups"],dict(fewer=1,more=1,tied=1))
        self.assertEqual(d["median_page_edits"],.5)
        self.assertEqual(d["median_page_change_pp"],2.5)
        self.assertEqual(d["omit_one_group_pp"],[-2000/110,300/40])
        self.assertEqual(d["by_number_of_crops"]["equal"]["pages"],2)
        self.assertEqual(d["by_number_of_crops"]["fewer"]["delta"],2)
        self.assertEqual(d["by_number_of_crops"]["more"]["delta"],-20)

    def test_zero_reference_rejected(self):
        with self.assertRaises(ValueError):
            study.influence([(0,1,0,1),(1,0,0,2)])
