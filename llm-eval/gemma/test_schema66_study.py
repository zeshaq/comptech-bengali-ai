import json
import unittest

import schema66_study as s


class TestSchemaStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pages = s.run.source.original.fixture.build()
        cls.pages = [pages[i] for i in s.run.source.selection(pages)]
        cls.good = [dict(text=json.dumps(ref["answers"]), stopped=True) for _,ref in cls.pages]

    def test_coverage(self):
        summary, _, _ = s.compute(self.pages, self.good)
        self.assertEqual(summary["correct_groups"], 30)
        self.assertEqual(summary["correct_fields"], 360)
        self.assertEqual(summary["status"]["supported_correct"], 102)
        self.assertEqual([summary["reasons"][k]["n"] for k in s.REASONS], [160,84,64,52])

    def test_gap(self):
        bad = self.good[:]
        bad[0] = None
        summary, _, _ = s.compute(self.pages, bad)
        self.assertEqual(summary["correct_groups"], 29)
        self.assertEqual(summary["status"]["invalid"], 1)
        self.assertEqual(summary["status"]["malformed"], 0)
        self.assertEqual(summary["status"]["missing"], 1)

    def test_compare(self):
        arms = {k+"/schema": self.good for k in ("base","bangla","haiku","sonnet")}
        arms["control"] = None
        arms["haiku/free"] = [dict(text="invalid",stopped=True)]*120
        arms["sonnet/free"] = [None]+self.good[1:]
        result = s.compare(self.pages, arms)
        self.assertEqual(result["intact_n"], 29)
        self.assertEqual(result["intact"]["sonnet/free"]["pages"], 116)
        self.assertEqual(result["paired"]["haiku/schema_minus_haiku/free"]["gained"], 30)
        self.assertEqual(result["paired"]["sonnet/schema_minus_sonnet/free"]["gained"], 1)
        self.assertEqual(result["transitions"]["haiku"]["unique"]["invalid_to_correct"],160)
        self.assertEqual(result["paired"]["haiku/schema_minus_haiku/free"]["paired_95_pp"],[100.,100.])


if __name__ == "__main__":
    unittest.main()
