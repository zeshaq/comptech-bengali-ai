import unittest
from PIL import Image
from . import quality02 as q


class Quality(unittest.TestCase):
    def test_quality(self):
        im = Image.new("L", (2, 1))
        self.assertEqual(q.edge(im), 0)
        im.putpixel((1,0), 255)
        self.assertEqual(q.edge(im), 255)

    def test_smoothing_and_score(self):
        table = q.fit([(0, True), (0, False), (1, True)], [.5])
        self.assertEqual(table, [.5, 2/3])
        self.assertEqual(q.metrics([(0, False), (1, True)])["brier"], 0)
        self.assertAlmostEqual(q.metrics([(.5, True)])["ece"], .5)
        with self.assertRaises(ValueError):
            q.metrics([(float("nan"), True)])

    def test_alignment(self):
        rows = q.labels(["ক ১ খ"], ["ক ক", "১ খ"])
        self.assertEqual(sum(len(r) for r in rows), 3)
        self.assertEqual(sum(map(sum, rows)), 2)

    def test_budget_and_numeric_guard(self):
        self.assertEqual(q.select("quality", list("abcde"), [2,1,5,4,3]), {1})
        self.assertEqual(q.select("quality", ["a"], [1]), set())
        self.assertFalse(q.swap("১২", "বাংলা কথা", .1, .9))
        self.assertFalse(q.swap("ক", "বাংলা কথা", .9, .9))
        self.assertTrue(q.swap("ক", "বাংলা কথা", .1, .9))

    def test_leakage(self):
        with self.assertRaises(ValueError):
            q.check_split([{"book":"a","ids":["dup"]}], [{"book":"b","ids":["dup"]}])
        with self.assertRaises(ValueError):
            q.check_split([{"book":"a","ids":["1"]}], [{"book":"a","ids":["2"]}])

    def test_constant_native_reliability_does_not_override_numbers(self):
        models = {k: dict(cuts=[],values=[v]) for k,v in
                  (("muse_quality",.1), ("syllable-27_native",.9))}
        pages = [dict(ids=list("abcde"), quality=list(range(5)), native=[.9]*5,
                      lines=["১"], readers={"muse":["১"]+[""]*4,
                      "syllable-27":["বাংলা কথা"]*5})]
        result=q.replay(pages,models,"quality")
        self.assertEqual((result["changes"], result["conflicts"],result["calls"]),(0,1,6))
        self.assertEqual(result["numbers_read"], 1)
