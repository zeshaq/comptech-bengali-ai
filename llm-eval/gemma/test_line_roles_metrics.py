import json
import unittest

import line_roles_b_set as data
import line_roles_metrics as m


def fake(obj, stop=True):
    return dict(text=json.dumps(obj, ensure_ascii=False), stopped=stop)


class LineChoiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = data.build()
        cls.rows = [fake(ref["answers"]) for _, ref in cls.pages]

    def test_strict_json(self):
        f, g, h = m.FIELDS
        obj = {f:1, g:8, h:None}
        raw = fake(obj)["text"]
        self.assertEqual(m.parse(raw), obj)
        for v in (False, True, 0, 9, -1, "4", 4.0, [], {}):
            self.assertIsNone(m.parse(fake({**obj, f:v})["text"]))
        for text in ('["x"]', raw+'{}', raw[:-1], raw.replace("null", "NaN"),
                     "~~~"+raw+"~~~", raw.replace(f, "a"), '{"'+f+'":3,'+raw[1:]):
            self.assertIsNone(m.parse(text))

    def test_perfect(self):
        report, pairs = m.summarize(self.pages, self.rows)
        self.assertEqual(report["status"]["complete"], 240)
        self.assertEqual(report["order"]["order_both"], 360)
        self.assertEqual(report["reason"]["unique"]["correct"], 360)
        self.assertEqual(report["reason"]["conflict"]["correct"], 96)
        self.assertEqual(sum(row["groups"][0] for row in pairs.values()), 60)
        self.assertEqual(report["change_pairs"]["swap_values"]["target_pair"], 24)

    def test_omissions_and_malformed(self):
        rows = [fake(dict.fromkeys(m.FIELDS)) for _ in self.pages]
        report, _ = m.summarize(self.pages, rows)
        self.assertEqual(report["reason"]["unique"]["omitted"], 360)
        self.assertEqual(report["status"]["complete"], 22)
        rows = [dict(x, stopped=False) for x in self.rows]
        rows[0] = fake(False)
        report, _ = m.summarize(self.pages, rows)
        self.assertEqual(report["status"]["invalid"], 240)
        self.assertEqual(report["status"]["malformed"], 1)
        self.assertEqual(report["status"]["nonstop"], 239)
        self.assertEqual(report["reason"]["duplicate"]["correct"], 0)

    def test_binding(self):
        page, ref = self.pages[0]
        for f in m.FIELDS:
            typed = [p["line"] for p in ref["candidates"][f]]
            for i in range(1,9):
                ans = {**ref["answers"], f:i}
                verdict, _ = m.assess(page["text"], ref, ans)
                goal = ref["answers"][f]
                if goal is None:
                    want = "false_typed" if i in typed else "false_untyped"
                elif i == goal:
                    want = "correct"
                else:
                    want = "wrong_role" if i in typed else "wrong_type"
                self.assertEqual(verdict[f], want)

    def test_integrity_and_paired_change(self):
        rows = list(self.rows)
        rows[47] = fake([])
        _, a = m.summarize(self.pages, self.rows)
        _, b = m.summarize(self.pages, rows)
        result = m.paired(a, b)
        self.assertEqual(result["groups"]["lost"], 1)
        self.assertEqual(result["fields"]["lost"], 3)
        self.assertEqual(result["target"]["gained"], 0)
        self.assertEqual(result["unchanged"]["lost"], 2)
        self.assertLessEqual(result["groups"]["paired_95_pp"][1], 0)
        with self.assertRaises(ValueError):
            m.summarize(self.pages, rows[:-1])
        with self.assertRaises(ValueError):
            m.summarize(self.pages[:-1]+self.pages[:1], rows)


if __name__ == "__main__":
    unittest.main()
