import unittest
from . import selector01 as s


class Selector(unittest.TestCase):
    def test_budget_priority_and_preservation(self):
        text = ["", "ক ক ক ক", "ক�", "৭", "শব্দ"]
        calls = []
        def read(i):
            calls.append(i)
            return "সঠিক উত্তর"
        rows = s.route(text, read)
        self.assertEqual(calls, [2])
        self.assertEqual(rows[2].text, "সঠিক উত্তর")
        self.assertEqual(rows[2].primary, text[2])
        self.assertEqual(rows[0].text, "")
        self.assertIsNone(rows[0].alternative)
        self.assertTrue(rows[0].review)
        self.assertEqual(s.route([""], read)[0].text, "")
        self.assertEqual(calls, [2])

    def test_number_protection(self):
        for a,b in [("০০৭�", "007 বাংলা লেখা"), ("", "৪২ বাংলা লেখা"),
                    ("খবর ০১২", "খবর ১২"), ("১২.৩", "১২ ৩")]:
            row = s.route([a], lambda _: b, always=True)[0]
            self.assertEqual(row.text, a)
            self.assertEqual(row.alternative, b)
            self.assertTrue(row.review)

    def test_reject_weak_alternatives(self):
        for text in ["", "এক", "abc def", "ক ক ক ক", "ভুল� বাংলা", "।। ।।"]:
            self.assertEqual(s.route([""], lambda _: text, always=True)[0].text, "")
        with self.assertRaises(ValueError):
            s.route(["ক"], lambda _: None, always=True)
