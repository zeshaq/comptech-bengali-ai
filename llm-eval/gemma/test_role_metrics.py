import json
import unittest

from cases import FIELDS
import role_metrics as m


class RoleTests(unittest.TestCase):
    def test_requires_whole_literal_and_original_line(self):
        text = "অন্য ১০০ টাকা\nমোট ১০০ টাকা"
        self.assertIsNone(m.locate(text, "১০০ টাকা"))
        self.assertEqual(m.locate(text, "১০০ টাকা", 2), dict(line=2, start=4, end=12))
        self.assertIsNone(m.locate(text, "১০০ টাকা", 3))
        self.assertIsNone(m.locate(text, "টাকা\nমোট"))
        self.assertIsNone(m.locate("১১১", "১১", 1))

    def test_strict_citations(self):
        def obj(number):
            return json.dumps({FIELDS[0]: {"মান": "ক০", "লাইন": number}, FIELDS[1]: None, FIELDS[2]: None})
        for invalid in (True, 1.0, -1, 0, "1", None):
            self.assertEqual(m.parse("cited", obj(invalid))[2], "invalid_schema")
        self.assertEqual(m.parse("cited", obj(1))[1], {FIELDS[0]: 1})
        self.assertEqual(m.parse("original", obj(1))[2], "invalid_schema")
        for text in ('{"x":1,"x":2}', 'NaN', '```{}', '{}{}'):
            self.assertEqual(m.parse("cited", text)[2], "invalid_json")

    def test_repeated_quote_and_false_fill(self):
        doc = dict(text="নং ক০\nকোড ক০\nকর ৳২")
        key, total, date = FIELDS
        ans = {key: "ক০", total: None, date: None}
        ref = dict(target=total, answers=ans, evidence={key:[dict(line=1, start=3, end=5)], total:[], date:[]})
        def score(mode, answer, stopped=True):
            return m.score_doc(doc, ref, mode, dict(text=json.dumps(answer), stopped=stopped))[0]
        initial = score("original", ans)
        self.assertEqual((initial["exact"], initial["linked"]), (1, 0))
        for index in (1, 2, 9):
            offered = {**ans, key: {"মান": "ক০", "লাইন": index}}
            got = score("cited", offered)
            self.assertEqual((got["exact"], got["linked"], got["off_target_span"]),
                             (1, int(index == 1), int(index == 2)))
        wrong = score("roles", {**ans, total: "৳২"})
        self.assertEqual((wrong["false_fill"], wrong["false_quote"], wrong["off_target_span"]), (1, 1, 1))
        cap = score("roles", ans, False)
        self.assertEqual((cap["capped"], cap["null_ok"], cap["exact"], cap["unscorable"]), (1, 0, 0, 3))
        bad = score("original", {})
        self.assertEqual((bad["invalid_schema"], bad["literal"], bad["unscorable"]), (1, 0, 3))

    def test_second_valid_occurrence_is_not_the_first(self):
        key = FIELDS[0]
        target = dict.fromkeys(FIELDS)
        target[key] = "ক০"
        locations = {k: [] for k in FIELDS}
        locations[key] = [dict(line=i, start=3, end=5) for i in (1, 2)]
        doc = dict(text="নং ক০\nনং ক০")
        ref = dict(target=key, answers=target, evidence=locations)
        for line in (1, 2):
            obj = {**target, key: {"মান": "ক০", "লাইন": line}}
            stats, _ = m.score_doc(doc, ref, "cited", dict(stopped=True, text=json.dumps(obj)))
            self.assertEqual((stats["linked"], stats["first_repeated"], stats["later_repeated"]),
                             (1, int(line == 1), int(line == 2)))

    def test_pairs_remain_the_sampling_unit(self):
        keys = ("both_exact", "both_linked", "target_literal", "target_evidence")
        a = {n: dict.fromkeys(keys, 0) for n in range(6)}
        b = {n: dict.fromkeys(keys, 1) for n in range(6)}
        for out in m.paired(a, b).values():
            self.assertEqual((out["gained"], out["lost"], out["paired_95_pp"]), (6, 0, [100., 100.]))
        with self.assertRaises(ValueError):
            m.paired(a, {})
