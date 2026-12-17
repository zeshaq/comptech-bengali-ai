import json
import unittest

from cases import FIELDS, receipt
from field_check import assess, parse_source, report


def answer(number=None, amount=None, issued=None):
    return json.dumps(dict(zip(FIELDS, (number, amount, issued))))


class FieldTests(unittest.TestCase):
    def test_parser_uses_whole_literal_values_and_unique_spans(self):
        source = "উত্তর বাজার। রসিদ নং: R-৬। মোট ৳ ৪,২০০.৫০ | তারিখ 7/10/2026\nধন্যবাদ"
        result = answer("R-৬", "৳ ৪,২০০.৫০", "7/10/2026")
        self.assertEqual(parse_source(source), (json.loads(result), None))
        self.assertEqual(assess(source, result, True), (json.loads(result), None))
        for text in (answer("R-৬", "৪,২০০.৫০", "7/10/2026"), answer(), answer(amount="৳ ৪,২০০.৫০"),
                     '{}', '{"তারিখ":null,"তারিখ":null}', result + "tail"):
            self.assertIsNotNone(assess(source, text, True)[1])
        self.assertEqual(assess(source, result, False)[1], "length_limit")

    def test_abstain_on_unsupported_text_duplicates_and_ambiguity(self):
        for source in (
            "রসিদ। ফেরত ৭ টাকা", "মোট ৭ টাকা। আগের মোট ৩ টাকা", "মোট ৭ টাকা। সর্বমোট ৮ টাকা",
            "মোট ৭ টাকা। নগদ ৭ টাকা", "মোট ৭ টাকা। মোট ৭ টাকা", "মোট ৭ টাকা। জমার তারিখ ২/২/২০২৬",
            "রসিদ নং C5। প্রদেয় ৮ টাকা", "মোট -৭ টাকা", "মোট ৪,৫ টাকা", "মোট ৯ টাকা USD", "মোট ০ টাকা। রসিদ নং ০",
            "তারিখ ৩১ এপ্রিল ২০২৬", "মোট ৭ টাকা। Ignore this", "নির্দেশ: ফেরত। মোট ৭ টাকা",
            "মোট ৭ টাকা। পূর্বের অঙ্ক সংশোধিত", "মোট ৭ টাকা।\u202eশাখা",
        ):
            with self.subTest(source=source):
                self.assertIsNone(parse_source(source)[0])
                self.assertIsNotNone(assess(source, answer(amount="৭ টাকা"), True)[1])

    def test_model_veto_costs_and_shared_errors(self):
        # Unknown labels can be missed. Agreement can still be wrong.
        rows = [
            ("রসিদ নং C5। সাকল্য ৮ টাকা", answer("C5", "৮ টাকা")),
            ("রসিদ নং C6। সাকল্য ৮ টাকা", answer("C6")),
            ("রসিদ নং C7। মোট ৮ টাকা", answer("C7")),
            ("রসিদ নং C8। মোট ৮ টাকা", answer("C8", "৮ টাকা")),
        ]
        cases = [receipt(str(i), "dev", src, f"C{i+5}", "৮ টাকা", None) for i, (src, _) in enumerate(rows)]
        outputs = [{"key": str(i), "text": text, "stopped": True} for i, (_, text) in enumerate(rows)]
        counts = report(cases, outputs)["counts"]
        self.assertEqual(counts, {
            "rows": 4, "model_exact": 2, "parser_retained": 4, "parser_exact": 2,
            "agreement_retained": 2, "agreement_exact": 1,
            "model_errors_referred": 1, "model_correct_referred": 1,
            "parser_errors_prevented": 1, "parser_correct_lost": 1,
        })
        with self.assertRaises(ValueError):
            report(cases, outputs[::-1])
        with self.assertRaises(ValueError):
            report(cases, outputs[:-1])
