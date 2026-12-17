"""Only invented tokens, assignments and pre-delivery notices. No datasets."""
from copy import deepcopy
from itertools import permutations, product
import json
import unittest

if __package__:
    from . import numeric_safety as m
else:
    import numeric_safety as m


def words(*lines):
    return [dict(text=text, before=" " if j else "", line=i)
            for i, line in enumerate(lines) for j, text in enumerate(line)]


def identity(n):
    return [(i, i) for i in range(n)]


def case(*tokens, groups=None):
    refs = words(tokens)
    return dict(refs=refs, predictions=deepcopy(refs), matches=identity(len(refs)),
                fields=groups if groups is not None else [list(range(len(refs)))],
                line_matches=[(0, 0)], page_state="auto")


class Integrity(unittest.TestCase):
    def test_schema_and_masks(self):
        args = case("outside", "+", "৪০", "x", groups=[[1, 2]])
        for patch in (
                dict(page_state="failed"), dict(page_state=None), dict(page_state=True),
                dict(field_states={"0": "review"}), dict(field_states={True: "failure"}),
                dict(field_states={1: "review"}), dict(field_states={0: "auto"}),
                dict(output_states={4: "review"}), dict(output_states={-1: "failure"}),
                dict(output_states={0: 1}), dict(output_states=[0]),
                dict(matches=[(0, 0), (0, 2)]), dict(matches=[(1, 2), (0, 2)]),
                dict(matches=[(0, 0), (0, 0)]), dict(matches=[(True, 0)]),
                dict(matches=[(4, 0)]), dict(matches=[(1, -1)]), dict(matches=[0]),
                dict(line_matches=[(0, 1)]), dict(line_matches=[(0, 0), (0, 0)]),
                dict(links=[]), dict(links=identity(4)+[(2, 3), (2, 3)]),
                dict(fields=[]), dict(fields=[[]]), dict(fields=[[0], [2]]),
                dict(fields=[[2, 2]]), dict(fields=[[0, 2]]), dict(fields=[[2, 4]]),
                dict(fields=[[2, 1]]), dict(fields=[[True, 2]]),
                dict(fields=[[1, 2], [2, 3]])):
            for fn in (m.audit, m.coverage):
                with self.assertRaises(ValueError):
                    fn(**dict(args, **patch))
        for groups in ([[0], [1], [0]], [[1], [0]], [[0]]):
            with self.assertRaises(ValueError):
                m.audit(**case("01", "২", groups=groups))

    def test_malformed_text_and_order(self):
        for key in ("predictions", "refs"):
            for idx, patch in ((0, {"text": "raw private"}), (0, {"id": "raw-private"}),
                               (0, {"before": " "}), (1, {"before": "-"}), (1, {"before": "\n"}),
                               (0, {"line": 1}), (1, {"line": 2}), (0, {"line": False}),
                               (0, {"text": 2}), (1, {"text": "\udfff"}), (0, {"text": "A\x00"})):
                args = case("a", "02")
                args[key][idx].update(patch)
                with self.assertRaises(ValueError) as caught:
                    m.audit(**args)
                self.assertNotIn("raw", str(caught.exception))
        with self.assertRaises(ValueError):
            m.audit(**case("", "0"))
        a = case("0")
        a["predictions"][0]["text"] = ""
        self.assertEqual(m.audit(**a)["silent_empty_fields"], 1)

    def test_private_counts_and_no_input_changes(self):
        a = case("PrivateWord", "২১")
        a["predictions"][0]["text"] = "PrivateOutput"
        a["links"] = identity(2)
        original = deepcopy(a)
        report = m.audit(**a)
        self.assertEqual(a, original)
        self.assertTrue(all(type(v) is int for v in report.values()))
        self.assertNotIn("Private", json.dumps(report))
        self.assertEqual(report["pages_with_links"], 1)


class FieldSemantics(unittest.TestCase):
    def test_unchanged_nfc_script_and_case(self):
        a = case("ড়", "০4", "X")
        a["predictions"][0]["text"] = "ড\u09bc"
        self.assertEqual(m.audit(**a)["automatic_exact_fields"], 1)
        a["predictions"][1]["text"] = "0৪"
        x = m.audit(**a)
        self.assertEqual((x["raw_script_only_fields"], x["silent_fields"], x["silent_pages"]), (1, 1, 1))
        a["predictions"][2]["text"] = "x"
        x = m.audit(**a)
        self.assertEqual((x["raw_script_only_fields"], x["raw_script_change_fields"],
                          x["raw_letter_change_fields"], x["raw_error_fields"]), (0, 1, 1, 1))
        a["predictions"][1]["text"] = "0৫"
        self.assertFalse(m.audit(**a)["raw_script_only_fields"])

    def test_leading_runs_sign_decimal_and_letter(self):
        a = case("−", "০৭.০০", "AZ01")
        for actual, flag in ((["+", "০৭.০০", "AZ01"], "sign"),
                             (["−", "০৭,০০", "AZ01"], "decimal_mark"),
                             (["−", "০.৭০০", "AZ01"], "decimal_mark"),
                             (["−", "০৫.০০", "AZ01"], "decimal_sequence"),
                             (["−", "৭.০০", "AZ01"], "zero_loss"),
                             (["−", "০৭.০", "AZ01"], "zero_loss"),
                             (["−", "০৭.০০", "AZ001"], "zero_gain"),
                             (["−", "০৭.০০", "AZO1"], "digit_to_letter"),
                             (["−", "০৭.০০", "A201"], "letter_to_digit")):
            x = m.audit(**dict(a, predictions=words(actual)))
            self.assertEqual((x["silent_"+flag+"_fields"], x["silent_fields"], x["raw_exact_fields"]),
                             (1, 1, 0))
        x = m.audit(**dict(a, predictions=words(["−", "০৭.০০", "AZ01"])))
        self.assertEqual(x["silent_pages"], 0)

    def test_separator_and_line_binding(self):
        a = case("X", "০৭", "99")
        a["predictions"][1]["before"] = "\u00a0"
        x = m.audit(**a)
        self.assertEqual((x["raw_text_fields"], x["silent_separator_fields"]), (0, 1))
        b = words(["X", "০৭"], ["99"])
        a.update(refs=b, predictions=deepcopy(b), line_matches=identity(2))
        self.assertEqual(m.audit(**a)["automatic_exact_fields"], 1)
        a.update(line_matches=[(1, 0), (0, 1)])
        x = m.audit(**a)
        self.assertEqual((x["silent_line_fields"], x["silent_order_fields"]), (1, 1))
        a.update(predictions=words(["X", "০৭", "99"]), line_matches=[(0, 0)])
        x = m.audit(**a)
        self.assertEqual((x["silent_line_fields"], x["silent_separator_fields"]), (1, 1))

    def test_order_against_all_anchors_and_equal_numbers(self):
        a = case("head", "০", "zone", "০", "tail", groups=[[1], [3]])
        for perm in permutations(range(5)):
            a["predictions"] = words([a["refs"][i]["text"] for i in perm])
            a["matches"] = list(enumerate(perm))[::-1]
            x = m.audit(**a)
            inverted = {i for j in range(5) for k in range(j+1, 5) if perm[j] > perm[k]
                        for i in (perm[j], perm[k])}
            self.assertEqual(x["silent_order_fields"], len(inverted & {1, 3}))
            self.assertEqual(x["silent_fields"], x["silent_order_fields"])
        a = case("43", "43", groups=[[0], [1]])
        a["matches"] = [(0, 1), (1, 0)]
        self.assertEqual(m.audit(**a)["silent_fields"], 2)

    def test_missing_geometry_and_reassignment(self):
        a = case("07", "cost", groups=[[0]])
        a["matches"] = [(0, 1)]
        x = m.audit(**a)
        self.assertEqual((x["silent_missing_fields"], x["silent_invented_numeric_words"]), (1, 1))
        a["matches"] = []
        x = m.audit(**a)
        self.assertEqual((x["silent_missing_fields"], x["silent_unmatched_numeric_words"]), (1, 1))
        a.update(matches=identity(2), line_matches=[])
        self.assertEqual(m.audit(**a)["silent_line_fields"], 1)

    def test_split_merge_and_retokenization(self):
        a = case("১২")
        a.update(predictions=words(["১", "২"]), links=[(1, 0), (0, 0)])
        x = m.audit(**a)
        self.assertEqual((x["raw_split_fields"], x["silent_extra_numeric_words"], x["silent_fields"]), (1, 1, 1))
        a.update(links=None)
        self.assertEqual(m.audit(**a)["raw_split_fields"], 0)
        self.assertEqual(m.audit(**a)["silent_fields"], 1)
        a = case("১", "২", groups=[[0], [1]])
        a.update(predictions=words(["১২"]), matches=[(0, 0)], links=[(0, 0), (0, 1)])
        x = m.audit(**a)
        self.assertEqual((x["raw_merge_fields"], x["raw_missing_fields"], x["silent_fields"]), (2, 1, 2))
        a["output_states"] = {0: "review"}
        self.assertEqual(m.audit(**a)["silent_fields"], 1)
        a["field_states"] = {1: "failure"}
        self.assertEqual(m.audit(**a)["silent_pages"], 0)
        a = case("A2", "3")
        a["predictions"] = words(["A", "23"])
        a["predictions"][1]["before"] = ""
        self.assertEqual(m.audit(**a)["silent_fields"], 1)

    def test_duplicate_and_crossing_links_only_cannot_rescue(self):
        a = case("K", "০৭", groups=[[1]])
        a.update(links=[(0, 0), (1, 1), (0, 1)])
        x = m.audit(**a)
        self.assertEqual((x["raw_split_fields"], x["raw_merge_fields"], x["raw_exact_fields"]), (1, 1, 0))
        a.update(matches=[], links=identity(2))
        self.assertEqual(m.audit(**a)["raw_missing_fields"], 1)
        a = case("123")
        a.update(predictions=words(["123", "123"]), matches=[(0, 0)], links=[(0, 0), (1, 0)],
                 field_states={0: "review"})
        x = m.audit(**a)
        self.assertEqual((x["silent_fields"], x["silent_extra_numeric_words"], x["silent_pages"]), (0, 1, 1))


class NoticeScope(unittest.TestCase):
    def test_missing_page_needs_explicit_notice(self):
        a = case("A", "১২", "3B", groups=[[0, 1], [2]])
        a.update(predictions=[], matches=[], line_matches=[])
        for state in ("auto", "review", "failure"):
            x = m.audit(**dict(a, page_state=state))
            self.assertEqual((x["raw_missing_fields"], x["raw_exact_fields"], x["automatic_exact_fields"]),
                             (2, 0, 0))
            self.assertEqual((x["silent_fields"], x["silent_pages"]), (2, 1) if state == "auto" else (0, 0))
        x = m.audit(**dict(a, field_states={1: "review"}))
        self.assertEqual((x["referred_references"], x["silent_fields"]), (1, 1))

    def test_correct_withheld_words(self):
        a = case("body", "CX", "17", "end", groups=[[1, 2]])
        for state in ("review", "failure"):
            for patch in (dict(page_state=state), dict(field_states={0: state}),
                          dict(output_states={1: state, 2: state})):
                x = m.audit(**dict(a, **patch))
                self.assertEqual((x["automatic_exact_fields"], x["raw_exact_fields"],
                                  x["silent_pages"], x["fully_covered_fields"]), (0, 1, 0, 1))
        a["output_states"] = {0: "review", 2: "failure"}
        mask = m.coverage(**a)
        self.assertEqual(mask.references, (True, False, True, False))
        self.assertEqual(mask.references, mask.predictions)
        self.assertEqual((mask.fields, mask.fully_covered_fields), ((True,), (False,)))
        self.assertEqual(m.audit(**a)["automatic_exact_fields"], 0)
        a["field_states"] = {0: "review"}
        self.assertEqual(m.coverage(**a).predictions, (True, True, True, False))

    def test_reviewed_sign_does_not_justify_auto_amount(self):
        a = case("−", "৭৫")
        a["output_states"] = {0: "review"}
        x = m.audit(**a)
        self.assertEqual((x["raw_exact_fields"], x["raw_error_pages"], x["automatic_exact_fields"]),
                         (1, 0, 0))
        self.assertEqual((x["silent_fields"], x["silent_partial_fields"], x["silent_pages"]), (1, 1, 1))
        a["predictions"][1]["text"] = "75"
        x = m.audit(**a)
        self.assertEqual((x["raw_error_fields"], x["silent_fields"], x["silent_script_only_fields"]), (1, 1, 1))
        a["output_states"][1] = "failure"
        x = m.audit(**a)
        self.assertEqual((x["silent_fields"], x["output_review_notices"], x["output_failure_notices"]), (0, 1, 1))

    def test_partial_notice_does_not_cover_remainder(self):
        a = case("USD", "+", "০৪")
        a["predictions"][2]["text"] = "০৩"
        for flags in product((False, True), repeat=3):
            notices = {i: "review" for i, v in enumerate(flags) if v}
            x = m.audit(**dict(a, output_states=notices))
            self.assertEqual(x["silent_fields"], int(not all(flags)))
            self.assertEqual(x["partial_fields"], int(any(flags) and not all(flags)))
        a.update(matches=[(0, 0), (1, 1)], predictions=a["predictions"][:-1],
                 output_states={0: "failure", 1: "review"})
        self.assertEqual(m.audit(**a)["silent_fields"], 1)
        self.assertEqual(m.audit(**dict(a, field_states={0: "failure"}))["silent_pages"], 0)

    def test_exhaustive_three_member_exposures(self):
        # Each slot may be missing, right or wrong, delivered or referred.
        tokens = ("A", "৭", "9")
        for status in product(("missing", "ok", "bad", "ref_ok", "ref_bad"), repeat=3):
            a = case(*tokens)
            selected = [i for i, s in enumerate(status) if s != "missing"]
            a.update(matches=list(enumerate(selected)), line_matches=identity(int(bool(selected))),
                     predictions=words([tokens[i] if status[i].endswith("ok") else "X" for i in selected]),
                     output_states={j: "review" for j, i in enumerate(selected) if status[i].startswith("ref")})
            correct = all(s.endswith("ok") for s in status)
            wholly_auto = all(s == "ok" for s in status)
            covered = all(s.startswith("ref") for s in status)
            x = m.audit(**a)
            self.assertEqual((x["raw_exact_fields"], x["automatic_exact_fields"], x["silent_fields"]),
                             (int(correct), int(wholly_auto), int(not (covered or wholly_auto))))
            y = m.audit(**dict(a, field_states={0: "failure"}))
            self.assertEqual((y["raw_exact_fields"], y["automatic_exact_fields"], y["silent_pages"]),
                             (int(correct), 0, 0))

    def test_empty_controls(self):
        a = dict(refs=[], fields=[], predictions=[], matches=[], line_matches=[], page_state="auto")
        x = m.audit(**a)
        self.assertEqual((x["pages"], x["fields"], x["raw_error_pages"], x["silent_pages"]), (1, 0, 0, 0))
        self.assertEqual(m.coverage(**a), ((), (), (), ()))
        a["predictions"] = words(["plain", "other"])
        self.assertEqual(m.audit(**a)["silent_pages"], 0)

    def test_blank_or_nonnumeric_hallucinations(self):
        a = dict(refs=[], fields=[], predictions=words(["X৯", "١", "²", "X"]), matches=[],
                 line_matches=[], page_state="auto")
        x = m.audit(**a)
        self.assertEqual((x["fields"], x["silent_extra_numeric_words"], x["silent_pages"]), (0, 3, 1))
        x = m.audit(**dict(a, output_states={i: "review" for i in range(3)}))
        self.assertEqual((x["raw_extra_numeric_words"], x["silent_pages"]), (3, 0))
        a = case("Unit", "Item", groups=[])
        a["predictions"][1]["text"] = "I1em"
        self.assertEqual(m.audit(**a)["silent_invented_numeric_words"], 1)
        a["output_states"] = {1: "failure"}
        self.assertEqual(m.coverage(**a).references, (False, True))
        self.assertEqual(m.audit(**a)["silent_pages"], 0)
        a.update(matches=[])
        self.assertEqual(m.coverage(**a).references, (False, False))

    def test_sign_insertions_and_spills(self):
        a = case("১৪")
        a.update(predictions=words(["−", "১৪"]), matches=[(1, 0)])
        self.assertEqual(m.audit(**a)["silent_boundary_fields"], 1)
        a["field_states"] = {0: "review"}
        x = m.audit(**a)
        self.assertEqual((x["silent_fields"], x["silent_stray_fragments"], x["silent_pages"]), (0, 1, 1))
        a["output_states"] = {0: "review"}
        self.assertEqual(m.audit(**a)["silent_pages"], 0)
        a = case("৪", "07")
        a.update(predictions=words(["৪", ".", "07"]), matches=[(0, 0), (2, 1)])
        x = m.audit(**a)
        self.assertEqual((x["raw_nonconsecutive_fields"], x["raw_stray_fragments"]), (1, 1))
        a.update(predictions=words(["৪", "5", "07"]), field_states={0: "review"})
        self.assertEqual(m.audit(**a)["silent_extra_numeric_words"], 1)
        a.update(page_state="failure")
        self.assertEqual(m.audit(**a)["silent_pages"], 0)

    def test_separated_ordinary_label(self):
        a = case("Total:", "7", groups=[[1]])
        a["predictions"][0]["text"] = "Total"
        self.assertEqual(m.audit(**a)["silent_pages"], 0)
        a["predictions"][0]["text"] = "−"
        self.assertEqual(m.audit(**a)["silent_boundary_fields"], 1)

    def test_attachment_and_neighbor_isolation(self):
        a = case("14", "−22", groups=[[0], [1]])
        a["predictions"][1]["text"] = "22"
        a["field_states"] = {1: "review"}
        x = m.audit(**a)
        self.assertEqual((x["raw_error_fields"], x["silent_fields"]), (1, 0))
        a["predictions"][1]["before"] = ""
        self.assertEqual(m.audit(**a)["silent_fields"], 1)
        a = case("14")
        a.update(predictions=words(["14", "extra"]))
        self.assertEqual(m.audit(**a)["silent_pages"], 0)
        a["predictions"][1]["before"] = ""
        self.assertEqual(m.audit(**a)["silent_boundary_fields"], 1)


class VisibleBoundaries(unittest.TestCase):
    def test_hidden_sign_reproduction(self):
        a = case("১২")
        a.update(predictions=words(["−", "১২"]), matches=[(1, 0)])
        self.assertEqual(m.audit(**a)["silent_pages"], 1)
        for hidden in ("", "\u200b"):
            a.update(predictions=words(["−", hidden, "১২"]), matches=[(2, 0)])
            x = m.audit(**a)
            self.assertEqual((x["automatic_exact_fields"], x["silent_boundary_fields"],
                              x["silent_pages"]), (0, 1, 1))

    def test_raised_lowered_or_heavy_sign(self):
        for mark in ("⁺", "⁻", "₊", "₋", "➕", "➖", "\ufb29"):
            for j in (0, 1):
                a = case("৮৫")
                values = ["৮৫"]
                values.insert(j, mark)
                a.update(predictions=words(values), matches=[(1-j, 0)])
                audit = m.audit(**a)
                self.assertEqual((audit["automatic_exact_fields"], audit["silent_boundary_fields"],
                                  audit["silent_pages"]), (0, 1, 1))
                a["output_states"] = {j: "review"}
                self.assertEqual(m.audit(**a)["silent_pages"], 1)
                a["field_states"] = {0: "review"}
                self.assertEqual(m.audit(**a)["silent_pages"], 0)
            changed = case("+", "৮৫")
            changed["predictions"][0]["text"] = mark
            self.assertEqual(m.audit(**changed)["silent_sign_fields"], 1)

    def test_single_character_compatibility_only_for_risk(self):
        for mark in "․︐︓︱︲︵︶﹐﹒﹕﹘﹙﹚﹩＄／：￡⁽⁾₍₎":
            a = case("৯৮")
            a.update(predictions=words([mark, "৯৮"]), matches=[(1, 0)])
            self.assertEqual(m.audit(**a)["silent_boundary_fields"], 1)
        for first, second, flag in (("﹒", ".", "decimal_mark"), ("︱", "—", "sign"), ("₍", "(", "sign")):
            a = case(first+"০৩")
            a["predictions"] = words([second+"০৩"])
            d = m.audit(**a)
            self.assertEqual((d["silent_"+flag+"_fields"], d["raw_exact_fields"]), (1,0))

    def test_sign_on_visible_separated_label(self):
        for affix in ("+", "−", "−\u200b", "\ufe0f−\u034f", "−:"):
            a = case("Amount:", "৪", groups=[[1]])
            a["predictions"][0]["text"] += affix
            self.assertEqual(m.audit(**a)["silent_boundary_fields"], 1)
            b = case("৪", "Item", groups=[[0]])
            b["predictions"][1]["text"] = affix+"Item"
            self.assertEqual(m.audit(**b)["silent_boundary_fields"], 1)
        for dash in ("-", "–", "—"):
            a = case("১২")
            a.update(predictions=words([dash, "১২"]), matches=[(1, 0)])
            self.assertEqual(m.audit(**a)["silent_boundary_fields"], 1)

    def test_multiple_skips_and_opaque_symbol_token(self):
        for symbol, gap, prefix in product(("−", "(", "%", "％", ".", "+"),
                                           ("\u200b", "\ufeff", "\u200d", "\u034f", "\ufe0f"),
                                           (True, False)):
            for tokens in ([symbol, "", gap, ""], [gap+symbol], [symbol+gap], [gap+symbol+gap, ""]):
                a = case("12")
                left = list(tokens) if prefix else []
                right = list(reversed(tokens)) if not prefix else []
                a.update(predictions=words(left+["12"]+right), matches=[(len(left), 0)])
                x = m.audit(**a)
                self.assertEqual((x["silent_pages"], x["raw_boundary_fields"],
                                  x["silent_stray_fragments"]), (1, 1, 1))
                a["field_states"] = {0: "review"}
                x = m.audit(**a)
                self.assertEqual((x["silent_fields"], x["silent_pages"]), (0, 1))
                a["output_states"] = {0 if prefix else len(tokens): "review"}
                self.assertEqual(m.audit(**a)["silent_pages"], 0)

    def test_never_cross_lines_or_visible_words(self):
        a = case("04")
        for rows, index, line in ((words(["−"], ["", "\u200b", "04"]), 3, 1),
                                  (words(["04", "\ufeff"], ["%"]), 0, 0),
                                  (words(["−", "\u200b", "Label", "", "04"]), 4, 0)):
            a.update(predictions=rows, matches=[(index, 0)], line_matches=[(line, 0)])
            self.assertEqual(m.audit(**a)["automatic_exact_fields"], 1)

    def test_skips_preserve_any_intervening_separator(self):
        for side, first, second in product((-1, 1), ("", " "), ("", "\t")):
            a = case("04")
            row = ["label", "", "04"][::(-side)]
            a.update(predictions=words(row), matches=[(row.index("04"), 0)])
            a["predictions"][1]["before"] = first
            a["predictions"][2]["before"] = second
            x = m.audit(**a)
            self.assertEqual(x["silent_boundary_fields"], int(not first and not second))

    def test_bidi_ambiguity_is_line_scoped(self):
        for marker in ("\u061c", "\u200e", "\u200f", "\u202a", "\u202d", "\u202e", "\u2066", "\u2069"):
            a = case("Label", "word", "৭", groups=[[2]])
            a["predictions"][0]["text"] += marker
            x = m.audit(**a)
            self.assertEqual((x["automatic_exact_fields"], x["silent_pages"]), (0, 1))
            self.assertEqual(m.audit(**dict(a, page_state="review"))["silent_pages"], 0)
            a = case("৭")
            a.update(predictions=words(["Label"+marker], ["৭"]), matches=[(1, 0)], line_matches=[(1, 0)])
            self.assertEqual(m.audit(**a)["silent_pages"], 0)

    def test_suffix_control_and_same_line_visible_sign(self):
        for marker in ("\u200e", "\u202e", "\u2067"):
            a = case("৭", "total", groups=[[0]])
            a["predictions"][1]["text"] += marker
            x = m.audit(**a)
            self.assertEqual((x["silent_bidi_fields"], x["silent_text_fields"]), (1, 0))
            self.assertEqual(m.audit(**dict(a, field_states={0: "review"}))["silent_pages"], 0)
            a = case("৭")
            a.update(predictions=words(["৭", marker, "−"]), matches=[(0, 0)])
            x = m.audit(**a)
            self.assertEqual((x["raw_bidi_fields"], x["raw_boundary_fields"], x["silent_fields"]), (1, 1, 1))
            self.assertEqual(m.audit(**dict(a, field_states={0: "review"}))["silent_stray_fragments"], 1)

    def test_bengali_joiners_remain_literal(self):
        for joiner in ("\u200c", "\u200d"):
            contextual = "ক্"+joiner+"ষ"
            a = case(contextual, "৭")
            self.assertEqual(m.audit(**a)["automatic_exact_fields"], 1)
            a["predictions"][0]["text"] = contextual.replace(joiner, "")
            self.assertEqual(m.audit(**a)["silent_text_fields"], 1)
            a = case("৭")
            a.update(predictions=words(["−", contextual, "৭"]), matches=[(2, 0)])
            self.assertEqual(m.audit(**a)["automatic_exact_fields"], 1)


if __name__ == "__main__":
    unittest.main()
