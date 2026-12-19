"""Checks for the silent-numeric diagnostic: the silent-error test and the caller format rules.

The data-dependent reconstruction is checked by the harness itself, which refuses to analyse
until it reproduces the locked Pages 106 token counts. These unit checks cover the reading-only
logic: which readings count as silent, and what each caller format rule refers.
"""
import unittest

import silentnum as s


def row(ref, got, kind="switch_in_run"):
    return dict(ref=ref, got=got, kind=kind, state="exact" if got == ref else "wrong")


class Helpers(unittest.TestCase):
    def test_scripts_and_one_script(self):
        self.assertEqual(s.scripts("123"), {"en"})
        self.assertEqual(s.scripts("১২৩"), {"bn"})
        self.assertEqual(s.scripts("১2"), {"bn", "en"})
        self.assertEqual(s.scripts("abc-"), set())
        self.assertTrue(s.one_script("123"))
        self.assertTrue(s.one_script("১২৩"))
        self.assertFalse(s.one_script("১2"))
        self.assertFalse(s.one_script(""))

    def test_has_letter(self):
        self.assertTrue(s.has_letter("4C50"))
        self.assertTrue(s.has_letter("2892U4"))
        self.assertFalse(s.has_letter("00252"))
        self.assertFalse(s.has_letter("০৮১৮৩"))

    def test_role_safe_marks_lettered_tokens_other(self):
        self.assertEqual(s.role_safe("2892U4"), "other")
        self.assertEqual(s.role_safe("00252"), "id")


class Silent(unittest.TestCase):
    def test_a_silent_error_is_a_wrong_single_script_reading_without_a_letter(self):
        self.assertTrue(s.is_silent(row("০০252", "00252")))
        self.assertTrue(s.is_silent(row("071289৪", "0712898")))
        self.assertTrue(s.is_silent(row("2892U4", "289204", kind="one_letter")))

    def test_an_exact_mixed_or_lettered_reading_is_not_silent(self):
        self.assertFalse(s.is_silent(row("০০252", "০০252")))
        self.assertFalse(s.is_silent(row("2892U4", "2892U4", kind="one_letter")))

    def test_a_still_mixed_reading_is_not_silent(self):
        self.assertFalse(s.is_silent(row("০০252", "0০252")))
        self.assertFalse(s.is_silent(row("৪২,৪১6.55", "8২,৪১6.55")))


class Rules(unittest.TestCase):
    def test_field_one_script_refers_only_mixed_readings(self):
        self.assertFalse(s.RULES["field_one_script"](row("০০252", "00252")))
        self.assertTrue(s.RULES["field_one_script"](row("০০252", "0০252")))

    def test_field_fixed_length_refers_only_length_changes(self):
        self.assertFalse(s.RULES["field_fixed_length"](row("০০252", "00252")))
        self.assertTrue(s.RULES["field_fixed_length"](row("০০252", "0025")))

    def test_field_mixed_refers_single_script_readings(self):
        self.assertTrue(s.RULES["field_mixed"](row("০০252", "00252")))
        self.assertFalse(s.RULES["field_mixed"](row("০০252", "0০252")))

    def test_field_alnum_letter_refers_only_a_letterless_letter_field(self):
        self.assertTrue(s.RULES["field_alnum_letter"](row("2892U4", "289204", kind="one_letter")))
        self.assertFalse(s.RULES["field_alnum_letter"](row("2892U4", "2892U4", kind="one_letter")))
        self.assertFalse(s.RULES["field_alnum_letter"](row("০০252", "00252", kind="switch_in_run")))


if __name__ == "__main__":
    unittest.main()