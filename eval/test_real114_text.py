import unittest

import real114_text as t


class Real114TextTest(unittest.TestCase):
    def test_tokens(self):
        self.assertEqual(t.tokens("পড়লো ।"), ["পড়লো", "।"])
        self.assertEqual(t.tokens("পড়লো।"), ["পড়লো", "।"])
        self.assertEqual(t.tokens("১২,৩৪৫.৬০।"), ["১২,৩৪৫.৬০", "।"])
        self.assertEqual(t.tokens("(ক)"), ["(", "ক", ")"])
        self.assertEqual(t.tokens("শ্যাষম্যাষ...."), ["শ্যাষম্যাষ", "...."])
        self.assertEqual(t.tokens("'টাকা', বলল"), ["'", "টাকা", "',", "বলল"])
        self.assertEqual(t.tokens("  A-1  "), ["A-1"])
        self.assertEqual(t.tokens("--"), ["--"])
        self.assertEqual(t.tokens(""), [])
        self.assertEqual(t.tokens("ক\u09c7\u09be"), ["ক\u09cb"])
        self.assertEqual(t.tokens("৫০."), ["৫০", "."])
        self.assertEqual(t.tokens("Sender sender"), ["Sender", "sender"])
        self.assertEqual(t.tokens("০১/০২/২০২৫"), ["০১/০২/২০২৫"])

    def test_kind(self):
        self.assertEqual(
            [t.kind(tok) for tok in ("।", "....", "১২,৩০০", "A-1", "টাকা", "x", "৫০%")],
            ["mark", "mark", "number", "number", "word", "word", "number"],
        )

    def test_matched(self):
        self.assertEqual(
            t.matched(list("abcd"), list("axcde")),
            ([True, False, True, True], ["x", "e"]),
        )

    def test_page(self):
        self.assertEqual(
            t.page(["মোট ১২,৩০০ টাকা।", "ধন্যবাদ"], ["মোট ১২.৩০০ টাকা ।", "ধন্যবাদ x"]),
            {
                "words": 3,
                "words_read": 3,
                "extra_words": 1,
                "numbers": 1,
                "numbers_read": 0,
                "extra_numbers": 1,
                "marks": 1,
                "marks_read": 1,
                "extra_marks": 0,
                "chars": 21,
                "chars_matched": 20,
                "numbers_sound": False,
            },
        )
        self.assertEqual(
            t.page(["ক খ"], []),
            {
                "words": 2,
                "words_read": 0,
                "extra_words": 0,
                "numbers": 0,
                "numbers_read": 0,
                "extra_numbers": 0,
                "marks": 0,
                "marks_read": 0,
                "extra_marks": 0,
                "chars": 2,
                "chars_matched": 0,
                "numbers_sound": True,
            },
        )
        self.assertEqual(
            t.page([], ["ক ১"]),
            {
                "words": 0,
                "words_read": 0,
                "extra_words": 1,
                "numbers": 0,
                "numbers_read": 0,
                "extra_numbers": 1,
                "marks": 0,
                "marks_read": 0,
                "extra_marks": 0,
                "chars": 0,
                "chars_matched": 0,
                "numbers_sound": False,
            },
        )
        self.assertEqual(
            t.page(["ক খ গ"], ["গ ক খ"]),
            {
                "words": 3,
                "words_read": 2,
                "extra_words": 1,
                "numbers": 0,
                "numbers_read": 0,
                "extra_numbers": 0,
                "marks": 0,
                "marks_read": 0,
                "extra_marks": 0,
                "chars": 3,
                "chars_matched": 2,
                "numbers_sound": True,
            },
        )


if __name__ == "__main__":
    unittest.main()