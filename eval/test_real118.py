"""Checks for Real 118 on invented lines."""
import unittest

import real118 as r


class Classes(unittest.TestCase):
    def test_each_class_in_order(self):
        self.assertEqual(r.classify("বাংলা", "xyz", 0.1), "line_lost")
        self.assertEqual(r.classify("১২৩", "মোট 123 টাকা", 0.9), "writing_form")
        self.assertEqual(r.classify("বাড়ি", "বাড়ি গেল", 0.9), "writing_form")
        self.assertEqual(r.classify("আমার", "আ মার দেশ", 0.9), "spacing")
        self.assertEqual(r.classify("আমার", "আমাব দেশ", 0.9), "one_sign")
        self.assertEqual(r.classify("আমার", "তোরা দেশ", 0.9), "misread")

    def test_one_edit(self):
        self.assertTrue(r.one_edit("abc", "abd"))
        self.assertTrue(r.one_edit("abc", "abcd"))
        self.assertTrue(r.one_edit("abc", "bc"))
        self.assertFalse(r.one_edit("abc", "abc"))
        self.assertFalse(r.one_edit("abc", "bcd"))

    def test_a_line_finds_its_band_after_an_extra_crop(self):
        self.assertEqual(r.best_band(0, "এক দুই", 2, ["~", "এক দুই", "তিন চার"])[1], 1)
        self.assertEqual(r.best_band(0, "এক", 1, []), (0.0, None))

    def test_only_unread_words_are_sorted(self):
        page = dict(id="p", book="b", bands=[dict(id="c0"), dict(id="c1")])
        rows = r.sort_page((page, ["আমার দেশ।", "সোনার বাংলা"], ["আমাব দেশ।", "সোনার বাংলা"]))
        self.assertEqual([(x["word"], x["cause"], x["band"]) for x in rows], [("আমার", "one_sign", "c0")])

    def test_a_test_page_stops_the_run(self):
        with self.assertRaises(SystemExit):
            r.scored([dict(id="p", aside=False)], {"p": dict(split="test")})

    def test_verdict_needs_words_numbers_and_books(self):
        def make(words, numbers):
            return dict(words=100, words_read=words, numbers_read=numbers)
        books = {"syllable-27": {i: make(10, 1) for i in range(6)}, "v1": {i: make(12, 1) for i in range(6)}}
        self.assertTrue(r.verdict({"syllable-27": make(60, 5), "v1": make(65, 5)}, books, "v1")["clearly_better"])
        self.assertFalse(r.verdict({"syllable-27": make(60, 5), "v1": make(64, 5)}, books, "v1")["clearly_better"])
        self.assertFalse(r.verdict({"syllable-27": make(60, 5), "v1": make(70, 4)}, books, "v1")["clearly_better"])


if __name__ == "__main__":
    unittest.main()
