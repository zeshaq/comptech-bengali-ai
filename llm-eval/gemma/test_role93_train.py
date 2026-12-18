"""Exhaustive, offline checks for the independently authored receipt grammar."""

import hashlib
import json
import unittest
from unicodedata import normalize

if __package__:
    from . import role93_train as train
else:
    import role93_train as train


_FIELDS = (("id", train._ID), ("total", train._TOTAL), ("date", train._DATE))
_SHA256 = "557148bf72bc11143d4664e6db7446d1e484bbba5b13e549ad355f7e69868567"


def _insert(template, phrase):
    before, after = template.split("{}")
    return before + phrase + after


class ReceiptTrainingTest(unittest.TestCase):
    def test_role_pairs(self):
        for field, pairs in _FIELDS:
            self.assertEqual(len(pairs), 24)
            self.assertEqual(len({noun for pair in pairs for noun in pair}), 48)
            for target, other in pairs:
                with self.subTest(field=field, target=target):
                    for noun in (target, other):
                        self.assertEqual(noun, normalize("NFC", noun))
                        if field == "id":
                            self.assertTrue(noun.endswith(" নম্বর"))
                        elif field == "total":
                            self.assertTrue(noun.endswith(("দাম", "মূল্য", "পরিমাণ", "মাশুল", "খরচ", "ভ্যাট")))
                        else:
                            self.assertTrue(noun.endswith(" তারিখ"))
                    if field == "total":
                        self.assertTrue(target.endswith(("দাম", "মূল্য")))
                        self.assertTrue(any(cue in target for cue in ("সমন্বয়", "চূড়ান্ত", "যোগবিয়োগ", "ছাড়")))
                    else:
                        self.assertIn("রসিদ", target)
                        self.assertTrue("এই " in target or "বর্তমান " in target)
                        if field == "date":
                            self.assertIn("প্রথম", target)

    def test_status_pairs(self):
        # These are checks on the authored frames only. The location of a
        # negation or a time word matters even when both cues are present.
        cues = (
            ("সঠিক", "ভুল"),
            ("অনুমোদিত", "বাতিল"),
            ("সঠিক", "ভুল"),
            ("সঠিক", "ভুল"),
            ("ঠিক লিখেছেন", "ভুল লিখেছেন"),
            ("তথ্য বহাল", "তথ্য বাদ"),
            ("গৃহীত", "প্রত্যাখ্যাত"),
            ("নির্ভুল", "ভুল"),
            ("এখনো কার্যকর", "আর কার্যকর নয়"),
            ("নির্ভুল", "ভুল"),
            ("এখন সঠিক", "এখন বাতিল"),
            ("বহাল রাখা", "প্রত্যাহার করা"),
            ("অনুমোদিত", "বাতিল করা"),
            ("এখন অনুমোদিত", "এখন বাতিল"),
            ("নির্ভুলভাবে", "ভুলভাবে"),
            ("বাতিল হয়নি, বহাল আছে", "বহাল নেই, বাতিল হয়েছে"),
        )
        self.assertEqual(len(train._FRAMES), 16)
        self.assertEqual(len(cues), 16)
        self.assertEqual(len({frame for pair in train._FRAMES for frame in pair}), 32)
        for (current, withdrawn), (yes, no) in zip(train._FRAMES, cues):
            self.assertIn(yes, current)
            self.assertIn(no, withdrawn)
            for frame in (current, withdrawn):
                self.assertEqual(frame.count("{}"), 1)
                self.assertEqual(frame, normalize("NFC", frame))

    def test_every_record_and_position(self):
        rows = train.families()
        self.assertIs(type(rows), list)
        self.assertEqual(len(rows), 1152)
        for index, row in enumerate(rows):
            field_index, within = divmod(index, 384)
            noun_index, frame_index = divmod(within, 16)
            field, pairs = _FIELDS[field_index]
            target, other = pairs[noun_index]
            current, withdrawn = train._FRAMES[frame_index]
            with self.subTest(record=index):
                self.assertIs(type(row), dict)
                self.assertEqual(row, {
                    "field": field,
                    "values": [
                        _insert(current, target),
                        _insert(withdrawn, target),
                        _insert(current, other),
                        _insert(withdrawn, other),
                    ],
                })

    def test_every_label(self):
        seen = set()
        for index, row in enumerate(train.families()):
            for slot, label in enumerate(row["values"]):
                with self.subTest(record=index, slot=slot):
                    self.assertIs(type(label), str)
                    self.assertEqual(label, normalize("NFC", label))
                    self.assertTrue(1 <= len(label) <= 128)
                    self.assertTrue(label.isprintable())
                    self.assertEqual(label, " ".join(label.split()))
                    self.assertTrue(set(label).isdisjoint(":—|=\u200c\u200d"))
                    self.assertFalse(any(char.isnumeric() for char in label))
                    self.assertTrue(all(char in " ()," or 0x0980 <= ord(char) <= 0x09FF for char in label))
                    key = (row["field"], normalize("NFC", label.casefold()))
                    self.assertNotIn(key, seen)
                    seen.add(key)
        self.assertEqual(len(seen), 4608)

    def test_frozen_bytes_and_fresh_output(self):
        rows = train.families()
        payload = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
        self.assertEqual(hashlib.sha256(payload.encode("utf-8")).hexdigest(), _SHA256)
        other = train.families()
        self.assertEqual(rows, other)
        rows[0]["values"].clear()
        rows[-1].clear()
        self.assertEqual(other, train.families())


if __name__ == "__main__":
    unittest.main()
