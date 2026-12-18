"""Checks on the hand ledger and fixture construction. No scorer imports."""
from collections import Counter
import hashlib
import json
import unicodedata
import unittest

if __package__:
    from .pilot_cases import cases
else:
    from pilot_cases import cases


def _words(page):
    return [word for line in page["lines"] for word in line["words"]] if page else []


def _bounds(poly):
    x, y = zip(*poly)
    return min(x), min(y), max(x), max(y)


def _areas(first, second):
    """Intersection, union and lesser area of the axis-aligned test rectangles."""
    def rect(poly):
        l, t, r, b = _bounds(poly)
        if poly != [[l, t], [r, t], [r, b], [l, b]]:
            raise AssertionError("Non-rectangle in a threshold fixture")
        return l, t, r, b, (r-l)*(b-t)

    l, t, r, b, a = rect(first)
    x, y, u, v, c = rect(second)
    overlap = max(0, min(r, u)-max(l, x)) * max(0, min(b, v)-max(t, y))
    return overlap, a+c-overlap, min(a, c)


class Inventory(unittest.TestCase):
    def setUp(self):
        self.rows = cases()
        self.index = {ref["id"]: (ref, pred, counts) for ref, pred, counts in self.rows}

    def test_frozen_inventory(self):
        # Each intentional revision must be independently recounted and repinned.
        data = json.dumps(self.rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(hashlib.sha256(data.encode()).hexdigest(),
                         "50da94a32752febc75b6dfb27b2ed8c11ad01a93f7d0737a59a05f828a38ebef")

    def test_totals_and_controls(self):
        self.assertEqual(len(self.rows), 36)
        self.assertEqual(len(self.index), 36)
        self.assertEqual(len({ref["document"] for ref, _, _ in self.rows}), 36)
        self.assertEqual(Counter(ref["kind"] for ref, _, _ in self.rows),
                         dict(printed=32, blank=2, unsupported=2))
        totals = Counter()
        for ref, pred, ledger in self.rows:
            if ref["kind"] != "printed":
                self.assertIsNone(ledger)
                self.assertEqual((ref["lines"], ref["fields"]), ([], []))
                self.assertIsNotNone(pred)
                continue
            self.assertTrue(all(type(v) is int and v >= 0 for v in ledger.values()))
            self.assertIn(ledger["exact_pages"] + ledger["silent_pages"], (0, 1))
            totals.update(ledger)
        self.assertEqual(dict(totals), dict(
            words=62, predictions=63, matched=54, raw_correct=41, automatic_predictions=53,
            automatic_correct=34, extra_words=9, exact_pages=4, silent_pages=17))
        self.assertEqual({r["id"] for r, _, x in self.rows if x and x["exact_pages"]},
                         {"canonical", "iou-edge", "link-below", "paired-values"})
        self.assertEqual([ref["id"] for ref, pred, _ in self.rows if pred is None], ["missing-record"])

    def test_schema_and_containment(self):
        for ref, pred, _ in self.rows:
            with self.subTest(name=ref["id"]):
                self.assertEqual(set(ref), {"id", "document", "kind", "width", "height", "lines", "fields"})
                if pred:
                    self.assertEqual(set(pred), {"id", "lines", "page_state", "output_states", "field_states"})
                    self.assertEqual(pred["id"], ref["id"])
                    self.assertIn(pred["page_state"], {"auto", "review", "failure"})
                    for states, n in ((pred["field_states"], len(ref["fields"])),
                                      (pred["output_states"], len(_words(pred)))):
                        for key, state in states.items():
                            self.assertTrue(type(key) is int and 0 <= key < n)
                            self.assertIn(state, {"failure", "review"})
                for line in ref["lines"] + (pred["lines"] if pred else []):
                    self.assertEqual(set(line), {"poly", "words"})
                    l, t, r, b = _bounds(line["poly"])
                    self.assertTrue(0 <= l < r <= ref["width"] and 0 <= t < b <= ref["height"])
                    self.assertTrue(line["words"])
                    for j, word in enumerate(line["words"]):
                        self.assertEqual(set(word), {"poly", "text", "before"})
                        self.assertFalse(any(c.isspace() for c in word["text"]))
                        self.assertTrue(not word["before"] or (j and word["before"].isspace()))
                        x, y, u, v = _bounds(word["poly"])
                        self.assertTrue(l <= x < u <= r and t <= y < v <= b)
                refs = _words(ref)
                owners = []
                for field in ref["fields"]:
                    self.assertEqual(field, list(range(field[0], field[-1]+1)))
                    self.assertTrue(any(c.isnumeric() for i in field for c in refs[i]["text"]))
                    owners.extend(field)
                self.assertEqual(owners, sorted(set(owners)))
                for i, word in enumerate(refs):
                    self.assertTrue(word["text"])
                    if any(c.isnumeric() for c in word["text"]):
                        self.assertIn(i, owners)

    def test_literal_hits_on_hand_assigned_pairs(self):
        # Every other page uses the identity prefix, including the earlier
        # prediction in the geometry tie. These are manually chosen indices.
        special = {"missing-word": [(0, 0), (1, 2)], "word-order": [(0, 1), (1, 0)],
                   "line-order": [(0, 1), (1, 0)], "hidden-minus": [(3, 0)]}
        withheld = {"page-review": {0, 1}, "partial-notice": {1, 2},
                    "all-member-notices": {1, 2}, "field-review": {1},
                    "duplicate-leak": {0}, "missing-member": {0}, "extra-review": {1}}
        for ref, pred, ledger in self.rows:
            if not ledger:
                continue
            name = ref["id"]
            with self.subTest(name=name):
                gold, emitted = _words(ref), _words(pred)
                self.assertEqual((ledger["words"], ledger["predictions"]), (len(gold), len(emitted)))
                pairs = special.get(name, [(i, i) for i in range(ledger["matched"])])
                self.assertEqual(len(pairs), ledger["matched"])
                self.assertEqual(len(emitted)-len(pairs), ledger["extra_words"])
                correct = set()
                for j, i in pairs:
                    a, b = gold[i], emitted[j]
                    if a["poly"] != b["poly"][::-1]:
                        overlap, union, _ = _areas(a["poly"], b["poly"])
                        self.assertGreaterEqual(2*overlap, union)
                    if unicodedata.normalize("NFC", a["text"]) == unicodedata.normalize("NFC", b["text"]):
                        correct.add(j)
                blocked = withheld.get(name, set())
                self.assertEqual(ledger["raw_correct"], len(correct))
                self.assertEqual(ledger["automatic_predictions"], len(emitted)-len(blocked))
                self.assertEqual(ledger["automatic_correct"], len(correct-blocked))

    def test_threshold_witnesses(self):
        for name, expected in (("iou-edge", 0), ("iou-below", -36)):
            ref, pred, _ = self.index[name]
            overlap, union, _ = _areas(_words(ref)[0]["poly"], _words(pred)[0]["poly"])
            self.assertEqual(2*overlap-union, expected)
        for name, expected in (("link-edge", 0), ("link-below", -24)):
            ref, pred, _ = self.index[name]
            overlap, union, small = _areas(_words(ref)[1]["poly"], _words(pred)[0]["poly"])
            self.assertLess(2*overlap, union)
            self.assertEqual(2*overlap-small, expected)
        ref, pred, _ = self.index["line-box"]
        overlap, union, _ = _areas(ref["lines"][0]["poly"], pred["lines"][0]["poly"])
        self.assertLess(2*overlap, union)
        self.assertEqual(_words(ref), _words(pred))

    def test_reproducible_no_shared_vertices_or_labels(self):
        self.assertEqual(cases(), self.rows)
        for ref, pred, _ in self.rows:
            for word in _words(pred):
                word["text"] = ""
                word["poly"][0][0] = -1
        self.assertEqual([row[0] for row in cases()], [row[0] for row in self.rows])


if __name__ == "__main__":
    unittest.main()
