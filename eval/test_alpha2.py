"""No private data. Verify symmetric guards and unchanged paired exposure."""
from collections import Counter
import unittest

if __package__:
    from . import alpha2_fields as af
else:
    import alpha2_fields as af

import alpha2_train as at


def empty():
    return {k: set() for k in ("words", "labels", "families", "values", "images")}


class Exclusions(unittest.TestCase):
    def test_legacy_prefix_and_guard_pin(self):
        self.assertEqual(len(af.guards.PINS), 46)
        self.assertEqual(af.guards.GUARDS, "940d4c69f84ce997c4fb22a1636edc09bb18ccbc1268204124fdac5a5551798e")
        pool = empty()
        pool["values"].add(af.old.key("00052317"))
        for text in ("52৩1৭", "০52৩a1৭", "০০52X৩Y1৭"):
            self.assertTrue(af.old.allowed(text, pool))
            self.assertFalse(af.guards.admissible(text, pool))
        self.assertTrue(af.guards.admissible("052318", pool))
        self.assertTrue(af.guards.admissible("onlyLetters", pool))

    def test_every_prefix_and_both_digit_scripts(self):
        for n in range(21):
            value = "0"*n + "3602"
            for k, literal in (("values", value), ("labels", value), ("words", value.translate(af.old.BENGALI))):
                pool = empty()
                pool[k].add(af.old.key(literal))
                self.assertFalse(af.guards.admissible("৩A৬0X2", pool))
        with self.assertRaisesRegex(ValueError, "length"):
            af.guards.admissible("1"*25, empty())

    def test_train_redraw_retains_tasks(self):
        tasks = at.original.schedule()[:12]
        items, count = at.plans(tasks, empty())
        self.assertEqual(count, 0)
        for view in (0, 1):
            deny = empty()
            old = items[0][1][view]
            digest = af.old.key("000"+af.old.numeric(old))
            deny["values"].add(digest)
            fresh, count = at.plans(tasks, deny)
            self.assertGreater(count, 0)
            self.assertEqual([t for t, _ in fresh], tasks)
            self.assertNotEqual(fresh[0][1][view], old)
            for t, (number, alpha) in fresh:
                self.assertTrue(af.guards.admissible(number, deny))
                self.assertTrue(af.guards.admissible(alpha, deny))
                self.assertEqual([i for i in range(t.n) if number[i] != alpha[i]], [t.index])
                self.assertEqual(alpha[t.index], t.letter)

    def test_dev_redraw_preserves_roles(self):
        rng = af.Random("synthetic-roles")
        used = empty()
        slots = (6, 9, 4, 8)
        script = af.old.scripts("alternating", 12, False)
        group = af.old.codes(rng, used, script, slots, "rCzr", True, 2)
        labels = af.replace_alias(group, slots, used, rng)
        self.assertTrue(set(group).isdisjoint(labels))
        self.assertEqual([c.isascii() for c in group[0]], [c.isascii() for c in labels[0]])
        self.assertEqual("".join(labels[-1][i] for i in slots), "rCzr")
        self.assertEqual(int(labels[0][2]), int(labels[0][3]))
        self.assertTrue(all(af.old.numeric(s).startswith("0") for s in labels))

    def test_full_dev_assignment_and_shared_scorer(self):
        design, _ = af.plan(empty())
        self.assertEqual(len(design), 1560)
        self.assertIs(af.score, af.old.score)
        self.assertIs(af.paired_vectors, af.old.paired_vectors)
        edits = [Counter() for _ in range(4)]
        keys = set()
        for meta, labels, slots in design:
            if meta["kind"] == "code":
                for i, j in enumerate(slots):
                    edits[i][labels[-1][j]] += 1
            for label in labels:
                hashes = af.old.values(label)
                self.assertTrue(keys.isdisjoint(hashes))
                self.assertTrue(all(128 <= int(h[:2], 16) < 160 for h in hashes))
                keys.update(hashes)
        self.assertEqual(len(keys), 5760)
        self.assertTrue(all(len(c) == 52 and set(c.values()) == {24} for c in edits))


if __name__ == "__main__":
    unittest.main()
