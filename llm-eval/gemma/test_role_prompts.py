from collections import Counter
from hashlib import sha256
import json
import unittest

from cases import EXTRACT
import role_prompts as prompts


class PromptTests(unittest.TestCase):
    def test_no_source_edits(self):
        text = "রসিদ\n  মোট  ০০৭ টা.  "
        self.assertEqual(prompts.compose("original", text), EXTRACT + text)
        self.assertEqual(prompts.compose("roles", text), prompts.ROLES + EXTRACT + text)
        self.assertTrue(prompts.compose("cited", text).endswith("[1] রসিদ\n[2]   মোট  ০০৭ টা.  "))
        for bad in ("", "a\nb\n", "a\r\nb", "a\n \nb"):
            with self.assertRaises(ValueError):
                prompts.compose("roles", bad)

    def test_order(self):
        order = prompts.schedule()
        self.assertEqual(len(order), 768)
        self.assertEqual(len(set(order)), 768)
        self.assertEqual(sorted(Counter(mode for mode, i in order[::12]).values()), [21, 21, 22])
        for k in range(0, 768, 12):
            batches = [order[k+i:k+i+4] for i in range(0, 12, 4)]
            self.assertEqual({g[0][0] for g in batches}, set(prompts.CONDITIONS))
            self.assertEqual(len({tuple(i for _, i in g) for g in batches}), 1)

    def test_blind(self):
        docs = [dict(id=sha256(str(i).encode()).hexdigest(), text=str(i)) for i in range(256)]
        docs.sort(key=lambda row: row["id"])

        def build(rows):
            return prompts.build(b"".join((json.dumps(row)+"\n").encode() for row in rows))
        self.assertEqual(len(build(docs)), 768)
        for rows in (docs[::-1], docs[:-1], docs[:1] + docs[:-1],
                     [{**docs[0], "truth": None}] + docs[1:], [{**docs[0], "text": "x"}] + docs[1:]):
            with self.assertRaises(ValueError):
                build(rows)
