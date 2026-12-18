"""No checkpoint calls or parser decisions. Test source edits and exact binding only."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import line_roles_b_set as b
import line_roles_prompt as first


class RevisionB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = b.build()

    def test_rebuild_before_any_decisions(self):
        with patch.object(b.cpu,"explain",side_effect=AssertionError), patch.object(b.cpu,"select",side_effect=AssertionError):
            summary = b.audit(self.rows)
        self.assertEqual((summary["documents"],summary["groups"],summary["reworded_pages"]),(240,60,92))
        self.assertEqual((summary["identical_literals"]["unique"],summary["identical_literals"]["duplicate"]),(60,96))
        self.assertEqual(sum(summary["candidate_scripts"].values()),1440)
        for f in b.base.FIELDS:
            self.assertEqual(summary["positions"][f],{i:15 for i in range(1,9)})
            self.assertEqual(summary["reasons"][f],dict(unique=120,absent=56,conflict=32,duplicate=32))

    def test_exact_rewording_preserves_all_other_characters_and_roles(self):
        def key(r):
            return r["group"],r["state"],r["order"]

        source = {key(r):(s,r) for s,r in b.base.build()}
        groups = set()
        for page,ref in self.rows:
            old,prior = source.pop(key(ref))
            text = old["text"]
            for (f,index),label in b.REPLACEMENTS.items():
                text = text.replace(b.base.CURRENT[f][index],label)
            self.assertTrue(text == page["text"])
            if text != old["text"]:
                groups.add(ref["group"])
            self.assertTrue(all(ref[k] == prior[k] for k in ("answers","reasons","target","change")))
            for f in b.base.FIELDS:
                for x,y in zip(prior["candidates"][f],ref["candidates"][f],strict=True):
                    self.assertTrue((x["line"],x["current"]) == (y["line"],y["current"]))
                    a = old["text"].splitlines()[x["line"]-1]
                    z = text.splitlines()[y["line"]-1]
                    self.assertTrue(a[x["start"]:x["end"]] == z[y["start"]:y["end"]])
        self.assertEqual(len(groups),25)
        self.assertFalse(source)

    def test_prompt_conditions_and_batching(self):
        self.assertEqual(b.prompt.schedule(),first.schedule())
        for prefix in b.prompt.PREFIX.values():
            self.assertTrue(prefix.endswith(b.prompt.GROUNDING))
        raw = b._bytes(self.rows,0)
        prompts = b.prompt.build(raw)
        self.assertEqual(len(prompts),480)
        for text,(kind,i) in zip(prompts,b.prompt.schedule(),strict=True):
            lines = self.rows[i][0]["text"].splitlines()
            numbered = "\n".join(f"[{j}] {line}" for j,line in enumerate(lines,1))
            self.assertTrue(text == b.prompt.PREFIX[kind]+numbered)
        self.assertRaises(ValueError,b.prompt.build,b._bytes(self.rows,1))

    def test_illicit_metadata_change(self):
        self.assertRaises(ValueError,b.audit,b.base.build())
        rows = deepcopy(self.rows)
        rows[0][1]["order"] ^= 1
        self.assertRaises(ValueError,b.audit,rows)
        rows = deepcopy(self.rows)
        rows[0][1]["candidates"][b.base.FIELDS[0]][0]["start"] += 1
        self.assertRaises(ValueError,b.audit,rows)

    def test_private_stage_and_replay(self):
        with TemporaryDirectory() as parent:
            root = Path(parent)/"b"
            pin = b.prepare(root)
            self.assertEqual(b.prepare(root,verify=True),pin)
            receipt = json.loads((root/"summary.json").read_bytes())
            self.assertEqual(receipt["version"],"receipt-lines-57-2")
            self.assertEqual(receipt["requests"],480)
            self.assertRaises(FileExistsError,b.prepare,root)
            raw = root/"inputs/pages.jsonl"
            raw.write_bytes(raw.read_bytes()[:-1])
            self.assertRaises(ValueError,b.prepare,root,verify=True)


if __name__ == "__main__":
    unittest.main()
