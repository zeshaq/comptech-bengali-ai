"""Panel invariants, without scoring either the parser or a model."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import line_roles_control as cpu
import line_roles_prompt as prompt
import line_roles_set as panel


class LinePanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = panel.build()

    def test_panel_without_parser_or_truth_in_prompt(self):
        with patch.object(cpu,"select",side_effect=AssertionError), patch.object(cpu,"explain",side_effect=AssertionError):
            self.assertTrue(self.rows == panel.build())
            summary = panel.audit(self.rows)
        self.assertEqual((summary["documents"],summary["groups"]),(240,60))
        self.assertEqual(sum(summary["candidate_scripts"].values()),1440)
        self.assertEqual(summary["identical_literals"]["duplicate"],96)
        self.assertGreater(summary["identical_literals"]["unique"],0)
        self.assertEqual(set(summary["supported_fields"]),{0,1,2,3})
        raw = b"".join(panel.pack(s) for s,r in self.rows)
        self.assertTrue(all(s.keys() == {"id","text"} for s,r in self.rows))
        requests = prompt.build(raw)
        for request,(condition,i) in zip(requests,prompt.schedule(),strict=True):
            lines = self.rows[i][0]["text"].split("\n")
            body = "\n".join(f"[{j}] {s}" for j,s in enumerate(lines,1))
            self.assertTrue(request == prompt.PREFIX[condition] + body)

    def test_typed_answers_without_position_or_precedence_prior(self):
        for f in panel.FIELDS:
            position, rank, reasons = Counter(), Counter(), Counter()
            for src,r in self.rows:
                c = r["candidates"][f]
                answer = r["answers"][f]
                reasons[r["reasons"][f]] += 1
                nr = [i for i,p in enumerate(c) if p["current"]]
                if answer is None:
                    self.assertNotEqual(len(nr),1)
                else:
                    position[answer] += 1
                    rank[nr[0]] += 1
                    self.assertEqual(len(nr),1)
                    self.assertEqual(answer,c[nr[0]]["line"])
            self.assertEqual(position,{i:15 for i in range(1,9)})
            self.assertEqual(rank,{0:60,1:60})
            self.assertEqual(reasons,dict(unique=120,absent=56,conflict=32,duplicate=32))

    def test_edits_and_reversal(self):
        groups = defaultdict(dict)
        for src,r in self.rows:
            groups[r["group"]][r["state"],r["order"]] = src["text"].split("\n"),r
        for g in groups.values():
            for o in (0,1):
                lines, a = g[0,o]
                revised, b = g[1,o]
                f = a["target"]
                k = a["answers"][f]
                self.assertIsNotNone(k)
                self.assertEqual(g[0,1-o][1]["answers"][f],9-k)
                diff = {i for i,(s,t) in enumerate(zip(lines,revised),1) if s != t}
                self.assertTrue(diff.issubset({p["line"] for p in a["candidates"][f]}))
                if a["change"].startswith("swap_"):
                    self.assertEqual(len(diff),2)
                    self.assertEqual(k == b["answers"][f], a["change"] == "swap_values")
                    self.assertIn(b["answers"][f],diff)
                else:
                    self.assertEqual(len(diff),1)
                    self.assertIsNone(b["answers"][f])
                    self.assertEqual(k in diff,a["change"] == "withdraw")

    def test_detect_reference_edits(self):
        for key in ("start","end","line","current"):
            rows = deepcopy(self.rows)
            p = rows[0][1]["candidates"][panel.FIELDS[0]][0]
            p[key] = not p[key] if key == "current" else p[key]+1
            self.assertRaises(ValueError,panel.audit,rows)
        for key,value in (("group","other"),("order",5),("state",7),("target","bad"),("change","unknown")):
            rows = deepcopy(self.rows)
            rows[0][1][key] = value
            self.assertRaises(ValueError,panel.audit,rows)
        self.assertRaises(ValueError,panel.audit,self.rows[::-1])

    def test_private_reconstruction_and_tamper(self):
        with TemporaryDirectory() as parent:
            root = Path(parent)/"staged"
            digest = panel.prepare(root)
            self.assertEqual(digest,panel.prepare(root,verify=True))
            summary = json.loads((root/"summary.json").read_bytes())
            self.assertEqual(summary["requests"],480)
            self.assertEqual(summary["inputs_sha256"],panel.digest((root/"inputs/pages.jsonl").read_bytes()))
            self.assertRaises(FileExistsError,panel.prepare,root)
            extra = root/"inputs/answers"
            extra.touch()
            self.assertRaises(ValueError,panel.prepare,root,verify=True)
            extra.unlink()
            refs = root/"references.jsonl"
            refs.chmod(0o644)
            self.assertRaises(ValueError,panel.prepare,root,verify=True)
            refs.chmod(0o600)
            refs.write_bytes(refs.read_bytes()[:-1])
            self.assertRaises(ValueError,panel.prepare,root,verify=True)


if __name__ == "__main__":
    unittest.main()
