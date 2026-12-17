"""Toy grammar and protocol checks without generated evaluation pages."""
from hashlib import sha256
import json
import unittest

import line_roles_control as cpu
import line_roles_prompt as prompt


def sample():
    return ["খাতা | O/১২৩৪৫", "রসিদ নং: (R-০০০৫২)।", "৫.০০ টাকা — সর্বমোট", "জমা: ৫.০০ টাকা",
            "রসিদ জারির দিন: ০৭/০৩/২০৩১", "মেয়াদ: 2032-03-05", "কোনো তথ্য বদলাবে না", "কপি"]


class LineSelection(unittest.TestCase):
    def test_syntax_and_binding(self):
        lines = sample()
        text = "\n".join(lines)
        self.assertEqual(prompt.FIELDS, cpu.FIELDS)
        scanned = cpu.scan(text)
        self.assertEqual([len(v) for v in scanned.values()], [2,2,2])
        answers = dict(zip(cpu.FIELDS, (2,3,5)))
        self.assertEqual(cpu.select(text),answers)
        bound = cpu.bind(text,answers)
        values = [lines[s["line"]-1][s["start"]:s["end"]] for s in bound.values()]
        self.assertEqual(values, ["R-০০০৫২","৫.০০ টাকা","০৭/০৩/২০৩১"])
        # Selecting a typed competitor can be bound without making it the right role.
        other = dict(answers, **{cpu.TOTAL:4})
        self.assertEqual(cpu.bind(text,other)[cpu.TOTAL]["line"],4)

    def test_no_first_duplicate_and_no_role(self):
        for alternative in ("R-০০০৫২","R-০০০৫৩"):
            lines = sample()
            lines[0] = "রসিদ নং: "+alternative
            lines[2] = "অগ্রিম: ৳ ৬৫"
            result,why = cpu.explain("\n".join(lines))
            self.assertIsNone(result[cpu.NUMBER])
            self.assertEqual(why[cpu.NUMBER],"multiple")
            self.assertEqual(why[cpu.TOTAL],"no_match")
            self.assertEqual(result[cpu.DATE],5)

    def test_bad_number_or_type(self):
        text = "\n".join(sample())
        for bad in (0,True,1.0,"4",9,[],{}):
            self.assertRaises(ValueError,cpu.bind,text,dict(zip(cpu.FIELDS,(bad,3,5))))
        wrong = dict(zip(cpu.FIELDS,(3,None,7)))
        self.assertRaises(ValueError,cpu.bind,text,wrong)
        self.assertTrue(all(x is None for x in cpu.bind(text,wrong,strict=False).values()))
        self.assertRaises(ValueError,cpu.bind,text,{})
        self.assertRaises(ValueError,cpu.scan,text+"\n")

    def test_blind_schedule(self):
        rows = []
        for i in range(prompt.N):
            text = "\n".join(["Z"+str(i)]*8)
            rows.append(dict(text=text,id=sha256(text.encode()).hexdigest()))
        rows.sort(key=lambda r:r["id"])
        pack = lambda data:b"".join((json.dumps(r,sort_keys=True)+"\n").encode() for r in data)
        built = prompt.build(pack(rows))
        self.assertEqual(len(built),480)
        self.assertEqual(len(set(prompt.schedule())),480)
        for s,(mode,i) in zip(built,prompt.schedule()):
            self.assertTrue(s.startswith(prompt.PREFIX[mode]) and s.endswith("[8] "+rows[i]["text"].split("\n")[-1]))
            self.assertIn(prompt.GROUNDING,s)
        self.assertRaises(ValueError,prompt.build,pack(rows[::-1]))
        rows[0]["answer"] = None
        self.assertRaises(ValueError,prompt.build,pack(rows))


if __name__ == "__main__":
    unittest.main()
