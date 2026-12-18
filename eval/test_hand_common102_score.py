"""Tie ambiguity, non-monotone transitions and the actual batch tail are separate."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

from . import hand_common102_score as s


class Cases(unittest.TestCase):
    @staticmethod
    def read(target, text):
        ref = s.metrics._parse(target)
        units = s.gcer.seg(ref.norm)
        mask = sum(1<<i for i,u in enumerate(units) if s.gcer.conj_class(u))
        return s.pairs.measure(ref,text,set(ref.raw),units,mask)

    def test_all_switches(self):
        on, off = (self.read("ক্ষ", t) for t in ("ক্ষ", "ক"))
        for bits in product((0,1), repeat=4):
            readings = [(off,on)[i] for i in bits]
            key = "".join(map(str,bits))
            table = s.patterns(readings,1)
            self.assertEqual(set(table), set(s.PATTERNS))
            for name,counts in table.items():
                self.assertEqual(counts, dict.fromkeys(("observed","forced","possible"), int(key == name)))
            steps = s.changes(readings,1)
            for name,(i,j) in s.STEPS.items():
                self.assertEqual(steps[name]["gained"], int(bits[i] < bits[j]))
                self.assertEqual(steps[name]["lost"], int(bits[i] > bits[j]))
            s.check_group(dict(steps=steps,patterns=table))

    def test_ambiguous_middle(self):
        full, half, empty = (self.read("ক্ষক্ষ", t) for t in ("ক্ষক্ষ", "ক্ষ", ""))
        rows = (full, half, half, empty)
        p, changes = s.patterns(rows,3), s.changes(rows,3)
        self.assertEqual(p["1100"],dict(observed=0, forced=0, possible=2))
        self.assertEqual(s.endpoint_losses(rows,3)["1100"],p["1100"])
        self.assertEqual(sum(x["possible"] for x in p.values()),8)
        self.assertEqual(changes["B_G"]["guaranteed_lost"],2)
        self.assertEqual(changes["BC_GC"]["possible_lost"],2)
        self.assertEqual((changes["BC_GC"]["lower"],changes["BC_GC"]["upper"]),(0,0))
        s.check_group(dict(steps=changes,patterns=p))
        bad = deepcopy(changes)
        bad["GC_G"]["before_digits_ok"] += 1
        with self.assertRaises(ValueError):
            s.check_group(dict(steps=bad,patterns=p))
        p["1100"]["observed"] = 1
        with self.assertRaises(ValueError):
            s.check_group(dict(steps=changes,patterns=p))

    def test_possible_loss_outside_the_original_cohort(self):
        ambiguous = self.read("ক্ষক", "কক্ষ")
        rows = (ambiguous,) * 4
        self.assertEqual(s.patterns(rows,1)["1100"]["possible"], 1)
        self.assertEqual(s.endpoint_losses(rows,1)["1100"]["possible"], 0)

    def test_tail_shape(self):
        self.assertEqual([s.batch((w,n-1)) for w,n in s.decoder.SIZES.items()],[23,4,2,4])
        self.assertEqual(s.groups(False,(768,835),(1280,2)),
                         ("all","complement","different_width","same_batch_size","different_shape"))
        self.assertEqual(s.groups(True,(768,831),(768,832)),
                         ("all","strict","same_width","different_batch_size","different_shape"))
        self.assertIn("same_shape",s.groups(False,(512,32),(512,74)))
        for slot in ((512,-1),(512,407),(1536,1)):
            with self.assertRaises(ValueError):
                s.batch(slot)

    def test_original_sources(self):
        for module,h in s.SOURCES.items():
            self.assertEqual(s.digest(Path(module.__file__)),h)
        self.assertEqual(s.decoder.PROTOCOL,s.crops.PLAN)
        self.assertEqual(s.crops.ARCHIVE,s.study.CROPS)


if __name__ == "__main__":
    unittest.main()
