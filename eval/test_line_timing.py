from pathlib import Path
from unittest import TestCase, mock

import numpy as np

if __package__:
    from . import line_timing as t
else:
    import line_timing as t


class TestLineTiming(TestCase):
    def test_ordered_inputs(self):
        arrays = {w:[np.full((n, w//4, 165), i, dtype=np.float32) for i in (1,2,3)]
                  for w,n in t.replay.pilot.BUCKETS.items()}
        out = t.pack(arrays)
        self.assertEqual([len(b) for b in out], [32]*7+[18]+[32]*12+[10,32,32,2])
        self.assertTrue(all(np.array_equal(b[-1,:,0,0], [1,2,3]) and not b.flags.writeable for b in out))
        arrays[768][1][-1,-1,-1] = np.inf
        with self.assertRaises(ValueError):
            t.pack(arrays)
        with self.assertRaises(ValueError):
            t.pack({})

    def test_expected_complete(self):
        rows = [dict(bucket=w,slot=i,raw=dict.fromkeys(t.replay.KEYS,[1,2,3]))
                for w,n in t.replay.pilot.BUCKETS.items() for i in range(n)]
        self.assertEqual(len(t.expected(rows)),64)
        for invalid in (rows[:-1],rows[::-1],rows[1:]+rows[:1]):
            with self.assertRaises(ValueError):
                t.expected(invalid)
        rows[-1]["raw"].pop("beam")
        with self.assertRaises(ValueError):
            t.expected(rows)

    def test_cpu_isolation(self):
        with mock.patch.object(Path, "read_text", return_value="4"):
            with self.assertRaises(ValueError):
                t.cores([0,1,2,3])
            with self.assertRaises(ValueError):
                t.cores([0,1,2])
