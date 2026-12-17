import unittest

import numpy as np

if __package__:
    from . import alpha_study as s
else:
    import alpha_study as s


class Verification(unittest.TestCase):
    def test_partial_batch(self):
        mode,n,pin = s.runs.SPLITS["fields"]
        row = dict(mode=mode, n=n, input_sha256=pin, predictions_sha256="sample", seconds=18.2,
                   batch_seconds=[.1]*176, peak_reserved_mib=20, peak_allocated_mib=12,
                   wide_regions=1, wide_fields=1, max_frame_regions=1, regions=5616)
        self.assertEqual(s.timing(row,"fields","sample")["tail"], 16)
        for diff in (dict(batch_seconds=[.1]*175), dict(n=n-16), dict(input_sha256="other"),
                     dict(seconds=float("inf")), dict(batch_seconds=[float("nan")]*176),
                     dict(peak_allocated_mib=25), dict(seconds=17.2)):
            with self.assertRaises(ValueError):
                s.timing({**row, **diff},"fields","sample")

    def test_geometry(self):
        observed = [[dict(box=[0,0,250,10])], []]
        counts = s.runs.observer.widths([dict(words=r) for r in observed])
        s.validate_geometry(observed, dict(counts,regions=1))
        for k in (*counts, "regions"):
            with self.assertRaises(ValueError):
                s.validate_geometry(observed,{**counts,"regions":1,k:999})

    def test_common_resampling(self):
        # Two seeds change in opposite directions on the same sources.
        # Treating the two as independent would produce a nonzero interval.
        rows = [[1,0,-1],[-1,0,1],[0,0,0]]
        rng = np.random.Generator(np.random.PCG64(5402))
        draws = rng.integers(3, size=(s.DRAWS,3))
        d = s.changes(rows,draws)
        self.assertEqual(d["paired_95_pp"],[0,0])
        self.assertEqual(d["gains"],[1,1,0])
        self.assertEqual(d["losses"],[1,1,0])
        self.assertEqual(s.changes([[1,1,1]]*3,draws)["delta_pp"],100)
        for bad in (rows[:2], [[2,0,1]]*3):
            with self.assertRaises(ValueError):
                s.changes(bad,draws)

    def test_pool_parent_once(self):
        obs = {t:({"code":{"exact":np.asarray([True,False,True])}},None) for t in s.runs.TAGS}
        self.assertEqual(s.pool(obs,"parent")["code"],dict(n=3,exact=2))
        self.assertEqual(s.pool(obs,"alpha")["code"],dict(n=9,exact=6))

    def test_preserve_damage(self):
        data = {}
        for arm,flags in (("alpha",[True,False,False]),("number",[False,True,False])):
            for tag in s.tags(arm):
                scores = {"two":{"exact":np.asarray(flags,dtype=bool)}}
                signatures = {"two":{str(k): (((),arm),) for k in range(3)}}
                data[tag] = scores,signatures
        draws = np.tile(np.arange(3),(s.DRAWS,1))
        d = s.contrast(data,"number","alpha",{3:draws})["two"]
        self.assertEqual(d["changed_wrong"],[1]*3)
        self.assertEqual(d["changed"],[3]*3)
        self.assertEqual(d["exact"]["losses"],[1]*3)
        self.assertEqual(d["exact"]["gains"],[1]*3)
        self.assertEqual(d["exact"]["delta_pp"],0)


class DigitAudit(unittest.TestCase):
    def test_equal_length_only(self):
        if __package__:
            from .alpha_digit_errors import events
        else:
            from alpha_digit_errors import events
        self.assertEqual(events("২", "21"), {"different_length": True})
        self.assertEqual(events("৩", "A"), {"equal_length": True})
        self.assertEqual(set(events("23", "13")), {"equal_length", "same_script_wrong_digit"})
        self.assertEqual(set(events("৪8", "4২")), {"equal_length", "script_change", "to_ascii",
                         "to_bengali", "wrong_value", "same_value"})


if __name__ == "__main__":
    unittest.main()
