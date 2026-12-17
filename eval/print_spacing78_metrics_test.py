"""Synthetic paired denominators, safeguards and independently enumerated group draws."""
from collections import Counter
from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from . import print_spacing78_metrics as s
else:
    import print_spacing78_metrics as s


def groups():
    rows = {"2":[2,4,0,1,5], "1":[1,1,2,2,2],"4":[1,0,0,0,1],"3":[0,2,3,4,6]}
    return {key:[row.copy() for _ in s.RATES] for key,row in rows.items()}


def trial():
    d = s.estimate(groups(),draws=5)
    a = d["relative-varied"]
    a["ordinary_partition"]["interval_pp"]=[0.01,0.02]
    for rate in ("partition_compact","placed","pages","single_split","pair_join"):
        a[rate]["delta"] = 0
    return d


class Matched(unittest.TestCase):
    def test_joint_draws(self):
        results = s.estimate(groups(),draws=500)
        rng = np.random.default_rng(7801)
        draw = rng.integers(0,4,size=(500,4))
        rows = [v[0] for k,v in sorted(groups().items())]
        for name,coeff in s.PLAN.items():
            def delta(row):
                return sum(x*y for x,y in zip(row[:-1],coeff,strict=True))
            samples = [100*sum(delta(rows[i]) for i in ids)/sum(rows[i][-1] for i in ids) for ids in draw]
            value = results[name]["placed"]
            self.assertEqual(value["n"],14)
            self.assertEqual(value["delta"],sum(map(delta,rows)))
            self.assertEqual(value["up"]+value["down"]+value["tied"],4)
            np.testing.assert_array_equal(value["interval_pp"], np.percentile(samples,[2.5,97.5]))
        b = results["both-relative"]["pages"]
        f = results["focus-varied"]["pages"]
        self.assertEqual(results["interaction"]["pages"]["delta"], b["delta"]-f["delta"])

    def test_shared_denominators(self):
        def fixture():
            return {"geometry":{}, "pooled":{"placed":Counter(gold=20, correct=14)}}
        tables = {key:fixture() for key in s.ARMS}
        row = s.rate_data(tables)[list(s.RATES).index("placed")]
        self.assertEqual(row,[14]*4+[20])
        for wrong in (Counter(gold=19,correct=14), Counter(gold=20,correct=21)):
            tables["relative"]["pooled"]["placed"] = wrong
            with self.assertRaises(ValueError):
                s.rate_data(tables)
        with self.assertRaises(ValueError):
            s.estimate({"a":[[0,0,0,0,0]]*len(s.RATES)},draws=5)

    def test_separate_decision(self):
        self.assertTrue(s.decision(trial())["advance"])
        for rate in ("partition_compact","placed","pages","single_split","pair_join"):
            data = trial()
            data["relative-varied"][rate]["delta"] = 1 if rate in ("single_split","pair_join") else -1
            decision = s.decision(data)
            self.assertTrue(decision["primary_supported"])
            self.assertFalse(decision["safeguards"][rate])
            self.assertFalse(decision["advance"])
        data = trial()
        data["relative-varied"]["ordinary_partition"]["interval_pp"][0] = 0
        self.assertFalse(s.decision(data)["advance"])

    def test_page_reuse_per_reader(self):
        previous = (Counter(exact=0), {seed:Counter(exact=int(seed==1218)) for seed in s.SEEDS})
        new = (Counter(exact=1), {seed:Counter(exact=int(seed==1219)) for seed in s.SEEDS})
        out, readers = s.page_change(previous,new)
        self.assertEqual(out["exact_gained"],1)
        self.assertEqual(readers[1217]["exact_lost"],0)
        self.assertEqual(readers[1218]["exact_lost"],1)
        self.assertEqual(readers[1219]["exact_gained"],1)
        totals = s.metric.Tables()
        totals.add([("pages",4)],out,readers)
        self.assertEqual(totals.result()["geometry"]["pages"]["pages"],4)
        self.assertEqual(totals.result()["pooled"]["pages"]["pages"],12)

    def test_requires_twelve_trusted_files(self):
        with TemporaryDirectory() as d:
            files = {a:{} for a in s.ARMS}
            pins = deepcopy(files)
            for arm in s.ARMS:
                for seed in s.SEEDS:
                    p = Path(d)/(arm+str(seed))
                    p.write_bytes(b"{}\n"*5376)
                    p.chmod(0o600)
                    files[arm][seed] = p
                    pins[arm][seed] = s.ink.digest(p)
            self.assertEqual(len(s.files(files,pins)["relative"][1217]),5376)
            p.write_bytes(b"{}\n"*5375)
            with self.assertRaises(ValueError):
                s.files(files,pins)
            pins["both"][1219] = s.ink.digest(p)
            with self.assertRaises(ValueError):
                s.files(files,pins)
            del files["relative"][1217]
            with self.assertRaises(ValueError):
                s.files(files,pins)


if __name__=="__main__":
    unittest.main()
