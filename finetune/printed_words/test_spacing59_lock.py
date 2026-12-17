import copy
from importlib.util import find_spec
import unittest

if find_spec("PIL") and find_spec("numpy"):
    import spacing59_lock as lock


@unittest.skipUnless(find_spec("PIL") and find_spec("numpy"), "Image environment")
class FitPairs(unittest.TestCase):
    def test_authorization(self):
        a = dict(timestamp="2026-12-17T10:00:00Z",training_seconds=1.,final="a",config=dict(arm="control"),
                 metrics=dict(losses=[.1],order="123"),evidence=dict(index="a",valid="v",labels="l"))
        b = dict(timestamp="2026-12-17T10:00:02Z",training_seconds=1.,final="b",config=dict(arm="varied"),
                 metrics=dict(losses=[.2],order="123"),evidence=dict(index="b",valid="v",labels="l"))
        lock.paired(a,b)
        for part,k in (("metrics","order"), ("evidence","valid"), ("evidence","labels")):
            changed = copy.deepcopy(b)
            changed[part][k] = "drift"
            with self.assertRaises(ValueError):
                lock.paired(a,changed)
        for change in (dict(timestamp=a["timestamp"]),dict(final="a"),dict(evidence=a["evidence"])):
            with self.assertRaises(ValueError):
                lock.paired(a,{**b,**change})
