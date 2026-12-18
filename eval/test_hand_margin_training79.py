"""Training schedule and isolation tests using only invented data."""
from importlib.util import find_spec
import unittest
import os


@unittest.skipUnless(all(find_spec(x) for x in ("torch","safetensors","PIL"))
                    and (find_spec("cv2") or os.getenv("BENCH74")),"Requires CPU margin training stack")
class Fit(unittest.TestCase):
    def test_schedule_and_determinism(self):
        from eval import hand_margin_train79 as t
        t.torch.manual_seed(50)
        x = t.torch.rand(66,4,21,48)
        y = t.torch.rand(66,4)*.4-.2
        a,b = t.fresh(1217),t.fresh(1217)
        initial = t.state(a)
        first = t.optimize(a,x,y,1217,2)
        second = t.optimize(b,x,y,1217,2)
        self.assertNotEqual(t.state(a),initial)
        self.assertEqual(t.state(a),t.state(b))
        self.assertEqual(first,second)
        self.assertEqual([r["steps"] for r in first],[2,2])
        self.assertNotEqual(first[0]["order"],first[1]["order"])

    def test_folder_separation(self):
        from eval import hand_margin_inputs79 as e

        def fake(lo,hi,n,hits,valid):
            return [dict(folder_group=lo+i%(hi-lo),boxes=[[]]*(hits//n+int(i<hits%n)),
                         links=[True]*(valid//n+int(i<valid%n))) for i in range(n)]

        first = fake(41,61,80,1410,1405)
        second = fake(61,127,334,6046,6019)
        rows = first+second
        arr = e.np.asarray([item["folder_group"] for item in rows])
        a,b = e.split(arr,rows,"fit")
        self.assertEqual(b,second)
        self.assertTrue((a>=61).all())
        self.assertEqual(e.split(arr,rows,"comparison")[1],first)
        rows[10]["folder_group"] = 61
        with self.assertRaises(ValueError):
            e.split(arr,rows,"fit")
