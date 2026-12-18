"""Invented receipts and mask checks. No GPU, actual study metadata or production data."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_captures83_study as study
else:
    import print_captures83_study as study


class Receipt(unittest.TestCase):
    def test_runtime(self):
        receipt = dict(seed=1217, lock=study.HISTORY, scripts={}, gpu="test", inputs="inventory",
                       torch="2.8.0+cu128", cuda="12.8", benchmark=False, tf32=False, conv_tf32=True,
                       peak_allocated_mib=1., peak_reserved_mib=2., gaps=1,
                       timestamp="2026-12-17T00:00:00+00:00", batch_seconds=[0.5]*240,
                       receipts={k:{} for k in study.MODES})

        def trial(after=0., **kwargs):
            return study.runtime(dict(receipt, **kwargs), {"gpu":"test","sources":{}},1217,after,"inventory")
        end = trial()
        self.assertEqual(trial(end-121), end)
        for kwargs in (dict(after=end-120),dict(benchmark=0),dict(tf32=True),dict(cuda="12.9"),
                       dict(receipts={}),dict(scripts={"extra":True}),dict(seed=1218),dict(gaps=False),
                       dict(batch_seconds=[0.5]*239),dict(batch_seconds=[float("nan")]*240),
                       dict(peak_reserved_mib=0.99),dict(inputs="other"),dict(extra=None)):
            with self.assertRaises(ValueError):
                trial(**kwargs)

    def test_order(self):
        with TemporaryDirectory() as temp, patch.object(study,"COUNT",2):
            path = Path(temp)/"invented.jsonl"
            items = [dict(id=x*64,img=x*64+".png",image_sha256=x*64,width=512,height=80) for x in "ab"]
            words = [[],[dict(text="৩",box=[1,1,32,30],score=0.5)]]
            path.write_bytes(b"".join(study.dump(dict(it,words=w)) for it,w in zip(items,words)))
            r = dict(sha256=study.digest(path),n=2,geometry="c"*64,regions=1)
            self.assertEqual(study.read(path,r,items),words)
            for fault in (dict(n=2.),dict(sha256="b"*64),dict(geometry="b"*65),dict(regions=0)):
                with self.assertRaises(ValueError):
                    study.read(path,dict(r,**fault),items)
            with self.assertRaises(ValueError):
                study.read(path,r,items[::-1])

    def test_masks(self):
        x = np.full((80,512),236,dtype=np.uint8)
        x[30:60,10:32] = x[32:55,42:82] = 46
        blank = np.full_like(x,254)
        views = [x,blank]
        items = [dict(id=j) for j in range(2)]
        decoded, receipts = {}, {}
        for k in study.MODES:
            h = sha256()
            rows = []
            for i,p in enumerate(views):
                line = (study.m.ink.Line if k == "original" else study.m.robust_ink.RobustLine).observe(p)
                boxes = line.regions([k == "line"]*len(line.gaps))
                rows.append([dict(box=b) for b in boxes])
                h.update(study.dump(dict(id=i,extent=list(line.extent),gaps=[],boxes=boxes)))
            decoded[k] = {s:deepcopy(rows) for s in study.SEEDS}
            receipts[k] = h.hexdigest()

        def observe(data=decoded, layouts=receipts):
            with patch.object(study.m.ink,"load_image", lambda path,item: views[item["id"]]):
                return study.verify_positions(None,items,data,layouts)
        self.assertEqual(observe(),dict(gaps=1,selected=1,geometry=receipts))
        with self.assertRaises(ValueError):
            observe(layouts=dict(receipts,robust="other"))
        for k in study.MODES:
            moved = deepcopy(decoded)
            moved[k][1218][0][0]["box"][0] += 1
            with self.assertRaises(ValueError):
                observe(moved)
            moved[k] = {s:moved[k][1218] for s in study.SEEDS}
            with self.assertRaises(ValueError):
                observe(moved)
        with self.assertRaises(ValueError):
            observe(dict(decoded,original=decoded["line"]))


if __name__ == "__main__":
    unittest.main()
