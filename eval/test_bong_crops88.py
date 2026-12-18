"""Synthetic checks only. No corpus, model files, fit data or readings."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
    from eval import bong_crops88 as c
    import cv2
    READY = True
except ModuleNotFoundError as exc:
    if exc.name not in ("cv2","numpy","PIL"):
        raise
    READY = False


@unittest.skipUnless(READY,"Use the image or margin environment")
class Blinded(unittest.TestCase):
    def setUp(self):
        self.bgr = np.random.default_rng(88).integers(0,256,(100,1600,3),dtype=np.uint8)
        self.gray = cv2.cvtColor(self.bgr,cv2.COLOR_BGR2GRAY)
        self.boxes = [[20,5,700,55],[35,44,500,99]]
        self.pool = defaultdict(dict)

    def test_exact_76_region_conversion(self):
        for box in [*self.boxes,[0,0,1600,1],[0,2,1520,50],[0,2,1521,50]]:
            x,y,u,v = box
            value = c.crop(self.pool,self.gray,box)
            expected = c.old.padded(defaultdict(dict),self.bgr[y:v,x:u])
            self.assertEqual(value,dict(box=box,**expected))
        self.assertTrue(value["unsupported"])
        for k in ("slot","raster_sha256","bucket"):
            self.assertIsNone(value[k])
        for bad in ([0,0,5,101],[-1,2,9,10],[True,0,9,10],[3,3,3,4]):
            with self.assertRaises(ValueError):
                c.crop(self.pool,self.gray,bad)

    def test_once_per_page(self):
        def adjust(boxes,d,w,h):
            rows = [c.margins.correct(b,x,w,h) for b,x in zip(boxes,d,strict=True)]
            return [a for a,_ in rows], sum(b for _,b in rows)
        delta = np.array([[.2,0.,-.2,.25],[0.,0.,0.,0.]])
        edge = SimpleNamespace(predict=Mock(return_value=delta),adjust=adjust)
        routes,failed,pin = c.projections(self.gray,self.boxes,[],[.1,0.,.1,0.],edge)
        self.assertEqual(tuple(routes),c.METHODS)
        self.assertEqual(routes["base"],self.boxes)
        self.assertEqual(routes["median"][0],[25,5,705,55])
        self.assertEqual(routes["learned"],[[30,5,690,68],self.boxes[1]])
        self.assertFalse(any(failed.values()))
        self.assertEqual(pin,c.digest(delta.tobytes()))
        self.assertEqual(len(edge.predict.call_args.args[1]),2)
        for box,image in zip(self.boxes,edge.predict.call_args.args[1],strict=True):
            np.testing.assert_array_equal(c.margins.edges(self.gray,box), image)
        empty,_,_ = c.projections(self.gray,[],[],[0.]*4,edge)
        self.assertTrue(all(not rows for rows in empty.values()))
        edge.predict.assert_called_once()

    def bundle(self,root):
        root.mkdir(mode=0o700)
        (root/"inputs").mkdir(mode=0o700)
        records = []
        for i,b in enumerate(self.boxes):
            routes = {}
            for m in c.METHODS:
                box = [0,0,1550,1] if i and m == "learned" else b
                routes[m] = {"crops":[c.crop(self.pool,self.gray,box)]}
            records.append(dict(index=i,routes=routes))
        arrays = c.inventory(records,self.pool)
        for name,value in arrays.items():
            c.save(root/"inputs"/name,value)
        baseline = c.signature([r["routes"]["base"]["crops"] for r in records])
        for field,val in (("COUNT",2),("ROWS",2),("BASE",baseline)):
            ctx = patch.object(c,field,val)
            ctx.start()
            self.addCleanup(ctx.stop)
        links = c.save(root/"links.json",c.packed(records)+b"\n")
        summary = dict(c.recipe(),inputs=c.digest(arrays["hashes.json"]),links=links,
                       counts=c.counts(records),distinct=2,fallbacks=dict.fromkeys(c.METHODS,0),
                       residuals="f"*64)
        return c.save(root/"crops.json",c.packed(summary)+b"\n")

    def test_deduplication_limits_and_slot_binding(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/"trial"
            pin = self.bundle(root)
            records,info = c.verify(root,pin)
            self.assertEqual(info["distinct"],2)
            self.assertEqual(info["counts"]["learned"],dict(uses=2,distinct=1,unsupported=1))
            self.assertEqual(tuple(records[0]["routes"]),c.METHODS)
            lookup = c.slots(root/"inputs", info["inputs"])
            supported = records[0]["routes"]["median"]["crops"][0]
            missing = records[1]["routes"]["learned"]["crops"][0]
            for changed in (dict(supported,slot=True),dict(supported,raster_sha256="0"*64),
                            dict(supported,unsupported=True),dict(missing,slot=0)):
                with self.assertRaises(ValueError):
                    c.validate_link(changed,lookup)
            with self.assertRaises(ValueError):
                c.validate(records,dict(lookup,**{"spare":"unused"}))
            records[0]["routes"]["base"]["crops"][0]["box"] = [21,5,701,55]
            with self.assertRaises(ValueError):
                c.validate(records,lookup)
            records[0]["routes"]["base"]["crops"].clear()
            with self.assertRaises(ValueError):
                c.validate(records,lookup)

    def test_pins_and_extra_or_damaged_rasters(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/"trial"
            pin = self.bundle(root)
            with self.assertRaises(ValueError):
                c.verify(root,"e"*64)
            surprise = root/"inputs"/"links.json"
            surprise.symlink_to(root/"links.json")
            with self.assertRaises(ValueError):
                c.verify(root,pin)
            surprise.unlink()
            image = next((root/"inputs").glob("*.npy"))
            with image.open("ab") as stream:
                stream.write(b"extra")
            with self.assertRaises(ValueError):
                c.verify(root,pin)

    def test_no_implicit_replacement(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"bong88").mkdir(mode=0o700)
            with patch.object(c,"build") as build:
                with self.assertRaises(ValueError):
                    c.stage(root)
                build.assert_not_called()

    def test_restore_does_not_reopen_training_arrays(self):
        # An invented archive with only the allowed receipt interfaces.
        info = dict(part="fit",source="source",stage_sha256="stage",median=[0.]*4,matched=6038)
        fits = {k:dict(final=k) for k in ("1","2","3")}
        lock = dict(train="training",input=info,receipts=dict.fromkeys(fits,"pin"),fits=fits)
        train = SimpleNamespace(recipe=lambda:dict(program="builder"),
                                restore=lambda path,pin,seed,receipt:(seed,dict(final=str(seed))))
        edge = SimpleNamespace(LOCK=c.LOCK,training=train,stage=SimpleNamespace(__file__=__file__),
                               TRAIN="training",STAGE="source",STAGE_CODE="stage",BUILDER="builder",
                               head=SimpleNamespace(SEEDS=(1,2,3)))
        with TemporaryDirectory() as temp, patch.object(c,"read"), patch.object(c,"document") as doc:
            root = Path(temp)
            (root/"margin79/train").mkdir(mode=0o700,parents=True)
            (root/"margin79").chmod(0o700)
            doc.side_effect = [lock,info]
            self.assertEqual(c.restore(root,edge),([1,2,3],[0.]*4,["1","2","3"]))
            doc.side_effect = [lock,dict(info,median=[0.,.1,0.,0.])]
            with self.assertRaises(ValueError):
                c.restore(root,edge)
            doc.side_effect = [dict(lock,fits=dict(fits,unknown={})),info]
            with self.assertRaises(ValueError):
                c.restore(root,edge)


if __name__ == "__main__":
    unittest.main()
