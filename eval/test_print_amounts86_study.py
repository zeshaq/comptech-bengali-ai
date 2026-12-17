"""Invented CPU probes only. Neither recognition weights nor real documents are needed."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

if __package__:
    from . import print_amounts86_study as study
else:
    import print_amounts86_study as study

s = study.seal


class Study(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_schedule(self):
        self.assertTrue(s.valid(study.source_pin()))
        self.assertEqual(s.runs.FITS,("digits-1217","marks-1217","joint-1217","jpeg-1217",
                                      "marks-1218","jpeg-1218","digits-1218","joint-1218",
                                      "jpeg-1219","joint-1219","marks-1219","digits-1219"))

    def test_overlap(self):
        train,dev,old = [{k:{str(i)+k} for k in s.panel.INVENTORY} for i in range(3)]
        s.separate(train,dev,old)
        for left,right in ((train,dev),(train,old),(dev,old)):
            for k,l in (("aliases","values"),("words","labels"),("ink","ink"),("groups","groups")):
                bad = deepcopy(left)
                bad[k].update(right[l])
                with self.assertRaises(ValueError):
                    s.separate(bad,dev if left is train else train,old)

    def test_receipts(self):
        f = self.root/"tag"
        f.mkdir(mode=0o700)
        for k in ("a","b"):
            (f/k).write_text(k)
            (f/k).chmod(0o600)
        p = self.root/"tag.hashes"
        p.write_text("".join(s.digest(f/k)+"  "+k+"\n" for k in ("a","b")))
        p.chmod(0o600)
        pin = s.digest(p)
        self.assertEqual(s.receipt(self.root,"tag",("a","b"),pin)["a"],s.digest(f/"a"))
        with self.assertRaises(ValueError):
            s.receipt(self.root,"tag",("b","a"),pin)
        (f/"a").write_text("other")
        with self.assertRaises(ValueError):
            s.receipt(self.root,"tag",("a","b"),pin)

    def test_fitting(self):
        want = s.expected("marks-1218",dict(supplement="a"*64,order="b"*64),{},"c"*64)
        fit = dict(want,reader_sha256="e"*64,peak_allocated_mib=4.,peak_reserved_mib=8.,
                   timestamp="2026-12-17T00:05:00+00:00",staging_seconds=2.,fit_seconds=8.,total_seconds=11.,
                   recognition=[dict(epoch=i,steps=448*i,loss=.4,unweighted_ctc=.3,seconds=1.,
                                     words_per_second=86016.) for i in range(1,7)])
        config = {k:v for k,v in fit.items() if k not in s.history.DETAILS}
        end = s.verify(want,config,fit,0)
        with self.assertRaises(ValueError):
            s.verify(want,config,fit,end)
        for k in ("stage","rng_sha256","weight_sha256","order_sha256","pair_order","frozen_cuts","initial"):
            changed = {**fit,k:"f"*64}
            with self.assertRaises(ValueError):
                s.verify(want,{key:changed[key] for key in config},changed,0)
        for k,v in (("matmul_tf32",1),("steps",2687),("recognition",fit["recognition"][:-1]),
                    ("peak_reserved_mib",2.),("reader_sha256",want["initial"])):
            with self.assertRaises(ValueError):
                s.verify(want,config,dict(fit,**{k:v}),0)

    def image(self,blank):
        f = self.root/"test.png"
        im = Image.new("L",(512,80),240)
        if not blank:
            for i in (32,268):
                ImageDraw.Draw(im).rectangle((i,16,i+15,45),fill=104)
        im.save(f)
        h = s.digest(f)
        f.rename(self.root/(h+".png"))
        return dict(img=h+".png",id=h,image_sha256=h,width=512,height=80)

    def test_reprojection_and_prediction(self):
        values = [self.image(True),self.image(False)]
        boxes,proof = study.projection(self.root,values)
        self.assertEqual(boxes,[[],[[32,16,284,46]]])
        self.assertEqual((proof["regions"],proof["wide_fields"]),(1,0))
        path = self.root/"out"
        raw = [dict(values[0],words=[]),dict(values[1],words=[dict(box=boxes[1][0].copy(),text="৮",score=.74)])]
        path.write_bytes(b"".join(map(s.dump,raw)))
        pin = s.digest(path)
        self.assertEqual(study.stream(path,values,boxes,pin)[1][0]["text"],"৮")
        with self.assertRaises(ValueError):
            study.stream(path,values[::-1],boxes,pin)
        raw[1]["words"][0]["box"][2] -= 1
        path.write_bytes(b"".join(map(s.dump,raw)))
        for h in (pin,s.digest(path)):
            with self.assertRaises(ValueError):
                study.stream(path,values,boxes,h)

    def test_timing(self):
        required = dict(n=8064,tf32=False,model="d"*64)
        row = dict(required,timestamp="2026-12-17T00:05:00+00:00",batch_seconds=[1.]*252,
                   peak_allocated_mib=6.,peak_reserved_mib=8.)
        end = study.runtime(row,required,0)
        with self.assertRaises(ValueError):
            study.runtime(row,required,end)
        for k,v in (("tf32",0),("batch_seconds",[1.]*251),("model","c"*64),("tag","x"),
                    ("peak_reserved_mib",float("inf"))):
            with self.assertRaises(ValueError):
                study.runtime(dict(row,**{k:v}),required,0)


if __name__ == "__main__":
    unittest.main()
