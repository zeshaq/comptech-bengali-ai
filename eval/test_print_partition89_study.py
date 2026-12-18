"""Invented inputs for blind evidence reconstruction, receipt integrity and control retention."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

READY = all(find_spec(k) for k in ("numpy","PIL"))
if READY:
    from PIL import Image,ImageDraw
    if __package__:
        from . import print_partition89_study as study
    else:
        import print_partition89_study as study
    lock,dump = study.lock,study.dump


@unittest.skipUnless(READY,"Requires the panel scoring environment")
class Evidence(unittest.TestCase):
    def test_sign_and_tie(self):
        joint = dict(logits=[0.],spans=[[1.,2.],[1.]],margins=[0.],score=2.,cuts=[False],tied=True)
        self.assertEqual(study.decision("joint",1,joint),[False])
        for change in (dict(tied=1),dict(tied=False),dict(margins=[-0.]),dict(cuts=[True]),
                       dict(cuts=[0]),dict(score=1.),dict(logits=[0]),dict(extra=None),dict(spans=[[1.]])):
            with self.assertRaises(ValueError):
                study.decision("joint",1,dict(joint,**change))
        scores = dict(logits=[0.],margins=[0.],cuts=[True],tied=True)
        self.assertEqual(study.decision("varied",1,scores),[True])
        self.assertEqual(study.decision("unary",1,dict(scores,residual=[-0.])),[True])
        for change in (dict(logits=[.1]),dict(residual=[1.]),dict(tied=1),dict(margins=[1.])):
            with self.assertRaises(ValueError):
                study.decision("varied",1,dict(scores,**change))
        with self.assertRaises(ValueError):
            study.decision("unary",1,scores)

    def test_float32(self):
        row = dict(logits=[1.,-2.],residual=[2.**(-25),.5],margins=[1.,-1.5],cuts=[True,False],tied=False)
        self.assertEqual(study.decision("unary",2,row),[True,False])
        for change in (dict(margins=[1.+2.**(-25),-1.5]),dict(residual=[2.**(-25),.5001]),dict(logits=[1.,1e300])):
            with self.assertRaises(ValueError):
                study.decision("unary",2,dict(row,**change))

    def test_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root/"inputs"
            inputs.mkdir()
            img = Image.new("L",(70,48),244)
            d = ImageDraw.Draw(img)
            for x in (10,40):
                d.rectangle([x,12,x+10,36],fill=17)
            file = inputs/"test.png"
            img.save(file)
            k = lock.digest(file)
            file.rename(inputs/(k+".png"))
            item = dict(id=k,img=k+".png",image_sha256=k,width=70,height=48)
            manifest = inputs/"manifest.jsonl"
            manifest.write_bytes(dump(item))
            line = study.measures.m.robust_ink.RobustLine.observe(study.measures.ink.load_image(inputs,item))
            self.assertEqual(len(line.gaps),1)
            decision = dict(logits=[0.],cuts=[True],tied=True,margins=[0.])
            methods = dict(varied=decision,unary=dict(decision,residual=[0.]),
                           joint=dict(decision,cuts=[False],spans=[[0.,0.],[0.]],score=0.))
            proof = dict(id=k,methods=methods,extent=line.extent,gaps=line.gaps)
            evidence = root/"positions"
            evidence.write_bytes(dump(proof))
            files = {}
            for arm,values in methods.items():
                boxes = line.regions(values["cuts"])
                words = [dict(box=b,text="1",score=0.89) for b in boxes]
                files[arm] = root/arm
                files[arm].write_bytes(dump(dict(item,words=words)))
            with patch.multiple(lock,INPUT=lock.digest(manifest),COUNT=1,GAPS=1):
                actual = study.replay(inputs,evidence,files)
                self.assertEqual(actual["joint"]["omitted_ties"],1)
                self.assertEqual(actual["varied"]["regions"],2)
                for change in (dict(extent=[]),dict(id="different"),dict(gaps=[[2,4]])):
                    evidence.write_bytes(dump(dict(proof,**change)))
                    with self.assertRaises(ValueError):
                        study.replay(inputs,evidence,files)
                evidence.write_bytes(dump(proof))
                saved = files["joint"].read_bytes()
                for wrong in (files["varied"].read_bytes(),saved*2):
                    files["joint"].write_bytes(wrong)
                    with self.assertRaises(ValueError):
                        study.replay(inputs,evidence,files)

    def test_runtime(self):
        seal = dict(sources={},gpu="device")
        receipt = dict(seed=1217,lock="pin",scripts={},gpu="device",gaps=lock.GAPS,
                       torch="2.8.0+cu128",cuda="12.8",benchmark=False,tf32=False,conv_tf32=True,
                       positions="e"*64,receipts={k:{} for k in lock.METHODS},timestamp="2026-12-18T03:00:00+00:00",
                       peak_allocated_mib=512.,peak_reserved_mib=700.,batch_seconds=[.2]*168)
        end = study.runtime(receipt,seal,1217,0,"pin")
        with self.assertRaises(ValueError):
            study.runtime(receipt,seal,1217,end,"pin")
        for change in (dict(seed=1218),dict(batch_seconds=[.2]*167),dict(peak_reserved_mib=510.),
                       dict(tf32=0),dict(benchmark=True),dict(positions="X"*64),dict(lock="x"),dict(receipts={})):
            with self.assertRaises(ValueError):
                study.runtime(dict(receipt,**change),seal,1217,0,"pin")

    def test_receipt_canonicalization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"doc"
            body = dump({"a":False})
            pin = sha256(body).hexdigest()
            root.write_bytes(body)
            self.assertEqual(lock.document(root,pin),{"a":False})
            for raw in (body[:-1],b'{"a":true, "a":false}\n'):
                root.write_bytes(raw)
                with self.assertRaises(ValueError):
                    lock.document(root,lock.digest(root))
            root.write_bytes(body)
            indirect = root.with_name("link")
            indirect.symlink_to(root)
            with self.assertRaises(ValueError):
                lock.document(indirect,pin)

    def test_schedule(self):
        src = {"train_partition89.py":"code","partition89.py":"net","train_spacing78.py":"previous"}
        base = dict(initial="old",script="old")
        stats = dict(losses=[.5]*14,steps=4144,tokens_per_epoch=1319625,positives_per_epoch=206336,order="key")
        anchor = dict(config=base,metrics=stats,evidence=dict(manifest="gold"),final="c"*64,
                      gpu="cuda",gpu_name="L40S",torch="torch",cuda="cuda",strict=True,tf32=False,cudnn_tf32=False,
                      peak_allocated_mib=100.,peak_reserved_mib=120.,encode_seconds=.2,training_seconds=1.,elapsed=2.)
        doc = dict(anchor,config=lock.config(anchor,src,"joint"),initial_logits="probe")
        def validate(row):
            lock.validate("joint",row,dict(probe="probe"),anchor,src)
        validate(doc)
        for change in (dict(initial_logits="wrong"),dict(config=lock.config(anchor,src,"unary")),
                       dict(metrics=dict(stats,order="different")),dict(metrics=dict(stats,losses=[.3]*13)),
                       dict(strict=1),dict(tf32=True),dict(elapsed=.8),dict(peak_reserved_mib=30.),
                       dict(evidence={}),dict(final=lock.INITIAL)):
            with self.assertRaises(ValueError):
                validate(dict(doc,**change))


if __name__ == "__main__":
    unittest.main()
