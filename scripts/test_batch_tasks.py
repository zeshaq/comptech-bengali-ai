import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from . import batch_tasks as b


class Tasks(unittest.TestCase):
    def test_duplicates(self):
        rows=[dict(id=str(i),sha256=str(i//2),disposition="pending",pages=2,family="books") for i in range(5)]
        r=b.classify(rows)
        self.assertEqual(r["copies"],2)
        self.assertEqual(r["unique"],3)
        self.assertEqual(r["training"],0)
        self.assertEqual(r["quarantine"],5)
        with self.assertRaises(ValueError):
            b.classify(rows+[rows[0]])

    def test_errors(self):
        r=b.error_page(["ক্ষ ০৭"],["ক ৭"])
        self.assertEqual(r["conjuncts"],1)
        self.assertEqual(r["missed_conjuncts"],1)
        self.assertEqual(r["numbers_read"],0)
        self.assertEqual(r["same_pages"],1)

    def test_calibration(self):
        from PIL import Image
        clean=Image.new("L",(64,64),255)
        clean.putpixel((30,30),0)
        r=b.compare(clean,clean)
        self.assertEqual(r["mae"],0)
        self.assertEqual(r["ink_delta"],0)
        with self.assertRaises(ValueError):
            b.compare(clean,clean.resize((32,32)))

    def test_train_guard(self):
        r=b.training_plan()
        self.assertFalse(r["launch"])
        self.assertNotEqual(r["train"],r["dev"])
        self.assertEqual(r["rank"],16)

    def test_pair_guard(self):
        with TemporaryDirectory() as d:
            r=b.pairs(Path(d))
            self.assertEqual(r["cleared"],0)

    def test_preflight_rejects_unknown(self):
        with TemporaryDirectory() as d:
            train=Path(d)/"train"
            train.mkdir()
            (train/"manifest.jsonl").write_text("{}")
            with self.assertRaises(ValueError):
                b.preflight(Path(d))

    def test_permissions(self):
        with TemporaryDirectory() as d:
            (Path(d)/"pairs.json").write_text('[{"permission":false}]')
            self.assertEqual(b.pairs(Path(d))["pending"],1)

    def test_duplicate_pairs_are_rejected(self):
        import hashlib
        import json
        with TemporaryDirectory() as d:
            root=Path(d)
            row=dict(permission=True,aligned=True,text_verified=True,prior_use_checked=True,
                     split="calibration",terms="reviewed",provenance="synthetic",family="example")
            for key in ("original","capture"):
                raw=key.encode()
                row[key]=hashlib.sha256(raw).hexdigest()
                (root/(row[key]+".png")).write_bytes(raw)
            (root/"pairs.json").write_text(json.dumps([row,row]))
            with self.assertRaises(ValueError):
                b.pairs(root)
