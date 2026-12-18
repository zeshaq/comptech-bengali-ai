"""Invented CPU-only checks of the training supplement. No historical data reads."""
import ast
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import amount86_train as a
else:
    import amount86_train as a


def task(**kwargs):
    return dict(dict(group=a.key("test-amount86"),face="Sans",size=22,contrast=110,first="bengali",
                     script="alternating",format="grouped",length=7,leading=True,quality=52),**kwargs)


def sample():
    """One permitted code for in-memory tests, without consulting any external list."""
    return next("0"+str(i) for i in range(100000,110000)
                if all(int(a.key(v)[:2],16)<112 for v in (str(i),"0"+str(i))))


def few():
    return [task(group=a.key("fixture-"+str(q)),quality=q,format=fmt) for q,fmt in
            ((None,"grouped"),(52,"bare"),(82,"grouped"))]


class Roster(unittest.TestCase):
    def test_exposure_cross(self):
        rows = a.design()
        self.assertEqual(a.coverage(rows)["cells"],512)
        self.assertEqual(sha256(a.t.encoded(rows)).hexdigest(),a.DESIGN_SHA256)
        self.assertEqual(Counter(r["quality"] for r in rows),{None:6144,52:3072,82:3072})
        self.assertEqual(set(Counter((r["script"],r["leading"],r["length"]) for r in rows).values()),{384})
        for k in ("alternating","block"):
            by = Counter((r["first"],r["length"],r["leading"],r["quality"]) for r in rows if r["script"]==k)
            self.assertEqual(len(by),48)
            self.assertTrue(all(n == (96 if key[-1] is None else 48) for key,n in by.items()))
        for mutation in (dict(quality=None),dict(group=rows[1]["group"]),dict(length=6)):
            damaged = [dict(rows[0],**mutation),*rows[1:]]
            with self.assertRaises(ValueError):
                a.coverage(damaged)

    def test_recognizer_schema_without_importing_torch(self):
        tree = ast.parse(Path(a.__file__).with_name("train_alpha.py").read_text())
        expected, = [ast.literal_eval(item.value) for item in tree.body if isinstance(item,ast.Assign)
                     and any(getattr(t,"id",None) == "SCHEMA" for t in item.targets)]
        self.assertEqual(a.SCHEMA,expected)
        self.assertEqual(len(a.ALPHABET),145)
        self.assertEqual(set(a.LOOKUP.values()),set(range(1,146)))

    def test_spelling(self):
        for n,expected in enumerate(("৳01,234.56","৳0,12,345.67","৳01,23,456.78","৳0,12,34,567.89"),7):
            raw = "0123456789"[:n]
            self.assertEqual(a.amount(raw,"grouped"),expected)
            for script in a.PATTERNS:
                for first in a.PATTERNS[:2]:
                    if script in a.PATTERNS[:2] and script != first:
                        with self.assertRaises(ValueError):
                            a.spell(raw,script,first)
                        continue
                    text = a.spell(raw,script,first)
                    flags = [v.isascii() for v in text]
                    self.assertEqual(flags[0],first=="ascii")
                    self.assertEqual(sum(x!=y for x,y in zip(flags,flags[1:])),
                                     {"alternating":n-1,"block":1}.get(script,0))
                    if script == "block":
                        self.assertNotEqual(flags[n//2-1],flags[n//2])
                    self.assertEqual(a.panel.k.digits(text),raw)
                    for fmt in a.DESIGN["format"]:
                        label = a.amount(text,fmt)
                        self.assertEqual("".join(v for v in label if v.isdecimal()),text)
                        self.assertEqual("".join(str(int(x)) if x.isdecimal() else x for x in label),
                                         expected if fmt=="grouped" else raw[:-2]+"."+raw[-2:])

    def test_partitions_and_aliases(self):
        raw = sample()
        plain = raw[1:]
        (digits,marks),used = a.reserve(task(),raw,a.fresh(),a.fresh())
        self.assertEqual(used["values"],{a.key(plain),a.key(raw)})
        self.assertEqual(used["aliases"],{a.key(plain.zfill(n)) for n in range(6,25)})
        self.assertEqual(used["labels"],{a.key(digits),a.key(marks)})
        for inventory,version in [("labels",marks),("words",marks.translate(a.t.cw.TO_ASCII)),
                                  ("families","#"+plain),("values",plain),("aliases",plain.zfill(24)),
                                  ("labels",plain.zfill(24).translate(a.t.cw.TO_BN))]:
            blocked = a.fresh()
            blocked[inventory].add(a.key(version))
            self.assertIsNone(a.reserve(task(),raw,blocked,a.fresh()))
            self.assertIsNone(a.reserve(task(),raw,a.fresh(),blocked))
        self.assertIsNone(a.reserve(task(),raw,a.fresh(),used))
        self.assertFalse(a.fields.admissible(digits,a.fresh(),"dev"))
        bad = next("0"+str(i) for i in range(100000,110000)
                   if int(a.key(str(i))[:2],16)>=112 and int(a.key("0"+str(i))[:2],16)<112)
        self.assertIsNone(a.reserve(task(),bad,a.fresh(),a.fresh()))
        with self.assertRaises(ValueError):
            a.reserve(task(),"00"+plain[1:],a.fresh(),a.fresh())

    def test_guard_receipt_cannot_silently_change(self):
        with TemporaryDirectory() as name:
            lab = Path(name)
            root = lab/"captures83-dev"
            root.mkdir(mode=0o700)
            a.t.sy.write(root/"summary.json",b"{}")
            with patch.object(a.earlier,"history",return_value=(a.fresh(),{})):
                with self.assertRaisesRegex(ValueError,"receipt"):
                    a.history(lab)


class Construction(unittest.TestCase):
    def test_exact_original_estimator_and_captures(self):
        r = task()
        (plain,marked),fresh = a.reserve(r,sample(),a.fresh(),a.fresh())
        with patch.object(a.panel.old.robust_ink.RobustLine,"observe",side_effect=AssertionError):
            meta,crops = a.render(r,(plain,marked),a.fresh(),a.fresh(),fresh)
        self.assertEqual(len(fresh["crops"]),4)
        self.assertEqual(len(fresh["ink"]),2)
        for text,clean,noisy in ((plain,"digits","jpeg"),(marked,"marks","joint")):
            bg,image,truth = a.earlier.render(dict(r,texts=[text]))
            self.assertEqual(meta["paper_sha256"],a.panel.digest_pixels(np.asarray(bg)))
            buf = BytesIO()
            image.save(buf,"JPEG",quality=52)
            with Image.open(BytesIO(buf.getvalue())) as photo:
                for frame,arm in ((image,clean),(photo,noisy)):
                    raw = np.asarray(frame)
                    line = a.ink.Line.observe(raw)
                    expected,steps = line.word(line.extent)
                    info = meta["arms"][arm]
                    self.assertEqual(list(line.extent),info["extent"])
                    self.assertEqual(info["box"],truth[0]["box"])
                    self.assertEqual(info["frames"],steps)
                    self.assertEqual(info["jpeg_sha256"],None if arm == clean else sha256(buf.getvalue()).hexdigest())
                    np.testing.assert_array_equal(crops[arm],expected)

    def test_missing_wrong_and_infeasible_crops(self):
        image = Image.new("L",(512,80),245)
        with self.assertRaisesRegex(a.Redraw,"unlocated"):
            a.measure(image,[4,6,80,40],"1234567",None)
        ImageDraw.Draw(image).rectangle((4,6,10,70),fill=35)
        with self.assertRaisesRegex(a.Redraw,"unlocated"):
            a.measure(image,[90,6,120,40],"1234567",None)
        with self.assertRaisesRegex(a.Redraw,"shrink"):
            a.measure(image,[4,6,11,71],"1111111",None)
        self.assertEqual(a.min_steps("০০.৩৩"),7)
        self.assertEqual(a.min_steps("০0.৩3"),5)

    def test_no_partial_approval_on_collision(self):
        r = task()
        first,_ = a.accept(r,a.fresh(),a.fresh(),Counter())
        for k,column in (("images","image_sha256"),("pixels","pixel_sha256"),("crops","crop_sha256"),
                         ("ink","ink"),("compact_ink","compact_ink")):
            blocked,used,why = a.fresh(),a.fresh(),Counter()
            blocked[k].add(first["arms"]["joint"][column])
            other,_ = a.accept(r,blocked,used,why)
            self.assertGreaterEqual(why["duplicate_"+k],1)
            self.assertNotEqual(first["scene"],other["scene"])
            self.assertNotEqual(first["digits"],other["digits"])
            self.assertTrue(all(other[k]==v for k,v in r.items()))
            self.assertEqual(len(used["crops"]),4)
            self.assertEqual(len(used["families"]),1)
            self.assertFalse(blocked[k] & used[k])
        with patch.object(a,"reserve",return_value=None) as trial:
            with self.assertRaisesRegex(ValueError,"256"):
                a.accept(r,a.fresh(),a.fresh(),Counter())
            self.assertEqual(trial.call_count,256)

    def test_impossible_or_misaligned_tensors_fail(self):
        tasks = few()
        data,ledger,_,metrics = a.collect(tasks,a.fresh())
        pin = metrics["order_sha256"]
        self.assertEqual(metrics["shifts"]["jpeg-digits"]["changed_crops"],2)
        self.assertEqual(metrics["shifts"]["joint-marks"]["changed_crops"],2)
        for arm,k,i,v in [("digits","targets",(0,23),1),("jpeg","targets",(1,0),1),
                          ("marks","sizes",1,25),("joint","frames",2,0)]:
            col = data[arm][k]
            old = col[i].copy()
            col[i] = v
            with self.assertRaises(ValueError):
                a.validate(data,tasks,pin)
            col[i] = old
        with self.assertRaisesRegex(ValueError,"order"):
            a.validate(data,tasks,"0"*64)
        data["joint"]["word_images"][0,0,0] = 85
        with self.assertRaisesRegex(ValueError,"JPEG pair"):
            a.validate(data,tasks,pin)
        with self.assertRaisesRegex(ValueError,"ledger mismatch"):
            a.check_ledger(data,tasks,ledger)

    def test_small_exclusive_stage_and_replay(self):
        rows = few()
        pins = sha256(a.t.encoded(rows)).hexdigest()
        with TemporaryDirectory() as folder, patch.object(a,"design",return_value=rows), \
             patch.object(a,"history",return_value=a.fresh()), patch.object(a,"DESIGN_SHA256",pins), \
             patch.object(a,"COUNT",3), patch.object(a,"coverage",return_value={"count":3}), \
             patch.object(a,"integrity",return_value={}):
            lab = Path(folder)
            root = lab/"fixture"
            first = a.stage(lab,root)
            old = {p:p.stat().st_mtime_ns for p in root.iterdir()}
            self.assertEqual(a.stage(lab,root,True),first)
            self.assertEqual(old,{p:p.stat().st_mtime_ns for p in root.iterdir()})
            doc = json.loads((root/"summary.json").read_bytes())
            self.assertEqual(doc["files"].keys(),a.NAMES)
            self.assertEqual(doc["estimator"],"ink.Line.observe")
            self.assertEqual(len(list(root.glob("*.npy"))),16)
            for p in old:
                self.assertFalse(p.stat().st_mode & 0o077)
            with self.assertRaises(ValueError):
                a.stage(lab,root)
            a.t.sy.write(root/"surprise",b"unused")
            with self.assertRaisesRegex(ValueError,"file roster"):
                a.stage(lab,root,True)
            (root/"surprise").unlink()
            (root/"jpeg.frames.npy").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"Changed artifact"):
                a.stage(lab,root,True)

    def test_protect_private_ledger(self):
        with TemporaryDirectory() as parent:
            root = Path(parent)
            (root/".git").mkdir()
            with self.assertRaises(ValueError):
                a.Store(root/"bad",False)
            (root/".git").rmdir()
            root.chmod(0o755)
            with self.assertRaises(ValueError):
                a.Store(root/"insecure",False)
            root.chmod(0o700)
            (root/"link").symlink_to(root)
            with self.assertRaises(ValueError):
                a.Store(root/"link"/"bad",False)


if __name__=="__main__":
    unittest.main()
