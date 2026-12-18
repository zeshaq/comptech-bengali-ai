"""Invented positioned lines only. Run python3 -IB eval/test_reader_fields92_adapter.py."""
from base64 import b64decode
from copy import deepcopy
from hashlib import sha256
from itertools import count
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

if __package__:
    from . import reader_fields92_adapter as adapter
else:
    if sys.flags.isolated:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reader_fields92_adapter as adapter


READER = Path.home()/"comptech-document-reader"
GATEWAY = Path.home()/".codex/worktrees/reader-gateway/comptech-ai-gateway"
if not GATEWAY.is_dir():
    GATEWAY = Path.home()/"comptech-ai-gateway"
PRIVATE = "private-test-only-marker"
SERIAL = count(1)


def fixture(lab, turn=0):
    """Three artificial lines. Rectangles replace glyphs, so no visual reading is assumed."""
    rows = (("রসিদ", "নম্বর", "০০৬৮"), ("সর্বমোট", "618.25"), ("রসিদের", "তারিখ", "2031-04-29"))
    image = Image.new("L", (320,180), 255)
    layout = lab.engine.layout
    extents = []
    for i, row in enumerate(rows):
        left, top = 21, 19+58*i
        boxes = []
        for j,text in enumerate(row):
            right = left + 5*len(text)+7
            box = [left,top,right,top+18]
            image.paste(0,tuple(box))
            boxes.append(box)
            left = right + 12
        extents.append(boxes)
    original = image.rotate(turn,expand=True)
    copy,pixels = layout.prepare_with_pixels(*original.size,original.tobytes(),turn)
    copy.pop("image_base64")
    bands = layout.line_bands(*image.size,pixels)
    parts = []
    serial = next(SERIAL)
    for i,(row,boxes,(a,b)) in enumerate(zip(rows,extents,bands,strict=True)):
        raw = b64decode(layout.line_png(image.width,pixels,a,b),validate=True)
        key = sha256(raw).hexdigest()
        item = dict(id=key, img=key+".png", image_sha256=key, width=image.width, height=b-a)
        words = [dict(text=text,box=[x,y-a,u,v-a],score=.125)
                 for text,(x,y,u,v) in zip(row,boxes,strict=True)]
        gaps = [[p[2],q[0],1.] for p,q in zip(boxes,boxes[1:])]
        obs = dict(item, extent=[*words[0]["box"][:2],*words[-1]["box"][2:]], contrast=255,
                   gaps=gaps, words=words)
        adapter.local.measured(raw,item,obs)
        scores = dict(id=key,word_scores=[.77+.07*j for j in range(len(row))],line_score=.61+.02*i)
        parts.append(dict(item=item,obs=obs,scores=scores,top=a,copy=copy,
                          crop_version=f"{copy['copy_version']}-line-v1-{serial:032x}-{i}"))
    return copy,pixels,parts


class Local(unittest.TestCase):
    def test_template_fixed(self):
        value = adapter.template()
        self.assertEqual([(x["id"],x["kind"],len(x["labels"])) for x in value["fields"]],
                         [("receipt_number","id",4), ("grand_total","amount",4), ("issue_date","date",4)])
        self.assertEqual(value["tables"], [])
        value["fields"][0]["labels"].clear()
        self.assertEqual(len(adapter.template()["fields"][0]["labels"]), 4)
        with patch.object(adapter,"TARGET_SOURCE","0"*64), self.assertRaises(ValueError):
            adapter.template()

    def test_pin_required(self):
        with TemporaryDirectory() as root, patch.object(subprocess,"check_output",return_value=b"changed"):
            with self.assertRaises(ValueError):
                adapter.transport._export(READER,adapter.READER,adapter._READER_FILES,
                                          adapter.READER_SOURCES,Path(root))
            with self.assertRaises(ValueError):
                adapter.transport._export(GATEWAY,adapter.GATEWAY,adapter._GATEWAY_FILES,
                                          adapter.GATEWAY_SOURCES,Path(root))


class _RealParsers:
    @classmethod
    def setUpClass(cls):
        cls.lab = cls.enterClassContext(adapter.isolated(READER,GATEWAY))

    def setUp(self):
        self.addCleanup(self.lab.discard)

    def test_review_and_inverse(self):
        for turn in (0,90,180,270):
            copy,pixels,parts = fixture(self.lab,turn)
            with patch.object(self.lab,"_decode",wraps=self.lab._decode) as gateway:
                lines = [self.lab.place(**part) for part in parts]
            self.assertEqual(gateway.call_count, 3)
            for call,part in zip(gateway.call_args_list,parts,strict=True):
                raw, = call.args
                self.assertEqual(adapter.local.parse(raw).keys(), {"page","copy_version","lines"})
                self.assertEqual(raw, adapter.local.content(part["item"],part["obs"],part["scores"],
                                                            part["crop_version"]))
            before = deepcopy(lines)
            result = self.lab.review(copy,pixels,lines)
            self.assertEqual(lines,before)
            self.assertEqual(result.keys(), {"disabled","enabled"})
            self.assertEqual(result["disabled"]["extraction"], result["enabled"]["extraction"])
            self.assertNotIn("amount_checks",result["disabled"])
            self.assertEqual(result["enabled"]["amount_checks"]["method"], "printed-amount-v1")
            outcome, = result["enabled"]["amount_checks"]["items"]
            self.assertEqual((outcome["field_id"],outcome["status"]),("grand_total","inconclusive"))
            self.assertIn("amount_unconfirmed", [x["code"] for x in result["enabled"]["issues"]])
            fields = result["enabled"]["extraction"]["fields"]
            self.assertEqual([f["status"] for f in fields], ["observed"]*3)
            for i,field in enumerate(fields):
                self.assertEqual(len(field["words"]),1)
                elements = field["anchors"] + field["words"]
                self.assertEqual(len(elements),len(lines[i]["words"]))
                for j,word in enumerate(elements):
                    actual = lines[i]["words"][j]
                    self.assertEqual((word["line_index"],word["word_index"]),(i,j))
                    self.assertEqual(word["line_confidence"], parts[i]["scores"]["line_score"])
                    self.assertEqual(word["confidence"],parts[i]["scores"]["word_scores"][j])
                    self.assertEqual(word["box"],actual["box"])
                    self.assertEqual(word["text"],actual["text"])
                    self.assertEqual(actual["original_box"]["bounds"],
                                     adapter.local.inverse(word["box"]["bounds"],copy,None))
            with self.assertRaises(ValueError):
                self.lab.review(copy,pixels,lines)
            self.lab.discard()

    def test_missing_role_is_not_an_inferred_field(self):
        copy,pixels,parts = fixture(self.lab)
        parts[1]["obs"]["words"][0]["text"] = "প্রতিষ্ঠান"
        lines = [self.lab.place(**part) for part in parts]
        result = self.lab.review(copy,pixels,lines)
        for report in result.values():
            value = report["extraction"]["fields"][1]
            self.assertEqual((value["status"],value["words"],value["anchors"]),("missing",[],[]))
            self.assertIn("missing_label",value["issues"])
        self.assertEqual(result["enabled"]["amount_checks"]["items"], [])

    def test_stale_version(self):
        for pattern in ("changed nonce","wrong index"):
            copy,pixels,parts = fixture(self.lab)
            prefix = copy["copy_version"]+"-line-v1-"
            stale = parts[1]["crop_version"]
            parts[1]["crop_version"] = (prefix+"a"*32+"-1" if pattern == "changed nonce" else stale[:-1]+"9")
            lines = [self.lab.place(**part) for part in parts]
            with self.assertRaises(ValueError):
                self.lab.review(copy,pixels,lines)
            self.lab.discard()

    def test_blind_binding(self):
        for fault in ("pixel","order","dropped","reordered","copy","duplicate","confidence","original","type"):
            copy,pixels,parts = fixture(self.lab,90)
            lines = [self.lab.place(**part) for part in (parts[::-1] if fault == "order" else parts)]
            word = lines[0]["words"][0]
            if fault == "pixel":
                n = 23*copy["width"]+24
                pixels = pixels[:n]+bytes([1])+pixels[n+1:]
            if fault == "copy":
                copy["copy_version"] += "-different"
            if fault == "dropped":
                lines.pop()
            if fault == "duplicate":
                lines[2] = lines[0]
            if fault == "reordered":
                lines.reverse()
            if fault == "confidence":
                word["confidence"] += .001
            if fault == "original":
                word["original_box"]["bounds"][1] += 1
            if fault == "type":
                word["box"]["bounds"][0] = float(word["box"]["bounds"][0])
            with patch.object(self.lab,"_review_page",side_effect=AssertionError) as review:
                with self.assertRaises(ValueError):
                    self.lab.review(copy,pixels,lines)
                review.assert_not_called()
            self.lab.discard()

    def test_reject_later_crop(self):
        copy,pixels,parts = fixture(self.lab)
        lines = [self.lab.place(**part) for part in parts[:2]]
        parts[2]["obs"]["words"][0]["text"] = ""
        with self.assertRaisesRegex(adapter.local.Rejected,"empty_word"):
            self.lab.place(**parts[2])
        with self.assertRaises(ValueError):
            self.lab.review(copy,pixels,lines)
        self.lab.discard()
        with self.assertRaises(ValueError):
            self.lab.place(**parts[0])

    def test_parser_failure_and_private_error(self):
        _,_,parts = fixture(self.lab)
        with patch.object(self.lab,"_decode",return_value=None), self.assertRaisesRegex(
                adapter.local.Rejected,"gateway_json"):
            self.lab.place(**parts[0])
        with patch.object(self.lab,"_decode",side_effect=KeyError(PRIVATE)), self.assertRaises(ValueError) as err:
            self.lab.place(**parts[1])
        self.assertNotIn(PRIVATE,str(err.exception))
        with patch.object(self.lab,"_decode",return_value={"extra":None}), self.assertRaises(ValueError):
            self.lab.place(**parts[2])
        self.assertNotIn(PRIVATE,repr(self.lab))
        with self.assertRaises(PermissionError):
            sys.audit("socket.synthetic_guard_check")

    def test_extracted_drift(self):
        for bad in ("line_confidence","confidence","line_index","word_index","text","box"):
            copy,pixels,parts = fixture(self.lab)
            lines = [self.lab.place(**part) for part in parts]
            original = self.lab._review_page
            def modified(*args, **kw):
                result = original(*args,**kw)
                item = result["extraction"]["fields"][0]["anchors"][0]
                item[bad] = PRIVATE
                return result
            with patch.object(self.lab,"_review_page",side_effect=modified), self.assertRaises(ValueError) as err:
                self.lab.review(copy,pixels,lines)
            self.assertNotIn(PRIVATE,str(err.exception))
            self.lab.discard()


if __name__ == "__main__" and sys.flags.isolated and sys.dont_write_bytecode:
    class Pinned(_RealParsers,unittest.TestCase):
        pass

    class Boundaries(unittest.TestCase):
        def test_import_cleanup(self):
            before = list(sys.path)
            with adapter.isolated(READER,GATEWAY) as instance:
                prefix = instance.engine.__package__
                self.assertTrue(prefix.startswith("_fields92_"))
                self.assertIn(prefix+"_json",sys.modules)
            self.assertFalse(any(name.startswith(prefix) for name in sys.modules))
            self.assertEqual(sys.path,before)
            self.assertIsNone(instance.engine)
            with self.assertRaises(ValueError):
                instance.review({}, b"", [])

    unittest.main()
else:
    @unittest.skipUnless(READER.is_dir() and GATEWAY.is_dir(),"Requires pinned local Git clones")
    class Replay(unittest.TestCase):
        def test_isolated(self):
            p = subprocess.run([sys.executable,"-IB",Path(__file__).resolve()],
                               env={"HOME":str(Path.home()),"PATH":os.defpath}, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
            self.assertEqual(p.returncode,0)
            self.assertEqual(p.stdout,b"")
            self.assertNotIn(PRIVATE.encode(),p.stderr)

    if __name__ == "__main__":
        unittest.main()
