"""Invented in-memory images and temporary private files only."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

if sys.version_info >= (3, 11) and all(find_spec(m) for m in ("cv2", "numpy", "PIL")):
    import cv2
    import numpy as np
    import PIL
    if __package__:
        from . import hand_fit79 as h
    else:
        import hand_fit79 as h
else:
    h = None


def write(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return h.digest(data)


@unittest.skipUnless(h, "Requires the local image staging stack")
class Selection(unittest.TestCase):
    def test_gate_before_lookup(self):
        with patch.object(h.base, "local", side_effect=AssertionError("unexpected source lookup")):
            with self.assertRaises(ValueError):
                h._sources(Path("unused"), {"1_2":(40,{})})
            with patch.multiple(h, N=1, ALLOW=h.digest(h.packed(["1_2"]))):
                with self.assertRaises(ValueError):
                    h._sources(Path("unused"), {"1_2":(40,{})})

    def test_rank_filter_precedes_parsing(self):
        selected = h.packed(dict(folder_group=41, width=8, height=8, boxes=[[1,1,7,7]]))+b"\n"
        omitted = b'{"folder_group":40,"invalid":rejected if parsed}\n'
        with patch.multiple(h, N=1, GEOMETRY=h.digest(selected)), patch.object(h.old, "SHAPE",(2,2,768,128)):
            self.assertEqual(h._filter(omitted+selected), {1:selected})
            for changed in (b'{"folder_group":40,"folder_group":40}\n', b'{"folder_group":040}\n',
                            b'{"other":20}\n', b'{"folder_group":41}\n'):
                with self.assertRaises(ValueError):
                    h._filter(changed+selected)

    def test_slot_guard(self):
        wanted = {"1_1": (41,{2:("a"*64,512),3:("b"*64,512)})}
        raw = b"".join(b'{"image_sha256": "'+letter*64+b'", "ref": not-json\n'
                       for letter in (b"f",b"a",b"b"))
        row = dict(split="fit", strict=False, bucket=512, index=2, slot=5)

        def get(extra):
            index = b"unselected\n"+h.packed(dict(row,index=1,slot=3))+b"\n"+h.packed(dict(row,**extra))
            return h._links(raw,index,wanted)
        self.assertEqual(get({}), {"a"*64:3, "b"*64:5})
        for extra in (dict(index=3), dict(slot=3), dict(slot=True), dict(slot=-1), dict(slot=4395),
                      dict(bucket=768), dict(split="blind"), dict(strict=True), dict(foo=1)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                get(extra)

    def test_png_schema(self):
        plain = np.full((30,50),127,np.uint8)
        raw = cv2.imencode(".png",plain)[1].tobytes()
        h._png(raw,50,30)
        payload = b"tEXtKey\x00Extra"
        extra = struct.pack(">I",len(payload)-4)+payload+struct.pack(">I",zlib.crc32(payload))
        for bad in (raw[:-1],raw+b"\n",raw[:33]+extra+raw[33:],raw[:-1]+bytes([raw[-1]^1]),
                    cv2.imencode(".png",cv2.cvtColor(plain,cv2.COLOR_GRAY2BGR))[1].tobytes()):
            with self.assertRaises(ValueError):
                h._png(bad,50,30)
        with self.assertRaises(ValueError):
            h._png(raw,30,50)


@unittest.skipUnless(h, "Requires the local image staging stack")
class SyntheticStage(unittest.TestCase):
    """Build two selected pages around an omitted non-JSON ledger record."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = tuple(root/s for s in ("data","train","lines","old","out"))
        data, train, lines, self.prior, self.out = self.args
        for d in self.args[:-1]:
            d.mkdir(mode=0o700)
        rng = np.random.default_rng(79)
        pages, selected, source, slots, roster = {}, [], [], [], []
        self.mono, manifest, index = {}, b"", b""
        for group, keep, n in ((41,(1,3),3),(61,(1,),2)):
            name = str(group)+"_1"
            folder = data/str(group)
            folder.mkdir()
            (folder/"Lines").mkdir()
            img = rng.integers(256,size=(96,128,3),dtype=np.uint8)
            jpg = cv2.imencode(".jpg",img)[1]
            bgr = cv2.imdecode(jpg,cv2.IMREAD_COLOR)
            text = b"0 .5 .125 1 .25\n0 .5 .375 1 .25\n0 .5 .625 1 .25\n"
            ann = b"\n".join(text.splitlines()[:n])+b"\n"
            source.append([write(folder/(name+".jpg"),jpg.tobytes()),
                           write(folder/"Lines"/(name+".txt"),ann)])
            members, identifiers, positions = {}, [], []
            for j in keep:
                raw = cv2.imencode(".jpg",bgr[24*(j-1):24*j])[1].tobytes()
                token = write(train/f"{name}_{j}.jpg",raw)
                members[j] = (token,512)
                i = len(index.splitlines())
                manifest += b'{"image_sha256": "'+token.encode()+b'", "ref": opaque\n'
                index += h.packed(dict(index=i,bucket=512,slot=i,strict=False,split="fit"))+b"\n"
                identifiers.append([j,token,512,i])
                positions.append([j,512,i])
            roster.append([group,identifiers])
            slots.append([group,positions])
            pages[name] = group,members
            self.mono[group] = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            cue = h.old.features(self.mono[group]).tobytes()
            boxes = [[0,24*j,128,24*(j+1)] for j in range(n)]
            record = dict(width=128,height=96,folder_group=group,boxes=boxes)
            selected.append((h.digest(cue),cue,h.packed(record)+b"\n"))
        info = dict(training_sha256=write(train/"manifest.jsonl",manifest),
                    index_sha256=write(lines/"index.jsonl",index))
        pin47 = write(lines/"summary.json",h.packed(info))
        selected.sort()
        full = [selected[0],("",b"x"*h.STRIDE,b'{"folder_group":40,"ignored":unreadable}\n'),selected[1]]
        arr = h._header(3)+b"".join(f[1] for f in full)
        hashes = {"geometry.jsonl":write(self.prior/"geometry.jsonl", b"".join(f[2] for f in full)),
                  "cues.npy":write(self.prior/"cues.npy",arr)}
        pin74 = write(self.prior/"summary.json",h.packed(dict(files=hashes,script_sha256=h.SCRIPT74)))
        runtime = dict(python=sys.version.split()[0],pillow=PIL.__version__,numpy=np.__version__,cv2=cv2.__version__)
        self.enterContext(patch.multiple(h, GROUPS=(41,61), N=2, TOTALS={"inner":(1,3,2),"train":(1,2,1)},
                         FILES74=hashes, SUMMARY74=pin74, ALLOW=h.digest(h.packed(sorted(pages))),
                         ROSTER=h.digest(h.packed(roster)), SOURCE=h.digest(h.packed(source)),
                         SLOTS=h.digest(h.packed(slots)), GEOMETRY=h.digest(b"".join(f[2] for f in selected)),
                         CUES=h.digest(h._header(2)+b"".join(f[1] for f in selected))))
        pages["40_1"] = 40,{}
        self.enterContext(patch.multiple(h.old, STACK=runtime, SHAPE=(3,2,768,128)))
        self.enterContext(patch.object(h.base,"SUMMARY47",pin47))
        self.enterContext(patch.object(h.old,"_approved",return_value=pages))
        for method in ("_sources","verify"):
            self.enterContext(patch.object(h.old,method,side_effect=AssertionError("must not load all ranks")))

    def test_stage_and_replay(self):
        pin = h.stage(*self.args)
        cues, rows = h.verify(self.out,pin)
        self.assertEqual(cues.shape,(2,2,768,128))
        self.assertTrue(cues.flags.c_contiguous and cues.dtype==np.uint8)
        expected = {41:[[512,0],None,[512,1]],61:[[512,2],None]}
        for cue,r in zip(cues,rows,strict=True):
            self.assertEqual(r["links"],expected[r["folder_group"]])
            self.assertEqual(set(h.geometry(r)),h.FIELDS)
            mono = h.gray(self.out,r)
            np.testing.assert_array_equal(mono,self.mono[r["folder_group"]])
            np.testing.assert_array_equal(cue,h.old.features(mono))
        doc = json.loads((self.out/"summary.json").read_bytes())
        self.assertEqual(doc["counts"]["inner"]["interior"],1)
        self.assertEqual(doc["counts"]["train"]["trailing"],1)
        self.assertEqual(pin,h.stage(*self.args,replay=pin))
        with self.assertRaises(ValueError):
            h.stage(*self.args)
        write(self.args[1]/"41_1_3.jpg",b"changed")
        with self.assertRaises(ValueError):
            h.stage(*self.args,replay=pin)
        h.verify(self.out,pin)

    def test_every_source_pinned_before_decoding(self):
        write(self.args[0]/"61"/"Lines"/"61_1.txt",b"0 .5 .125 .95 .25\n")
        with patch.object(h.old, "_scan", side_effect=AssertionError("decoded before all pins passed")):
            with self.assertRaises(ValueError):
                h.stage(*self.args)
        self.assertFalse(self.out.exists())

    def test_reject_corruption_before_publication(self):
        with patch.object(h.old,"features",return_value=np.zeros((2,768,128),np.uint8)):
            with self.assertRaises(ValueError):
                h.stage(*self.args)
        self.assertFalse(self.out.exists())
        file = self.prior/"cues.npy"
        raw = bytearray(file.read_bytes())
        raw[len(h._header(3))+h.STRIDE] ^= 1  # corrupt an omitted cue, still bound as opaque bytes
        write(file,raw)
        with self.assertRaises(ValueError):
            h.stage(*self.args)
        self.assertFalse(self.out.exists())

    def test_stage_controls(self):
        pin = h.stage(*self.args)
        _, records = h.verify(self.out,pin)
        for value in ([512,False], [768,0], None):
            edited = deepcopy(records)
            next(r for r in edited if r["folder_group"]==41)["links"][0] = value
            with self.assertRaises(ValueError):
                h._inventory(edited)
        with self.assertRaises(ValueError):
            h.verify(self.out,"f"*64)
        page = self.out/"pages"/(records[0]["image_sha256"]+".png")
        page.chmod(0o644)
        with self.assertRaises(ValueError):
            h.verify(self.out,pin)
        write(page,b"changed")
        with self.assertRaises(ValueError):
            h.verify(self.out,pin)

    def test_avoid_source_reuse_and_links(self):
        _, train, _, _, _ = self.args
        with self.assertRaises(ValueError):
            h.stage(*self.args[:-1],train/"nested")
        alias = self.out.parent/"train-alias"
        alias.symlink_to(train, target_is_directory=True)
        with self.assertRaises(ValueError):
            h.stage(*self.args[:-1],alias)
        pin = h.stage(*self.args)
        alias = self.out.parent/"out-alias"
        alias.symlink_to(self.out, target_is_directory=True)
        with self.assertRaises(ValueError):
            h.verify(alias,pin)
        duplicate = self.out.parent/"copy"
        duplicate.hardlink_to(self.out/"geometry.jsonl")
        with self.assertRaises(ValueError):
            h.verify(self.out,pin)

    def test_unapproved_input_and_extra_page(self):
        with patch.object(h,"ALLOW","0"*64), patch.object(h,"_sources",side_effect=AssertionError):
            with self.assertRaises(ValueError):
                h.stage(*self.args)
        pin = h.stage(*self.args)
        write(self.out/"pages"/"extra",b"")
        with self.assertRaises(ValueError):
            h.verify(self.out,pin)


if __name__ == "__main__":
    unittest.main()
