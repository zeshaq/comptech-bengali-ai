"""Synthetic images and intentionally unreadable reference bytes. No corpus needed."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import bong_inputs76 as trial
else:
    import bong_inputs76 as trial


def jpeg(h, w, orientation=1):
    y, x = np.indices((h,w))
    image = Image.fromarray(np.stack([x*5, y*7, (x+y)*11], axis=2).astype(np.uint8))
    tags = Image.Exif()
    tags[274] = orientation
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=91, exif=tags)
    return stream.getvalue()


def sha(raw):
    return sha256(raw).hexdigest()


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source, self.dest = self.root/"source", self.root/"out"
        images, labels = self.source/"Images", self.source/"Annotations"
        images.mkdir(parents=True)
        labels.mkdir()
        self.meta = self.source/"Bongabdo_Metadata.csv"
        self.meta.write_bytes(b"\xff\x00")
        # A prefix makes lexicographic order on names with extensions differ.
        self.scans = [images/"a.jpg", images/"a!.jpg"]
        self.refs = [labels/"a.txt", labels/"a!.txt"]
        for i, (p,q) in enumerate(zip(self.scans,self.refs,strict=True)):
            p.write_bytes(jpeg(49+i, 115-i))
            q.write_bytes(b"\xfe\x00"+bytes([i]))
        self.pins()

    def pins(self):
        hashes = {p.name: sha(p.read_bytes()) for p in [self.meta,*self.scans,*self.refs]}
        order = json.dumps([hashes[p.name] for p in self.scans], separators=(",",":")).encode()
        patcher = patch.multiple(trial, SOURCE=self.source, COUNT=2, ORDER=sha(order),
                                 CORPUS=sha(json.dumps(hashes,sort_keys=True).encode()))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_original_order_channels_and_exact_replay(self):
        self.assertNotEqual(self.scans, sorted(self.scans))
        bgr = list(trial.pages(self.source))
        gray = list(trial.pages(self.source,gray=True))
        pin = trial.stage(self.source,self.dest)
        cues, records = trial.verify(self.dest,pin)
        self.assertEqual(trial.stage(self.source,self.dest,replay=pin), pin)
        self.assertEqual(cues.shape, (2,2,768,128))
        self.assertEqual(cues.dtype, np.uint8)
        self.assertTrue(cues.flags.c_contiguous)
        for i,path in enumerate(self.scans):
            original = cv2.imread(str(path), cv2.IMREAD_COLOR)
            plane = cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
            self.assertEqual((bgr[i][0],gray[i][0]), (i,i))
            np.testing.assert_array_equal(original,bgr[i][1])
            np.testing.assert_array_equal(plane,gray[i][1])
            h,w = plane.shape
            self.assertEqual(records[i], {"index":i,"width":w,"height":h})
            blur = cv2.GaussianBlur(plane,(0,0),max(1.0,.012*min(w,h)),borderType=cv2.BORDER_REFLECT_101)
            contrast = np.clip(2*(blur.astype(int)-plane),0,255).astype(np.uint8)
            for channel,full in enumerate([255-plane,contrast]):
                np.testing.assert_array_equal(cues[i,channel],
                                              cv2.resize(full,(128,768), interpolation=cv2.INTER_AREA))
        names = {"summary.json","manifest.jsonl","cues.npy"}
        self.assertEqual({x.name for x in self.dest.iterdir()}, names)
        self.assertEqual(self.dest.stat().st_mode & 0o777,0o700)
        for file in self.dest.iterdir():
            self.assertEqual(file.stat().st_mode & 0o777,0o600)
            raw = file.read_bytes()
            for member in [self.meta,*self.scans,*self.refs]:
                self.assertNotIn(member.name.encode(),raw)
        with self.assertRaises(ValueError):
            trial.stage(self.source,self.dest)

    def test_all_assets_checked_before_first_decode(self):
        with patch.object(trial.fit, "_scan", side_effect=AssertionError("Premature decode")):
            for member in [self.meta,self.refs[-1],self.scans[-1]]:
                raw = member.read_bytes()
                member.write_bytes(raw+b"x")
                with self.assertRaises(ValueError):
                    next(trial.pages(self.source))
                member.write_bytes(raw)
            with patch.object(trial,"ORDER","0"*64), self.assertRaises(ValueError):
                next(trial.pages(self.source))
            with self.assertRaises(ValueError):
                next(trial.pages(self.root))
        self.assertFalse(self.dest.exists())

    def test_recheck_scan_bytes_on_access(self):
        stream = trial.pages(self.source)
        self.assertEqual(next(stream)[0],0)
        self.scans[1].write_bytes(jpeg(80,50))
        with self.assertRaises(ValueError):
            next(stream)

    def test_exif_rotation_rejected_even_with_matching_pins(self):
        self.scans[0].write_bytes(jpeg(80,50,orientation=6))
        self.pins()
        with self.assertRaises(ValueError):
            trial.stage(self.source,self.dest)
        self.assertFalse(self.dest.exists())

    def test_reject_links_and_source_side_outputs(self):
        with self.assertRaises(ValueError):
            trial.stage(self.source,self.source/"output")
        original = self.root/"different"
        self.scans[0].rename(original)
        self.scans[0].symlink_to(original)
        with self.assertRaises(ValueError):
            next(trial.pages(self.source))

    def test_sealed_stage_is_independent_and_replay_checks_originals(self):
        pin = trial.stage(self.source,self.dest)
        self.refs[0].write_bytes(b"changed")
        trial.verify(self.dest,pin)
        with self.assertRaises(ValueError):
            trial.stage(self.source,self.dest,replay=pin)
        with self.assertRaises(ValueError):
            trial.verify(self.dest,"0"*64)
        file = self.dest/"manifest.jsonl"
        raw = file.read_bytes()
        file.write_bytes(raw+b" ")
        with self.assertRaises(ValueError):
            trial.verify(self.dest,pin)
        file.write_bytes(raw)
        file.chmod(0o640)
        with self.assertRaises(ValueError):
            trial.verify(self.dest,pin)
        file.chmod(0o600)
        (self.dest/"extraneous").touch(mode=0o600)
        with self.assertRaises(ValueError):
            trial.verify(self.dest,pin)

    def test_manifest_has_only_exact_indices_and_integer_dimensions(self):
        rows = [dict(index=i,width=33,height=11) for i in range(2)]
        for edit in (dict(index=False), dict(index=1), dict(width=0), dict(height=1.5), dict(other=0)):
            with self.assertRaises(ValueError):
                trial._manifest([dict(rows[0],**edit), rows[1]])
        with self.assertRaises(ValueError):
            trial._manifest(rows[::-1])

    def test_npy_trailing_bytes_rejected_even_if_rehashed(self):
        trial.stage(self.source,self.dest)
        files = {k:(self.dest/k).read_bytes() for k in ("cues.npy","manifest.jsonl")}
        files["cues.npy"] += b"x"
        (self.dest/"cues.npy").write_bytes(files["cues.npy"])
        summary = trial._summary(files)
        (self.dest/"summary.json").write_bytes(summary)
        with self.assertRaises(ValueError):
            trial.verify(self.dest,sha(summary))


if __name__ == "__main__":
    unittest.main()
