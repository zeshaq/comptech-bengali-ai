"""Invented local fixtures only. No handwriting archives or detector needed."""
from collections import Counter
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if all(find_spec(m) for m in ("numpy", "PIL", "cv2")):
    import cv2
    import numpy as np
    from PIL import Image
    if __package__:
        from . import hand_page67 as h
    else:
        import hand_page67 as h
else:
    h = None


@unittest.skipUnless(h, "Requires the image staging stack")
class PageTests(unittest.TestCase):
    def inventory(self):
        # Synthetic row order disagrees with bucket order.
        tags = sorted(["bn_99991", "bn_99992"], key=lambda w: h.digest(("bn-hand-lines-v1/"+w).encode()))
        names = [tags[0]+"_1", tags[1]+"_1", tags[0]+"_1"]
        rows, keys = [], []
        for i, name in enumerate(names):
            ident = name+"_"+str(1+(i == 2))
            rows.append(dict(id=ident, img=ident[3:]+".jpg", image_sha256=h.digest(ident.encode()),
                             writer=name.rsplit("_", 1)[0], ref="unused synthetic text"))
            keys.append(dict(index=i, split="fit" if i == 1 else "blind", bucket=768 if i == 0 else 512,
                             slot=0, strict=i == 2))
        return rows, keys, names[0][3:]

    def select(self, rows, index, reserved=(), shifted=None):
        def stream(items):
            return b"".join(json.dumps(x).encode()+b"\n" for x in items)
        return h.selection(stream(rows), stream(index), set(reserved), shifted or {}, groups=1)

    def test_slot_order_and_privacy(self):
        rows, index, name = self.inventory()
        pages, split, slots = self.select(rows, index)
        self.assertEqual(split, dict(blind=[0, 2], fit=[1], strict=[2]))
        self.assertEqual(slots, [(512, 0), (768, 0)])
        self.assertEqual([pages[name][k]["index"] for k in (1, 2)], [1, 0])
        self.assertTrue(pages[name][2]["strict"])
        self.assertNotIn("ref", pages[name][1])
        self.assertNotIn("unused", str(pages))

    def test_rejected_sources_and_slots(self):
        rows, index, name = self.inventory()
        for kwargs in (dict(reserved=[name]), dict(shifted={name:"x"}), dict(shifted={"x":name})):
            with self.assertRaises(ValueError):
                self.select(rows, index, **kwargs)
        for field, value in (("img", "../bad.jpg"), ("writer", "bn_0"),
                             ("image_sha256", rows[2]["image_sha256"])):
            with self.assertRaises(ValueError):
                self.select([dict(rows[0], **{field:value}), *rows[1:]], index)
        for field, value in (("split", "fit"), ("index", 2), ("bucket", 512), ("strict", 0)):
            with self.assertRaises(ValueError):
                self.select(rows, [dict(index[0], **{field:value}), *index[1:]])
        with self.assertRaises(ValueError):
            self.select(rows, index[:-1])

    def test_source_barrier(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["99991_1"]
            with patch.object(h, "read", side_effect=AssertionError("Opened excluded source")):
                with self.assertRaises(ValueError):
                    h.sources(root, dict.fromkeys(names))
            sub = root/"99991"
            sub.mkdir()
            (sub/"Lines").mkdir()
            chosen = sub/"99991_1.jpg"
            label = sub/"Lines/99991_1.txt"
            chosen.write_bytes(b"in scope")
            label.write_bytes(b"synthetic")
            pin = h.digest(h.packed([[h.digest(p.read_bytes()) for p in (chosen, label)]]))
            with patch.object(h, "ALLOW", h.digest(h.packed(names))), patch.object(h, "SOURCE", pin):
                with patch.object(Path, "iterdir", side_effect=AssertionError("Enumerated source directory")):
                    self.assertEqual(h.sources(root, dict.fromkeys(names)), [(b"in scope", b"synthetic", None)])
                other = chosen.with_suffix(".JPG")
                other.write_bytes(b"duplicate")
                with self.assertRaises(ValueError):
                    h.sources(root, dict.fromkeys(names))
                other.unlink()
                other.symlink_to(chosen)
                with self.assertRaises(ValueError):
                    h.sources(root, dict.fromkeys(names))
                other.unlink()
                label.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    h.sources(root, dict.fromkeys(names))

    def test_projection_and_reading_order(self):
        # Truncation before bounds checking. Top edges reverse, centers still ascend.
        raw = b"0 0.7500005 0.30 0.5 0.10\n\n1 0.5 0.40 0.25 0.50\n"
        self.assertEqual(h.annotations(raw, 100, 100), [[50, 25, 100, 35], [37, 15, 62, 65]])
        for bad in (b"", b"0 nan .2 .1 .1", b"0 1.0 .5 .5 .5", b"0 .5 .5 .0001 0",
                    b"1 .2 .2 .2 .2\n0 .2 .2 .2 .2", b"0 .2 .3 .2 .2\n0 .2 .1 .2 .2"):
            with self.assertRaises(ValueError):
                h.annotations(bad, 100, 100)

    def test_padded_width_and_orientation(self):
        for natural, width in ((496, 512), (497, 768), (752, 768), (753, 1024)):
            raster = h.raster(Image.new("L", (natural, 48), 0))
            self.assertEqual(raster.shape, (48, width))
            self.assertTrue(np.all(raster[:, :8] == 255))
            self.assertTrue(np.all(raster[:, 8:8+natural] == 0))
            self.assertTrue(np.all(raster[:, 8+natural:] == 255))
        with self.assertRaises(ValueError):
            h.raster(Image.new("L", (1009, 48), 0))
        raw = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (64, 32)).save(raw, "JPEG", exif=exif)
        with self.assertRaises(ValueError):
            h.jpeg(raw.getvalue())

    def test_exact_pixels_omit_unlabeled_and_reject_modified_crops(self):
        bgr = np.zeros((96, 256, 3), np.uint8)
        bgr[:, :, 0] = np.arange(256, dtype=np.uint8)
        bgr[:, :, 1] = 210
        raw = cv2.imencode(".jpg", bgr)[1].tobytes()
        src = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        crop = cv2.imencode(".jpg", src[:48])[1].tobytes()
        labels = b"1 .5 .25 1 .5\n1 .5 .75 1 .5\n"
        expected = np.full((1, 48, 512), 255, np.uint8)
        expected[0, :, 8:264] = np.asarray(Image.open(BytesIO(crop)).convert("L"))
        arrays = {512: expected}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            name = "generated.jpg"
            path = folder/name
            path.write_bytes(crop)
            path.chmod(0o600)
            row = dict(index=3, group=0, strict=True, img=name, image_sha256=h.digest(crop), bucket=512, slot=0)
            counts = Counter()
            blind, ref, png = h.render(raw, labels, {1:row}, folder, arrays, counts)
            self.assertEqual(set(blind), {"id", "img", "image_sha256", "width", "height"})
            self.assertEqual(blind["id"], h.digest(png))
            self.assertFalse(ref["complete"])
            self.assertEqual(ref["lines"][0]["quad"], [[0, 0], [256, 0], [256, 48], [0, 48]])
            self.assertEqual(ref["lines"][0]["index"], 3)
            self.assertEqual(set(ref["lines"][1]), {"ordinal", "box", "quad"})
            self.assertNotIn(name, str(ref))
            self.assertEqual(counts["jpeg_replayed"], 1)
            np.testing.assert_array_equal(np.asarray(Image.open(BytesIO(png))), cv2.cvtColor(src, cv2.COLOR_BGR2GRAY))
            with self.assertRaises(ValueError):
                h.render(raw, labels, {2:row}, folder, arrays, counts)
            expected[0, 2, 3] = 0
            with self.assertRaises(ValueError):
                h.render(raw, labels, {1:row}, folder, arrays, counts)
            path.write_bytes(crop+b"altered")
            row["image_sha256"] = h.digest(path.read_bytes())
            with self.assertRaises(ValueError):
                h.render(raw, labels, {1:row}, folder, arrays, counts)

    def stub(self):
        files, items, refs = {}, [], []
        for i in range(33):
            stream = BytesIO()
            Image.new("L", (4, 7), i).save(stream, format="PNG")
            key = h.digest(stream.getvalue())
            files["inputs/"+key+".png"] = stream.getvalue()
            refs.append(dict(id=key, width=4, height=7))
            items.append(dict(refs[-1], img=key+".png", image_sha256=key))
        files["inputs/manifest.jsonl"] = b"".join(h.packed(x)+b"\n" for x in items)
        files["refs.json"] = h.packed(refs)
        files["summary.json"] = h.packed(dict(version=h.VERSION, source_sha256=h.SOURCE,
            script_sha256=h.digest(Path(h.__file__).read_bytes()), refs_sha256=h.digest(files["refs.json"]),
            inputs_sha256=h.digest(files["inputs/manifest.jsonl"])))
        return files

    def test_stage_replay_and_tamper(self):
        files = self.stub()
        with TemporaryDirectory() as tmp, patch.object(h, "build", return_value=files):
            parent = Path(tmp)
            out = parent/"out"
            args = (parent/"data", parent/"train", parent/"pilot", out)
            pin = h.stage(*args)
            self.assertEqual(h.stage(*args, verify=pin), pin)
            self.assertEqual(len(h.verify(out, pin)), 33)
            with self.assertRaises(ValueError):
                h.stage(*args)
            for bad_pin in (None, True, "0"*64):
                with self.assertRaises(ValueError):
                    h.verify(out, bad_pin)
            for name in ("summary.json", "refs.json", "inputs/manifest.jsonl", next(iter(files))):
                path = out/name
                path.write_bytes(files[name]+b"x")
                with self.assertRaises(ValueError):
                    h.verify(out, pin)
                path.write_bytes(files[name])
            for bad in (out/"stray", out/"inputs/stray"):
                bad.write_bytes(b"")
                with self.assertRaises(ValueError):
                    h.verify(out, pin)
                bad.unlink()
            (out/"refs.json").chmod(0o644)
            with self.assertRaises(ValueError):
                h.verify(out, pin)

    def test_private_destination(self):
        with TemporaryDirectory() as tmp, patch.object(h, "build", side_effect=AssertionError("Build attempted")):
            parent = Path(tmp)
            args = (parent/"data", parent/"train", parent/"pilot", parent/"stage")
            parent.chmod(0o755)
            with self.assertRaises(ValueError):
                h.stage(*args)
            parent.chmod(0o700)
            (parent/".git").mkdir()
            with self.assertRaises(ValueError):
                h.stage(*args)
