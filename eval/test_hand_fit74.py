"""Synthetic fixtures only. No repository data or detection required."""
from collections import Counter
from contextlib import ExitStack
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
        from . import hand_fit74 as h
    else:
        import hand_fit74 as h
else:
    h = None


@unittest.skipUnless(h, "Requires the image staging stack")
class DetectorStage(unittest.TestCase):
    def test_channels(self):
        for value in (0, 126, 255):
            cue = h.features(np.full((128, 83), value, dtype=np.uint8))
            self.assertEqual(cue.shape, (2, 768, 128))
            self.assertTrue(np.all(cue[0] == 255-value) and not cue[1].any())
        rng = np.random.default_rng(7400)
        for shape in ((160, 60), (768, 128), (800, 440)):
            image = rng.integers(0, 256, shape, np.uint8)[:, ::-1]
            saved = image.copy()
            cue = h.features(image)
            self.assertEqual(cue.dtype, np.uint8)
            self.assertTrue(cue.flags.c_contiguous)
            self.assertFalse(cv2.ocl.useOpenCL())
            self.assertEqual(cv2.getNumThreads(), 1)
            blur = cv2.GaussianBlur(saved, (0, 0), max(1., min(shape)*.012),
                                    borderType=cv2.BORDER_REFLECT_101)
            diff = (2*(blur.astype(np.int16)-saved)).clip(0, 255).astype(np.uint8)
            for plane, target in zip(cue, [255-saved, diff], strict=True):
                np.testing.assert_array_equal(plane, cv2.resize(target, (128, 768), interpolation=cv2.INTER_AREA))
            np.testing.assert_array_equal(image, saved)
        for invalid in (None, np.zeros((4, 5)), np.zeros((2, 3, 4), np.uint8), np.zeros((0, 2), np.uint8)):
            with self.assertRaises(ValueError):
                h.features(invalid)

    def test_fit_only_opaque_suffix_slot_and_split(self):
        tags = sorted(["bn_890012", "bn_890011", "bn_890010"],
                      key=lambda w: h.digest(("bn-hand-lines-v1/"+w).encode()))
        raw, slots = [], []
        for k, (who, number) in enumerate(((2, 3), (1, 1), (0, 1), (2, 1))):
            name = tags[who]+"_1_"+str(number)
            data = dict(id=name, writer=tags[who], img=name[3:]+".jpg", image_sha256=h.digest(name.encode()))
            # The label suffix is intentionally unparsable.
            raw.append(json.dumps(data)[:-1].encode()+b', "ref": <not JSON>}')
            slots.append(dict(index=k, split="blind" if not who else "fit", strict=False, bucket=512, slot=k))

        def select(reserved=(), shifted=None):
            idx = b"\n".join(h.packed(x) for x in slots)
            return h._selection(b"\n".join(raw), idx, set(reserved), shifted or {}, excluded=1)

        chosen, split, _ = select()
        first, second = [s[3:]+"_1" for s in tags[1:]]
        self.assertEqual(set(chosen), {first, second})
        self.assertEqual([chosen[k][0] for k in (first, second)], [0, 1])
        self.assertEqual(set(chosen[second][1]), {1, 3})
        self.assertEqual(split["fit"], [0, 1, 3])
        for kwargs in (dict(reserved=[second]), dict(shifted={second:"x"}), dict(shifted={"x":first})):
            with self.assertRaises(ValueError):
                select(**kwargs)
        slots[2]["split"] = "fit"
        with self.assertRaises(ValueError):
            select()
        slots[2]["split"] = "blind"
        slots[3]["slot"] = 0
        with self.assertRaises(ValueError):
            select()

    def test_allowlist_before_loading(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {"81029_1": None}
            with patch.object(h, "read", side_effect=AssertionError("read before restriction")):
                with self.assertRaises(ValueError):
                    h._sources(root, rows)
            folder = root/"81029"
            (folder/"Lines").mkdir(parents=True)
            image, boxes = folder/"81029_1.jpg", folder/"Lines/81029_1.txt"
            image.write_bytes(b"synthetic")
            boxes.write_bytes(b"synthetic annotation")
            pins = [h.digest(f.read_bytes()) for f in (image, boxes)]
            with patch.object(h, "ALLOW", h.digest(h.packed(sorted(rows)))), \
                 patch.object(h, "SOURCE", h.digest(h.packed([pins]))), \
                 patch.object(Path, "iterdir", side_effect=AssertionError("enumerated sources")):
                self.assertEqual(h._sources(root, rows), [("81029_1", image, boxes, pins)])
                second = image.with_suffix(".JPG")
                second.symlink_to(image)
                with self.assertRaises(ValueError):
                    h._sources(root, rows)
                second.unlink()
                second.touch()
                with self.assertRaises(ValueError):
                    h._sources(root, rows)
                second.unlink()
                boxes.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    h._sources(root, rows)

    def test_annotation_order_and_bounds(self):
        c = Counter()
        raw = b"0 .75 .75 .5 .25\n\n3 .7500005 .25 .5 .25\n"
        boxes = h._boxes(raw, 100, 80, c)
        self.assertEqual(boxes, [[50, 50, 100, 70], [50, 10, 100, 30]])
        self.assertEqual(c["normalized_overrun"], 1)
        for bad in (b"", b"0 nan .3 .1 .1", b"1 .5 .5 .01 0", b"1 .9 .5 .5 .1", raw*2):
            with self.assertRaises(ValueError):
                h._boxes(bad, 100, 80, Counter())

    def test_exif_and_gaps(self):
        for flag in (0, 1, 6):
            buf, exif = BytesIO(), Image.Exif()
            exif[274] = flag
            Image.new("RGB", (192, 96), (110, 70, 50)).save(buf, "JPEG", exif=exif)
            c = Counter()
            if flag == 6:
                with self.assertRaises(ValueError):
                    h._scan(buf.getvalue(), c)
                continue
            image = h._scan(buf.getvalue(), c)
            self.assertEqual(c["orientation_zero"], int(flag == 0))
            if flag == 0:
                with patch.object(cv2, "imdecode", side_effect=[image, image+1]):
                    with self.assertRaises(ValueError):
                        h._scan(buf.getvalue(), c)
        rect = [[1, i*20, 151, i*20+20] for i in range(4)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            members = {}
            for j in (1, 3):
                data = cv2.imencode(".jpg", image[(j-1)*20:j*20, 1:151])[1].tobytes()
                dest = root/f"synthetic_{j}.jpg"
                dest.write_bytes(data)
                dest.chmod(0o600)
                members[j] = (h.digest(data), 512)
            c = Counter()
            h._replay("synthetic", root, image, rect, members, c)
            self.assertEqual(c, Counter(jpeg_replayed=2, interior=1, trailing=1, gaps=1))
            with self.assertRaises(ValueError):
                h._replay("synthetic", root, image, rect[:2], members, c)
            with self.assertRaises(ValueError):
                h._replay("synthetic", root, image+20, rect, members, c)
            with self.assertRaises(ValueError):
                h._replay("synthetic", root, image, rect, {3: (h.digest(data), 768)}, c)

    def test_end_to_end_synthetic(self):
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            root = Path(tmp)
            out, train = root/"out", root/"train"
            train.mkdir(mode=0o700)
            sources, pages, wanted = [], {}, {}
            for i in range(2):
                name = "stub"+str(i)
                jpg = cv2.imencode(".jpg", np.full((64, 128, 3), i*12, np.uint8))[1].tobytes()
                labels = b"1 .5 .5 1 1\n"
                path, ann = root/(name+".jpg"), root/(name+".txt")
                path.write_bytes(jpg)
                ann.write_bytes(labels)
                peak = (train/f"{name}_1.jpg")
                peak.write_bytes(jpg)
                peak.chmod(0o600)
                sources.append((name, path, ann, [h.digest(jpg), h.digest(labels)]))
                pages[name] = (i, {1: (h.digest(jpg), 512)})
                wanted[i] = 255-i*12
            for target, value in (("_approved", lambda *_: pages), ("_sources", lambda *_: sources),
                                  ("SHAPE", (2, 2, 768, 128)), ("_check_counts", lambda c: None),
                                  ("STACK", dict(python=h.sys.version.split()[0], numpy=np.__version__,
                                                 cv2=cv2.__version__, pillow=h.PIL.__version__))):
                ctx.enter_context(patch.object(h, target, value))
            ctx.enter_context(patch.object(h, "GROUPS", 2))
            args = root/"scans", train, root/"index", out
            pin = h.stage(*args)
            cues, records = h.verify(out, pin)
            self.assertEqual(h.stage(*args, replay=pin), pin)
            for cue, record in zip(cues, records, strict=True):
                self.assertEqual(set(record), {"folder_group", "boxes", "width", "height"})
                self.assertTrue(np.all(cue[0] == wanted[record["folder_group"]]))
            self.assertLess(h.digest(cues[0].tobytes()), h.digest(cues[1].tobytes()))
            with self.assertRaises(ValueError):
                h.stage(*args)
            with self.assertRaises(ValueError):
                h.verify(out, "0"*64)
            for f in out.iterdir():
                data = f.read_bytes()
                f.write_bytes(data+b"extra")
                with self.assertRaises(ValueError):
                    h.verify(out, pin)
                f.write_bytes(data)
            (out/"unexpected").touch()
            with self.assertRaises(ValueError):
                h.verify(out, pin)
            (out/"unexpected").unlink()
            (out/"geometry.jsonl").chmod(0o644)
            with self.assertRaises(ValueError):
                h.verify(out, pin)

    def test_projection_counts_remain_original_order(self):
        # Two valid lines reverse their vertical centers. They remain in
        # annotation order, and share a slot only at the coarser stride.
        one = dict(width=128, height=768, folder_group=0,
                   boxes=[[8, 11, 112, 13], [8, 10, 112, 12]])
        with patch.object(h, "SHAPE", (1, 2, 768, 128)), patch.object(h, "GROUPS", 1):
            counts = h._inventory([one])
            self.assertEqual(counts["center_inversions"], 1)
            self.assertEqual(counts["center_reversed_pages"], 1)
            self.assertEqual((counts["collisions_1"], counts["collisions_8"]), (0, 1))
            self.assertEqual(one["boxes"][0][1], 11)
            for altered in (dict(id="extra"), dict(folder_group=1), dict(folder_group=False),
                            dict(boxes=[[1, 1, 1, 1]]), dict(boxes=[[1, 1, 129, 12]]),
                            dict(boxes=[[0, 0, 1., 1]]), dict(boxes=[]), dict(height=0)):
                with self.assertRaises(ValueError):
                    h._inventory([dict(one, **altered)])

    def test_unsafe_destination_before_build(self):
        with TemporaryDirectory() as tmp, patch.object(h, "_build", side_effect=AssertionError("opened input")):
            root = Path(tmp)
            data, train, prior = root/"scans", root/"train", root/"pilot"
            path = root/"features"
            path.symlink_to(root/"missing")
            with self.assertRaises(ValueError):
                h.stage(data, train, prior, path)
            path.unlink()
            with self.assertRaises(ValueError):
                h.stage(data, train, prior, train)
            root.chmod(0o755)
            with self.assertRaises(ValueError):
                h.stage(data, train, prior, path)
            root.chmod(0o700)
            (root/".git").mkdir()
            with self.assertRaises(ValueError):
                h.stage(data, train, prior, path)
