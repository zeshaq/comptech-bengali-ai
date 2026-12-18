"""Synthetic CPU checks for blind padding, clipping, one shared reader and full-control replay."""
from contextlib import ExitStack
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if find_spec("torch") and find_spec("safetensors"):
    import field_padding as p
    from field_padding import np, Image, torch
else:
    p = None


@unittest.skipUnless(p, "Requires training runtime")
class Geometry(unittest.TestCase):
    def test_original_fit_and_no_signal(self):
        for size in ((1, 1), (32, 60), (259, 45), (641, 71), (13, 113)):
            raw = BytesIO()
            Image.new("L", size, 189).save(raw, "PNG")
            with Image.open(raw) as source:
                images, row = p.variants(source)
                original = p.read_hand.fit(source)
            self.assertEqual(row["reason"], "no_signal")
            self.assertEqual(row["weak_discarded"], 0)
            self.assertEqual(row["border"], 189)
            self.assertTrue(np.array_equal(original, images["full_white"]))
            self.assertTrue(np.array_equal(original, images["ink_white"]))
            for mode in ("full_border", "ink_border"):
                self.assertTrue((images[mode] == 189).all())

    def test_weak_ink_and_detached_point(self):
        arr = np.tile(np.linspace(109, 121, 331).astype(np.uint8), (99, 1))
        arr[42:51, 59:75] -= 15
        arr[38, 208] += 13
        images, info = p.variants(Image.fromarray(arr))
        self.assertEqual(info["reason"], "ink")
        self.assertEqual(info["box"], [59, 38, 209, 51])
        self.assertEqual(info["detected"], 145)
        rw, rh, x, y = info["layout"]
        self.assertLessEqual(rw*150, 264*331)
        self.assertLessEqual(rh*13, 32*99)
        self.assertGreater(info["cropped_pixels"], 0)
        self.assertEqual(info["discarded"], 0)
        self.assertNotEqual(images["full_white"].tobytes(), images["ink_white"].tobytes())
        self.assertEqual(images["ink_white"].shape, (48, 288))
        # Both padding treatments must preserve every interpolated source pixel, even paper.
        source = Image.fromarray(arr).resize((rw, rh), Image.Resampling.LANCZOS)
        expected = np.asarray(source.crop((max(-x, 0), max(-y, 0), min(288-x, rw), min(48-y, rh))))
        for mode in ("ink_white", "ink_border"):
            self.assertTrue(np.array_equal(expected, images[mode][max(y, 0):y+rh, max(x, 0):x+rw]))

    def test_trigger_and_clipping(self):
        arr = np.full((60, 400), 220, dtype=np.uint8)
        arr[7, 10] = 170
        self.assertEqual(p.variants(Image.fromarray(arr))[1]["reason"], "no_signal")
        arr[30:33, 50:56] = 175
        arr[7, 10] = 216  # only a weak candidate
        im = Image.fromarray(arr)
        _, row = p.variants(im)
        self.assertEqual((row["discarded"], row["weak_discarded"]), (0, 1))
        for proposed, reason in (((400, 60, -54, 0), "unsafe"), ((0, 1, 0, 0), "resize_failure")):
            with patch.object(p, "fit_size", return_value=proposed):
                imgs, row = p.variants(im)
                self.assertEqual(row["reason"], reason)
                self.assertTrue(np.array_equal(imgs["full_border"], imgs["ink_border"]))
        arr[0, 6] = 168
        imgs, row = p.variants(Image.fromarray(arr))
        self.assertEqual(row["reason"], "source_border")
        self.assertTrue(row["touches_border"])
        self.assertTrue(np.array_equal(imgs["full_white"], imgs["ink_white"]))

    def test_fractional_cut(self):
        m = np.zeros((3, 10), dtype=bool)
        m[1, 1] = True
        self.assertEqual(p.outside(m, (7, 3, -1, 0)), (1, 6))
        self.assertEqual(p.outside(m, (7, 3, 0, 0)), (0, 0))

    def test_exact_replay(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            raw = BytesIO()
            Image.new("L", (21, 85), 192).save(raw, "PNG")
            key = sha256(raw.getvalue()).hexdigest()
            item = dict(id=key, image_sha256=key, img=key+".png", width=21, height=85)
            (root/item["img"]).write_bytes(raw.getvalue())
            data = (json.dumps(item)+"\n").encode()
            (root/"manifest.jsonl").write_bytes(data)
            pin = sha256(data).hexdigest()
            _, original = p.read_hand.prepare(root, 1, pin, True)
            stack.enter_context(patch.object(p.old, "N", 1))
            stack.enter_context(patch.object(p.old, "BLIND", pin))
            stack.enter_context(patch.object(p, "FITTED", sha256(original).hexdigest()))
            ids, images, local = p.prepare(root)
            self.assertEqual(ids, [key])
            self.assertEqual(local[0]["id"], key)
            self.assertTrue(np.array_equal(images["full_white"], original))
            with patch.object(p, "FITTED", "0"*64), self.assertRaises(ValueError):
                p.prepare(root)


@unittest.skipUnless(p, "Requires training runtime")
class Measurement(unittest.TestCase):
    def test_single_ctc_and_three_gates(self):
        calls = []

        def reader(x):
            calls.append(len(x))
            logits = torch.zeros(len(x), 72, 11)
            logits[:, :, 0] = 12
            logits[:, 5, 1] = 25
            return logits

        gates = {a: (lambda x, j=j: x[:, 0, 0, 0]*6-j) for j, a in enumerate(p.GATES)}
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.Tensor, "cuda", lambda x: x))
            for k in ("synchronize", "reset_peak_memory_stats"):
                stack.enter_context(patch.object(torch.cuda, k, lambda: None))
            images = np.full((129, 48, 288), 255, dtype=np.uint8)
            images[::2] = 0
            ids = list(map(str, range(129)))
            results, _, times = p.measure(reader, gates, ids, images)
            self.assertEqual(calls, [128, 128, 1])
            self.assertEqual(len(times), 2)
            for arm, gate in gates.items():
                old, _, _ = p.old.measure(reader, gate, ids, images)
                self.assertEqual(results[arm], old)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp)/"data.jsonl"
                    p.save(path, results[arm])
                    expected = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False)+"\n" for r in old)
                    self.assertEqual(path.read_bytes(), expected.encode())
