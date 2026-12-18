"""Exact preprocessing, schedule and end-to-end CPU tests on invented bands only."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import support91_data as data

sys.path.insert(0, str(data.PREPARE.parent))
import print_support91_prepare as prep

READY = all(find_spec(p) for p in ("torch", "safetensors"))
if READY:
    import torch
    import emit_support91 as emit
    import support91 as net
    import train_support91 as train


def word(a, b, text):
    return dict(box=[a, 1, b, 30], text=text)


class Geometry(unittest.TestCase):
    def test_range(self):
        raw = np.arange(256, dtype=np.uint8)[None, :]
        for level in (0, 1, 7, 8, 15, 16, 17, 99, 254, 255):
            x = np.tile(np.minimum(raw, level), (17, 3))
            reference = np.floor(.5 + (level-x.astype(float))*255/max(level, 16)).astype(np.uint8)
            resized = Image.fromarray(reference).resize((1024, 64), Image.Resampling.BILINEAR)
            np.testing.assert_array_equal(data.normalize(x), resized)

    def test_numeric_boxes(self):
        words = [word(0, 1, "০"), word(1, 2, "2"), word(5, 8, "ab৪"), word(10, 20, "Ⅶ"),
                 word(100, 132, "১.00"), word(1535, 1536, "9")]
        self.assertEqual(list(data.spans(words, 1536)), [(0, 0), (0, 0), (1, 2), (33, 43), (511, 511)])
        target, count = data.targets(words, 1536)
        self.assertEqual(count, 5)
        self.assertEqual(target.sum(axis=1).tolist(), [15, 4, 4])
        self.assertFalse(data.targets([word(1, 7, "½"), word(90, 92, "")], 100)[0].any())
        with self.assertRaises(ValueError):
            data.targets([word(5, 5, "২")], 100)

    def test_fractional_boundaries(self):
        for width in (4, 16, 512, 513, 1997, 2048):
            for i in range(width):
                bounds = list(data.spans([word(i, i+1, "x0")], width))
                self.assertEqual(bounds, [(math.floor(512*i/width), math.ceil(512*(i+1)/width)-1)])

    def test_receipt_restrictions(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"a"
            pin = data.write(path, {"n": 0})
            path.chmod(0o600)
            self.assertEqual(data.read(path, pin), {"n": 0})
            with self.assertRaises(ValueError):
                data.read(path, "a"*64)
            twin = path.with_name("twin")
            twin.hardlink_to(path)
            with self.assertRaises(ValueError):
                data.read(path, pin)


def anonymous(root, split):
    inputs = root/split/"inputs"
    inputs.parent.mkdir(mode=0o700)
    inputs.mkdir(mode=0o700)
    rows = []
    for x in range(4):
        test = np.full((101, 800), 233, dtype=np.uint8)
        test[20:84, 20:90+x] = 14
        path = inputs/"new.png"
        Image.fromarray(test).save(path)
        key = data.digest(path)
        path.rename(inputs/(key+".png"))
        rows.append(dict(id=key, img=key+".png", width=800, height=101, image_sha256=key))
    file = inputs/"manifest.jsonl"
    file.write_bytes(b"".join(data.encoded(r) for r in sorted(rows, key=lambda r: r["id"])))
    return inputs, data.digest(file)


@unittest.skipUnless(READY, "Requires torch and safetensors")
class Training(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"))
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        train.cpu.configure()

    def test_architecture(self):
        for seed, pin in zip(net.SEEDS, (
                "b58052c41258ae774f8b8bdad4127131b46d64fffca40c2af7391d38aab2ff90",
                "386d8b27942ad251a05e61d858a555425ffe68ea092dc21f844e8c17f60495cc"), strict=True):
            model = train.initial(seed)
            self.assertEqual(train.state(model), pin)
            self.assertEqual(len(model.state_dict()), 54)
            self.assertEqual(model(torch.zeros(2, 64, 1024, dtype=torch.uint8)).shape, (2, 3, 512))
            with self.assertRaises(ValueError):
                model(torch.zeros(2, 64, 1024))

    def test_cost(self):
        logits = torch.zeros(3, 3, 512)
        ones = torch.ones_like(logits, dtype=torch.uint8)
        self.assertAlmostEqual(net.loss(logits, ones).item(), math.log(2)*(6+128*2)/3, places=4)
        self.assertAlmostEqual(net.loss(logits, 1-ones).item(), math.log(2), places=6)
        p = net.probabilities(logits)
        torch.testing.assert_close(p[0, :, 0], torch.tensor([1/7, 1/129, 1/129]))

    def test_schedule(self):
        rates = [net.rate(i+1) for i in range(5376)]
        self.assertEqual(rates[335], .002)
        self.assertEqual(rates[:336], sorted(rates[:336]))
        self.assertEqual(rates[335:], sorted(rates[335:], reverse=True))
        self.assertEqual(rates[-1], .0001)
        for step in (0, 5377):
            with self.assertRaises(ValueError):
                net.rate(step)

    def test_tiny_pipeline(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(data.COUNT, train=4, fit=4, dev=4))
        self.enterContext(patch.multiple(net, WARMUP=2, BATCH=2, STEPS=4))
        inputs, pin = anonymous(root, "train")
        labels = [[word(20, 90, "0২")], [], [word(20, 90, "A")], [word(20, 90, "1")]]
        with patch.object(prep, "train_labels", return_value=labels):
            key = prep.prepare("train", inputs, pin, root/"source", "1"*64)
        paths = [root/str(s) for s in net.SEEDS]
        with redirect_stdout(StringIO()):
            pins = [train.fit(root/"source", key, seed, path) for seed, path in zip(net.SEEDS, paths)]
            replay = train.fit(root/"source", key, 9101, root/"replay")
        expected = data.read(paths[0]/"summary.json", pins[0])
        self.assertEqual(expected["weights"], data.read(root/"replay"/"summary.json", replay)["weights"])
        inputs, pin = anonymous(root, "fit")
        with self.assertRaises(ValueError):
            prep.prepare("fit", inputs, pin, root/"bad", "1"*64)
        arrays = prep.prepare("fit", inputs, pin, root/"blind")
        self.assertFalse((root/"blind"/"targets.u8").exists())
        out = root/"maps"
        receipt = emit.run("fit", root/"blind", arrays, key, paths, pins, out)
        self.assertEqual(data.read(out/"summary.json", receipt)["inputs"], pin)
        values = np.fromfile(out/"maps.f32", dtype="<f4").reshape(4, 3, 512)
        self.assertTrue(0 < values.min() < values.max() < 1)
        with self.assertRaises(ValueError):
            emit.run("fit", root/"blind", arrays, key, paths, pins[::-1], root/"swap")
        with self.assertRaises(ValueError):
            data.arrays(root/"blind", arrays, "dev")
        with (root/"blind"/"bands.u8").open("r+b") as f:
            f.write(b"oops")
        with self.assertRaises(ValueError):
            data.arrays(root/"blind", arrays, "fit")
