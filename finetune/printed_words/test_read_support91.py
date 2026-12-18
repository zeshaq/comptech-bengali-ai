"""Synthetic-only lines. Set SUPPORT91_LAB explicitly for the archived-state startup check."""
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

if find_spec("torch") and find_spec("safetensors"):
    import torch
    import read_captures83 as original
    import read_support91 as run
    from robust_ink import measured
else:
    run = None


def bars(shade=232):
    pixels = np.full((48, 320), shade, dtype=np.uint8)
    for x in range(12, 292, 8):
        pixels[10:36, x:x+4] = 43
    return Image.fromarray(pixels)


def manifest(args, items):
    raw = b"".join(original.trial.observer.encode(r) for r in items)
    (args.data/"manifest.jsonl").write_bytes(raw)
    args.pin = sha256(raw).hexdigest()


def inputs(args, images):
    args.data.mkdir(mode=0o700)
    rows = []
    for im in images:
        path = args.data/"new.png"
        im.save(path)
        key = original.digest(path)
        path.rename(args.data/(key+".png"))
        rows.append(dict(id=key, image_sha256=key, img=key+".png", width=im.width, height=im.height))
    rows.sort(key=lambda r:r["id"])
    manifest(args, rows)
    return rows


def fake_runtime(sizes):
    def varied(features, valid):
        # Zero is an accepted cut. Keep three rejected boundaries after each accepted one.
        positions = torch.arange(valid.shape[1])
        return torch.where(positions % 4 == 0, 0., -1.).expand_as(valid)

    def reader(batch):
        sizes.append(len(batch))
        logits = torch.zeros(len(batch), 64, 3)
        logits[:, :, 0] = 10.
        logits[:, 1, 1] = logits[:, 3, 2] = 20.
        return logits

    return (SimpleNamespace(reader=reader, alphabet="4৪"), SimpleNamespace(cuts=None),
            {"varied":varied}, original.trial.factory("robust"), torch.device("cpu"))


@unittest.skipUnless(run, "Requires Torch and safetensors")
class Support(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(data=self.root/"inputs", out=self.root/"out", history=self.root/"history")

    def test_batches_and_raw_logits(self):
        items = inputs(self.args, (bars(i) for i in range(200,233)))
        chunks, sizes = [], []
        def encode(cuts, pixels, geometry):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(pixels.device.type, "cpu")
            chunks.append(len(pixels))
            return geometry
        runtime = fake_runtime(sizes)
        with patch.object(original.obs.net, "encode", side_effect=encode), \
                patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError), \
                patch.object(original, "observe", wraps=original.observe) as spy:
            rows, geometry, times = run.collect(self.args.data, items, runtime, original)
        self.assertEqual([c.args[1] for c in spy.call_args_list], ["line","line"])
        self.assertEqual(chunks, [1024, 64, 34])
        self.assertEqual(sizes, [192, 128, 10])
        self.assertEqual(len(times), 2)
        self.assertTrue(all(t > 0 for t in times))
        proof = sha256()
        for item, row in zip(items, rows, strict=True):
            measured((self.args.data/item["img"]).read_bytes(), item, row)
            self.assertEqual([v for _,_,v in row["gaps"]], [0. if i % 4 == 0 else -1. for i in range(34)])
            self.assertEqual([w["text"] for w in row["words"]], ["4৪"]*10)
            proof.update(original.lock.dump(dict(id=row["id"], extent=row["extent"], gaps=row["gaps"],
                                                 boxes=[w["box"] for w in row["words"]])))
        self.assertEqual(proof.hexdigest(), geometry)

    def test_anonymous_roster(self):
        args = self.args
        items = inputs(args, [bars(), Image.new("L", (128,64), 245)])
        with self.assertRaises(ValueError):
            run.roster(args, original)
        with patch.object(run, "TOTAL", 2):
            self.assertEqual(run.roster(args, original), items)
            args.pin = "0"*64
            with self.assertRaises(ValueError):
                run.roster(args, original)
            for invalid in (items[::-1], items[:1]*2, [dict(items[0], label=0), items[1]],
                            [items[0], dict(items[1], width=128.)]):
                manifest(args, invalid)
                with self.assertRaises(ValueError):
                    run.roster(args, original)
            manifest(args, items)
            path = args.data/"manifest.jsonl"
            bad = path.read_bytes().replace(b'{', b'{"id":"duplicate",', 1)
            path.write_bytes(bad)
            args.pin = sha256(bad).hexdigest()
            with self.assertRaises(ValueError):
                run.roster(args, original)
            manifest(args, items)
            path = args.data/items[0]["img"]
            path.rename(self.root/"held")
            path.symlink_to(self.root/"held")
            with self.assertRaises(ValueError):
                run.roster(args, original)

    def test_reject_nonblind_images_before_inference(self):
        transparent = bars()
        transparent.info["transparency"] = 43
        items = inputs(self.args, [bars().convert("RGB"), transparent, Image.new("L", (31,28), 201)])
        changed = next(item for item in items if item["width"] == 31)
        (self.args.data/changed["img"]).write_bytes(b"changed")
        with patch.object(original, "observe", side_effect=AssertionError):
            for item in items:
                with self.assertRaises(ValueError):
                    run.collect(self.args.data, [item], fake_runtime([]), original)

    def test_private_paths_and_history(self):
        args = self.args
        args.data.mkdir(mode=0o700)
        args.history.write_bytes(b"changed")
        for name in run.WEIGHTS:
            setattr(args, name, self.root/name)
            getattr(args, name).mkdir(mode=0o700)
        run.paths(args)
        with self.assertRaisesRegex(ValueError, "spacing lock"):
            run.verify(args)
        args.out.symlink_to(self.root/"missing")
        for target in (args.out, args.parent/"new", args.data/"new", args.history):
            with patch.object(args, "out", target), self.assertRaises(ValueError):
                run.paths(args)
        args.out.unlink()
        (self.root/".git").touch()
        with self.assertRaises(ValueError):
            run.paths(args)

    @unittest.skipUnless(os.getenv("SUPPORT91_LAB"), "Explicitly opt into local checkpoint verification")
    def test_local_frozen_states(self):
        args = self.args
        lab = Path(os.environ["SUPPORT91_LAB"])
        args.history = lab/"spacing59.lock"
        args.parent, args.model = lab/"printed-scratch01/syllable-27", lab/"numbers42/mixed-1217"
        args.weights, args.varied = lab/"results/cut36-narrow", lab/"results/spacing59-varied"
        items = inputs(args, [bars(), Image.new("L", (256,48), 230)])
        with patch.dict(os.environ), patch.object(run, "TOTAL", len(items)), \
                patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError):
            run.isolate()
            with patch.object(run, "OBSERVER", "0"*64), self.assertRaisesRegex(ValueError, "archived source"):
                run.verify(args)
            with patch.object(args, "model", args.parent), self.assertRaises(ValueError):
                run.verify(args)
            results = []
            for tag in ("one", "two"):
                args.out = self.root/tag
                result = run.run(args)
                path = args.out/"observations.jsonl"
                results.append(path.read_bytes())
                self.assertEqual({p.name for p in args.out.iterdir()}, {"summary.json", path.name})
                self.assertEqual((args.out/"summary.json").read_bytes(), original.trial.observer.encode(result))
                self.assertEqual(sha256(results[-1]).hexdigest(), result["observations_sha256"])
                rows = [json.loads(line) for line in results[-1].splitlines()]
                self.assertEqual([r["id"] for r in rows], [item["id"] for item in items])
                self.assertEqual(sorted(len(r["gaps"]) for r in rows), [0,34])
                self.assertIn([], [r["words"] for r in rows])
                prediction = b"".join(original.trial.observer.encode({**item, "words":row["words"]})
                                      for item, row in zip(items, rows, strict=True))
                self.assertEqual(result["predictions_sha256"], sha256(prediction).hexdigest())
                self.assertEqual(result["device"], "cpu")
                self.assertEqual(result["threads"], 4)
                self.assertTrue(result["deterministic"] and result["mkl"] and result["mkldnn"])
                self.assertFalse(result["tf32"] or result["conv_tf32"] or torch.cuda.is_initialized())
                self.assertEqual(result["scripts"]["read_support91.py"], original.digest(Path(run.__file__)))
                self.assertEqual(result["states"]["reader"],
                                 json.loads(args.history.read_bytes())["models"]["1217"]["reader"])
                with self.assertRaises(ValueError):
                    run.paths(args)
            self.assertEqual(*results)
            args.out = self.root/"drift"
            collect = run.collect
            def drift(*args):
                rows, geometry, times = collect(*args)
                rows[0]["contrast"] += 1
                return rows, geometry, times
            with patch.object(run, "collect", side_effect=drift), self.assertRaisesRegex(ValueError, "contrast"):
                run.run(args)
            self.assertFalse(args.out.exists())
