"""Invented masks and tiny synthetic states. No archived inputs or model files are needed."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

if find_spec("torch") and find_spec("safetensors"):
    import torch
    from safetensors.torch import save_file
    import read_control96 as c
    from read_amounts86 import encoded, digest, old, FITS, FILES, TRAIN, GPU

    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("height", torch.tensor(7.0))

        def forward(self, x):
            assert torch.is_inference_mode_enabled() and x.device.type == "cpu" and x.dtype == torch.float32
            out = torch.zeros(len(x), 64, 3)
            out[:, :, 0] = self.height
            out[:, 1, 1] = out[:, 3, 2] = self.height * 2
            return out

    class Tiny(torch.nn.Module):
        def __init__(self, alphabet):
            super().__init__()
            self.alphabet = alphabet
            self.reader = Reader()
            self.cuts = torch.nn.Module()  # No forward method. Any attempted cut fails.
            self.cuts.register_buffer("gaps", torch.tensor(1))
else:
    c = None


def seal(args):
    """Only the six test bundles are present. The original lock also describes six other arms."""
    states = {tag: {f: sha256((tag+f).encode()).hexdigest() for f in FILES} for tag in FITS}
    states.update({tag: old.bundle(args.lock.parent/tag) for tag in c.TAGS})
    lock = dict(schedule=list(FITS), states=states, supplement="a"*64, order="b"*64,
                inputs="c"*64, sources=c.frozen.sources(), trainer=TRAIN, seal="d"*64, panel="e"*64)
    args.lock.write_bytes(encoded(lock))
    return digest(args.lock)


def bundles(args):
    args.lock.parent.mkdir(mode=0o700)
    for j, tag in enumerate(c.TAGS):
        root = args.lock.parent/tag
        root.mkdir(mode=0o700)
        model = Tiny("4৪").eval()
        model.reader.height.add_(j/10)
        arm, seed = tag.split("-")
        cfg = dict(arm=arm, seed=int(seed), gpu=GPU, supplement="a"*64, pair_order="b"*64,
                   scripts={"train_amounts86.py": TRAIN, **c.frozen.observer.PINS}, steps=2688,
                   epochs=6, boundary_epochs=0, architecture=c.scratch_net.ARCH, stage=tag,
                   alphabet=model.alphabet, frozen_cuts=c.fingerprint(model.cuts))
        config, weights = root/"config.json", root/FILES[0]
        config.write_bytes(encoded(cfg))
        save_file(model.state_dict(), weights, metadata=dict(architecture=cfg["architecture"],
                  alphabet=model.alphabet, training=tag, config_sha256=digest(config)))
        (root/"training.json").write_bytes(encoded(dict(cfg, recognition=[{}]*6, boundaries=[],
             reader_sha256=c.fingerprint(model.reader), model_sha256=digest(weights))))
    return seal(args)


def inventory(args, rows):
    path = args.data/"manifest.jsonl"
    path.write_bytes(b"".join(map(encoded, rows)))
    args.pin = digest(path)


def images(args, n):
    args.data.mkdir(mode=0o700)
    rows = []
    for i in range(n):
        im = Image.new("L", (512, 80), 234)
        if i:
            im.paste(35, (20, 12, 35, 64))
            im.paste(40, (460, 15, 498, 62))
        im.putpixel((0, 0), 170+i%85)
        im.putpixel((1, 0), 160+i//85)
        path = args.data/"new.png"
        im.save(path)
        key = digest(path)
        path.rename(args.data/(key+".png"))
        rows.append(dict(id=key, image_sha256=key, img=key+".png", width=512, height=80))
    rows.sort(key=lambda r: r["id"])
    inventory(args, rows)
    return rows


@unittest.skipUnless(c, "Requires Torch and safetensors")
class Control(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.args = a = SimpleNamespace(data=root/"inputs", out=root/"out", lock=root/"amount86"/"models.lock",
                                        tag="marks-1217", model=root/"amount86"/"marks-1217")
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"))
        self.enterContext(patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("GPU access")))
        self.enterContext(patch.object(c.read, "PrintedModel", Tiny))
        self.enterContext(patch.object(c.frozen, "COUNT", 64))
        self.enterContext(patch.object(c, "LOCK", bundles(a)))
        self.items = images(a, 64)

    def test_order_fields_confidence_and_receipt(self):
        a = self.args
        argv = ["read_control96.py", *(w for k, v in vars(a).items() for w in ("--"+k, str(v)))]
        stdout = StringIO()
        start = datetime.now(timezone.utc)
        with patch.object(sys, "argv", argv), redirect_stdout(stdout):
            c.main()
        end = datetime.now(timezone.utc)
        receipt = a.out/"summary.json"
        self.assertEqual(stdout.getvalue(), digest(receipt)+"\n")
        self.assertEqual({p.name for p in a.out.iterdir()}, {"predictions.jsonl", "summary.json"})
        self.assertEqual(a.out.stat().st_mode & 0o777, 0o700)
        info = json.loads(receipt.read_bytes())
        self.assertEqual(receipt.read_bytes(), encoded(info))
        stamp = datetime.fromisoformat(info["timestamp"])
        self.assertTrue(start <= stamp <= end and stamp.tzinfo == timezone.utc)
        self.assertEqual(info.keys(), set(c.cpu.settings()) | set(
            "tag lock model scripts inputs batch timestamp n predictions geometry batch_seconds regions "
            "wide_regions wide_fields max_frame_regions frozen_cuts reader_sha256".split()))
        self.assertEqual((info["n"], info["batch"], len(info["batch_seconds"])), (64, 32, 2))
        self.assertTrue(all(float("inf") > t > 0 for t in info["batch_seconds"]))
        self.assertEqual((info["lock"], info["model"], info["inputs"]), (c.LOCK, digest(a.model/FILES[0]), a.pin))
        self.assertNotEqual(info["inputs"], json.loads(a.lock.read_bytes())["inputs"])
        self.assertEqual(info["scripts"], c.sources())
        self.assertTrue(c.cpu.settings().items() <= info.items())
        path = a.out/"predictions.jsonl"
        self.assertEqual(info["predictions"], digest(path))
        rows = [json.loads(b) for b in path.read_bytes().splitlines()]
        self.assertEqual([{k: v for k, v in r.items() if k != "words"} for r in rows], self.items)
        geometry = sha256()
        for row in rows:
            words = row["words"]
            box = [20, 12, 498, 64] if words else []
            geometry.update(encoded(dict(id=row["id"], extent=box, boxes=[box] if box else [])))
            if words:
                self.assertEqual(len(words), 1)
                self.assertEqual((words[0]["text"], words[0]["box"]), ("4৪", box))
                self.assertTrue(0 < words[0]["score"] < 1)
        self.assertEqual(info["geometry"], geometry.hexdigest())
        self.assertEqual((info["regions"], info["wide_fields"], info["wide_regions"], info["max_frame_regions"]),
                         (63, 63, 63, 63))
        with self.assertRaises(ValueError):
            c.run(a)
        a.out = a.out.with_name("second")
        c.run(a)
        self.assertEqual(path.read_bytes(), (a.out/"predictions.jsonl").read_bytes())

    def test_random_crnn_reproduces_raw_cpu_results(self):
        c.cpu.configure()
        model = c.scratch_net.PrintedModel("4৪").requires_grad_(False).eval()
        before = c.state(model)
        first, _, geom = c.observe(self.args.data, self.items, model)
        second, _, repeat = c.observe(self.args.data, self.items, model)
        self.assertEqual(first, second)
        self.assertEqual(geom, repeat)
        self.assertEqual(geom, c.project(self.args.data, self.items))
        self.assertEqual(c.state(model), before)

    def test_roster_and_unselected_drift_before_load(self):
        a = self.args
        self.assertEqual(set(c.roster(a)), {f"{u}-{s}" for u in ("marks", "joint") for s in range(1217, 1220)})
        with patch.object(a, "tag", "jpeg-1217"), self.assertRaises(ValueError):
            c.roster(a)
        with patch.object(a, "tag", "marks-1218"), self.assertRaises(ValueError):
            c.roster(a)
        with patch.object(c, "LOCK", "0"*64), self.assertRaises(ValueError):
            c.roster(a)
        (a.lock.parent/"joint-1219"/FILES[0]).write_bytes(b"changed")
        with patch.object(c.read, "load", side_effect=AssertionError("premature load")), self.assertRaises(ValueError):
            c.run(a)
        self.assertFalse(a.out.exists())

    def test_frozen_restoration_and_buffer_identity(self):
        a = self.args
        report = a.model/"training.json"
        doc = json.loads(report.read_bytes())
        doc["reader_sha256"] = "f"*64
        report.write_bytes(encoded(doc))
        with patch.object(c, "LOCK", seal(a)), self.assertRaisesRegex(ValueError, "Restored state"):
            c.run(a)
        self.assertFalse(a.out.exists())

    def test_post_inference_state_drift(self):
        original = c.observe
        def change(folder, items, model):
            result = original(folder, items, model)
            model.cuts.gaps.add_(1)
            return result
        with patch.object(c, "observe", change), self.assertRaisesRegex(ValueError, "drift"):
            c.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_post_inference_file_drift(self):
        original = c.observe
        def change(folder, items, model):
            result = original(folder, items, model)
            (folder/items[0]["img"]).write_bytes(b"changed")
            return result
        with patch.object(c, "observe", change), self.assertRaisesRegex(ValueError, "drift"):
            c.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_sources(self):
        self.assertEqual(set(c.sources()), set(c.frozen.sources()) | {"read_control96.py", "read_support91.py"})
        for module in (c.cpu, c.frozen, c.read):
            with patch.object(module, "__file__", str(self.args.data/"foreign.py")), self.assertRaises(ValueError):
                c.sources()
        with patch.dict(c.PINS, {"read_support91.py": "0"*64}), self.assertRaises(ValueError):
            c.sources()

    def test_inventory_closed_schema_order_pin(self):
        a, rows = self.args, self.items
        with self.assertRaises(ValueError):
            c.manifest(a.data, "f"*64)
        for bad in (rows[:32], rows[::-1], rows[:1]*64, [dict(rows[0], width=512.0), *rows[1:]],
                    [dict(rows[0], note="x"), *rows[1:]], [dict(rows[0], img="../unsafe"), *rows[1:]]):
            inventory(a, bad)
            with self.assertRaises(ValueError):
                c.manifest(a.data, a.pin)
        inventory(a, rows)
        path = a.data/"manifest.jsonl"
        valid = path.read_bytes()
        path.write_bytes(valid.replace(b'{"height":', b'{"height": 80, "height":', 1))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            c.manifest(a.data, digest(path))
        path.write_bytes(valid)
        (a.data/"extra").touch()
        with self.assertRaises(ValueError):
            c.manifest(a.data, a.pin)

    def test_link_overlap_and_unexpected_color(self):
        a = self.args
        for out in (a.lock.parent/"r", a.data/"r", a.model/"r"):
            with patch.object(a, "out", out), self.assertRaises(ValueError):
                c.roster(a)
        path = a.data/self.items[0]["img"]
        copy = a.data.parent/"elsewhere"
        copy.hardlink_to(path)
        with self.assertRaises(ValueError):
            c.manifest(a.data, a.pin)
        path.unlink()
        path.symlink_to(copy)
        with self.assertRaises(ValueError):
            c.manifest(a.data, a.pin)
        path.unlink()
        for mode, kwargs in (("RGB", {}), ("L", {"transparency": 0})):
            im = Image.new(mode, (512, 80))
            im.save(path, **kwargs)
            key = digest(path)
            path.rename(a.data/(key+".png"))
            item = dict(id=key, image_sha256=key, img=key+".png", width=512, height=80)
            with self.assertRaises(ValueError):
                c.project(a.data, [item])

    def test_malformed_result_and_geometry(self):
        a = self.args
        for word in (dict(text="", score=float("nan"), box=[20, 12, 498, 64]),
                     dict(text="4", score=.8, box=[20, 12, 499, 64])):
            def fake(model, lines, device):
                return [[word] if line.extent else [] for line in lines]
            with patch.object(c.read, "predict", fake), self.assertRaises(ValueError):
                c.run(a)
            self.assertFalse(a.out.exists())


if __name__ == "__main__":
    unittest.main()
