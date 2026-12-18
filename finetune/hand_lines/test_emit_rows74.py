"""Invented arrays and deterministic CPU doubles only. No state files or GPU."""
from argparse import Namespace
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

READY = all(find_spec(x) for x in ("torch", "numpy", "safetensors"))
if READY:
    import numpy as np
    import torch
    import emit_pages as earlier
    import emit_rows74 as obs


def compact(doc):
    return (json.dumps(doc, sort_keys=True, separators=(",", ":"))+"\n").encode()


@unittest.skipUnless(READY, "Requires PyTorch, NumPy and safetensors")
class Rows(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.inputs = self.root/"blind"
        self.inputs.mkdir()
        self.widths = {512: 33, 1024: 3, 1280: 2, 1536: 1}
        for w, n in self.widths.items():
            a = np.full((n, 48, w), 255, np.uint8)
            a[:, 4, 20] = np.arange(n)*7
            np.save(self.inputs/f"images_{w}.npy", np.stack(sorted(a, key=lambda x: sha256(x).digest())))
        self.first = self.inputs/"images_512.npy"
        self.doc = self.receipt()
        self.args = Namespace(blind=self.inputs, out=self.root/"out", lock=self.root/"lock",
                              checkpoint=self.root/"state", inputs_sha256=self.seal(self.doc),
                              tag="both-1217", pin=obs.LOCK)
        self.device = Namespace(synchronize=Mock(), reset_peak_memory_stats=Mock(),
                                max_memory_allocated=Mock(return_value=10), max_memory_reserved=Mock(return_value=20))
        self.api = Namespace(cuda=self.device, manual_seed=Mock(), from_numpy=torch.from_numpy,
                             float32=torch.float32, uint8=torch.uint8, isfinite=torch.isfinite,
                             backends=Namespace(cudnn=Namespace(), cuda=Namespace(matmul=Namespace())))
        for module in (obs, earlier):
            self.enterContext(patch.object(module, "torch", self.api))
        self.enterContext(patch.object(torch.Tensor, "cuda", lambda x: x))
        self.enterContext(patch.dict("os.environ", HF_HUB_OFFLINE="1"))

    def receipt(self):
        return dict(version=obs.VERSION, n=sum(self.widths.values()),
                    buckets=[dict(width=w, n=n, sha256=obs.net.digest(self.inputs/f"images_{w}.npy"))
                             for w,n in self.widths.items()])

    def seal(self, doc):
        raw = doc if isinstance(doc, bytes) else compact(doc)
        (self.inputs/"hashes.json").write_bytes(raw)
        return sha256(raw).hexdigest()

    def test_tag_and_source_pins(self):
        self.assertEqual(obs.TAGS, ("both-1217", "both-1218", "both-1219"))
        self.assertEqual(obs.LOCK, earlier.LOCK)
        for module, expected in ((obs.trained, obs.PREVIOUS), (obs.archive, obs.trained.EMITTER),
                                 (obs.reader, obs.trained.LOADER), (obs.net, obs.trained.TRAINING["line_crnn.py"]),
                                 (obs.trained.order, obs.trained.TRAINING["order.py"])):
            self.assertEqual(obs.net.digest(Path(module.__file__)), expected)

    def test_shapes_and_bounded_totals(self):
        self.assertEqual(tuple(obs.arrays(self.inputs, self.args.inputs_sha256)), tuple(self.widths))
        template = self.doc["buckets"][0]
        for n in (1, 2500):
            rows = [dict(template, n=n, width=768)]
            self.assertEqual(obs._buckets(dict(self.doc, n=n, buckets=rows)), rows)
        for n in (0, -1, True, 1., 2501):
            with self.assertRaises(ValueError):
                obs._buckets(dict(self.doc, n=n, buckets=[dict(template, n=n)]))
        for change in (dict(width=640), dict(width=True), dict(width=512.), dict(n=True), dict(n=0),
                       dict(sha256="a"*63), dict(sha256="F"*64), dict(sha256=0), dict(group=2)):
            doc = deepcopy(self.doc)
            doc["buckets"][0].update(change)
            with self.assertRaises(ValueError):
                obs.arrays(self.inputs, self.seal(doc))

    def test_each_width_alone_and_full_schedule(self):
        root = self.root/"alternate"
        root.mkdir()
        examples = []
        for k, width in enumerate(obs.WIDTHS):
            a = np.full((1, 48, width), 255, dtype=np.uint8)
            a[0, 8, 16] = k
            file = root/f"images_{width}.npy"
            np.save(file, a, allow_pickle=False)
            row = dict(width=width, n=1, sha256=obs.net.digest(file))
            examples.append((row, file, file.read_bytes()))
            payload = compact(dict(version=obs.VERSION, n=1, buckets=[row]))
            (root/"hashes.json").write_bytes(payload)
            result = obs.arrays(root, sha256(payload).hexdigest())
            self.assertEqual(tuple(result), (width,))
            np.testing.assert_array_equal(result[width].numpy(), a)
            file.unlink()
        for _, file, raw in examples:
            file.write_bytes(raw)
        payload = compact(dict(version=obs.VERSION, n=5, buckets=[r for r, _, _ in examples]))
        (root/"hashes.json").write_bytes(payload)
        self.assertEqual(tuple(obs.arrays(root, sha256(payload).hexdigest())), obs.WIDTHS)

    def test_manifest_integrity(self):
        original = compact(self.doc)
        duplicate = b'{"n":39,'+original[1:]
        rows = self.doc["buckets"]
        for doc in (dict(self.doc, version="other"), dict(self.doc, note="unrelated"),
                    dict(self.doc, n=0), dict(self.doc, n=38), dict(self.doc, buckets=[]),
                    dict(self.doc, buckets=rows[::-1]), dict(self.doc, n=66, buckets=[rows[0]]*2),
                    original[:-1], original+b"\n", duplicate, b"[]", json.dumps(self.doc).encode()):
            with self.assertRaises(ValueError):
                obs.arrays(self.inputs, self.seal(doc))
        pin = self.seal(self.doc)
        for bad in (None, "0"*64, pin.upper(), pin+"\n", b"0"*64):
            with self.assertRaises(ValueError):
                obs.arrays(self.inputs, bad)
        (self.inputs/"unexpected").touch()
        with self.assertRaises(ValueError):
            obs.arrays(self.inputs, pin)
        (self.inputs/"unexpected").unlink()
        self.first.rename(self.root/"different")
        with self.assertRaises(ValueError):
            obs.arrays(self.inputs, pin)
        self.first.symlink_to(self.root/"different")
        with self.assertRaises(ValueError):
            obs.arrays(self.inputs, pin)

    def test_payload_checks_even_after_rehash(self):
        data = np.load(self.first, allow_pickle=False)
        before = self.first.read_bytes()
        damaged = data.copy()
        damaged[0, 4, 20] ^= 1
        np.save(self.first, damaged)
        with self.assertRaisesRegex(ValueError, "digest"):
            obs.arrays(self.inputs, self.args.inputs_sha256)
        invalid = [data[::-1], data[:1].repeat(len(data), 0), data[:-1], data.astype(np.int8),
                   np.asfortranarray(data), data.reshape(33, 24, 1024)]
        for k in (0, 7, -8, -1):
            wrong = data.copy()
            wrong[0, 0, k] = 0
            invalid.append(wrong)
        for a in invalid:
            np.save(self.first, a)
            with self.assertRaises(ValueError):
                obs.arrays(self.inputs, self.seal(self.receipt()))
        for raw in (before[:-1], before+b"x", before[:8]+b"\xff\xff"+before[10:]):
            self.first.write_bytes(raw)
            with self.assertRaises(ValueError):
                obs.arrays(self.inputs, self.seal(self.receipt()))

    def test_fail_before_opening_inputs_or_loading(self):
        with patch.object(obs.trained, "verify") as verify, patch.object(obs.trained, "restore") as load:
            for change in (dict(tag="original-1217"), dict(tag="both-1220"), dict(pin="0"*64),
                           dict(inputs_sha256="bad"), dict(out=self.root), dict(out=self.inputs/"out"),
                           dict(out=self.args.checkpoint/"out")):
                with self.assertRaises(ValueError):
                    obs.run(Namespace(**{**vars(self.args), **change}))
            with patch.dict("os.environ", HF_HUB_OFFLINE="0"), self.assertRaises(ValueError):
                obs.run(self.args)
            verify.assert_not_called()
            verify.return_value = dict(source=obs.PREVIOUS, condition="both", arm="logical",
                                       inputs=obs.net.BLIND_PIN, pins={"weights": "0"*64})
            self.args.inputs_sha256 = "f"*64
            with self.assertRaisesRegex(ValueError, "digest"):
                obs.run(self.args)
            load.assert_not_called()
            self.assertFalse(self.args.out.exists())

    def test_bad_schedule_or_logits(self):
        x = torch.zeros((1, 48, 512), dtype=torch.uint8)
        model = Mock(training=False)
        for side in ({}, {512: x[:0]}, {512: x.float()}, {512: x[:, :, :500]}, {500: x},
                     {768: torch.zeros((1,48,768), dtype=torch.uint8), 512: x}):
            with self.assertRaisesRegex(ValueError, "schedule"):
                obs.observe(model, side, self.root)
        model.assert_not_called()
        for bad in (torch.full((1,128,165), float("nan")), torch.zeros((1,127,165)),
                    torch.zeros((1,128,165), dtype=torch.float16)):
            model.return_value = bad
            with self.assertRaisesRegex(ValueError, "output"):
                obs.observe(model, {512: x}, self.root)

    def test_archive_parity_and_summary(self):
        calls = []
        def fake_forward(x):
            n, width = len(x), x.shape[-1]
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(x.device.type, "cpu")
            calls.append((width, n))
            logits = torch.full((n, width//4, 165), -.25)
            logits[:, :, 0] = .25
            logits[:, 0, 162] = 1
            logits[:, 1:3, 7:9] = 1   # ties, collapsed repeat
            logits[:, 4, 7] = 1       # same symbol after blank
            logits[:, 7, 9] = x[:, 0, 4, 20]
            logits[:, -1, 164] = 1
            return logits

        toy = Mock(training=False, side_effect=fake_forward)
        data = obs.arrays(self.inputs, self.args.inputs_sha256)
        old = self.root/"control"
        old.mkdir()
        with patch.object(earlier, "BUCKETS", self.widths), torch.inference_mode():
            previous = earlier.observe(toy, data, old)
        payload = dict(condition="both", seed=1217, arm="logical", pins=dict(weights="f"*64),
                       tag=self.args.tag, source=obs.PREVIOUS, inputs=obs.net.BLIND_PIN, lock=obs.LOCK,
                       env={}, emitter=obs.trained.EMITTER, loader=obs.trained.LOADER)
        with patch.object(obs.trained, "verify", return_value=payload.copy()) as verify, \
             patch.object(obs.trained, "restore", return_value=toy) as restore:
            obs.run(self.args)
        verify.assert_called_once_with(self.args)
        restore.assert_called_once_with(self.args.checkpoint, payload["pins"]["weights"])
        expect = [(w, min(32,n-j)) for w,n in self.widths.items() for j in range(0,n,32)]
        self.assertEqual(calls, ([(w,min(n,32)) for w,n in self.widths.items()]+expect)*2)
        self.api.manual_seed.assert_called_once_with(1217)
        self.assertFalse(self.api.backends.cuda.matmul.allow_tf32 or self.api.backends.cudnn.benchmark
                         or self.api.backends.cudnn.allow_tf32)
        out = self.args.out
        summary = json.loads((out/"summary.json").read_bytes())
        self.assertEqual(set(summary), set(payload) | set(previous)
                         | {"load_seconds", "prep_seconds", "previous_observer", "previous_inputs"})
        self.assertEqual(summary["source"], obs.net.digest(Path(obs.__file__)))
        self.assertEqual(summary["previous_observer"], obs.PREVIOUS)
        self.assertEqual(summary["previous_inputs"], obs.net.BLIND_PIN)
        self.assertEqual(summary["inputs"], self.args.inputs_sha256)
        self.assertEqual(summary["files"], previous["files"])
        self.assertEqual(set(p.name for p in out.iterdir()), set(previous["files"]) | {"summary.json"})
        self.assertEqual([(b["width"], b["n"]) for b in summary["batches"]], expect)
        self.assertEqual([summary[k] for k in ("n", "batch", "malformed", "dtype", "tf32",
                                                "peak_allocated", "peak_reserved")],
                         [39, 32, 78, "float32", False, 10, 20])
        for k, pin in summary["files"].items():
            self.assertEqual(obs.net.digest(out/k), pin)
            self.assertEqual((out/k).read_bytes(), (old/k).read_bytes())
        paths = list(map(json.loads, (out/"paths.jsonl").read_bytes().splitlines()))
        predictions = list(map(json.loads, (out/"predictions.jsonl").read_bytes().splitlines()))
        i = 0
        for w, n in self.widths.items():
            a = np.load(out/f"logits_{w}.npy", allow_pickle=False)
            self.assertTrue(a.dtype == np.float32 and a.flags.c_contiguous)
            self.assertEqual(a.shape, (n, w//4, 165))
            for slot, path in enumerate(a.argmax(-1).tolist()):
                self.assertEqual(paths[i], dict(bucket=w, slot=slot, path=path, malformed=2))
                ids = [131,7,7] + ([9] if data[w][slot,4,20].item() <= 191 else []) + [137]
                self.assertEqual(predictions[i], dict(bucket=w, slot=slot, ids=ids))
                i += 1
        self.assertEqual(i, len(paths))
