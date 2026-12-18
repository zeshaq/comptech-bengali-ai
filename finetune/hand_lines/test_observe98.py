"""Invented weights, CPU frames and anonymous fields only. No archived panels or checkpoints."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

READY = all(find_spec(x) for x in ("torch", "numpy", "safetensors"))
if READY:
    HERE = Path(__file__).resolve().parent
    sys.path[:0] = [str(HERE), str(HERE.parents[1])]
    import observe98 as obs
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from eval import hand_observe74 as collector


def compact(doc):
    return (json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def pin(raw):
    return sha256(raw).hexdigest()


def private_inputs(folder, sizes):
    folder.mkdir(mode=0o700)
    buckets = []
    for width, n in sizes.items():
        a = np.full((n, 48, width), 255, dtype=np.uint8)
        a[:, 3, 8] = np.arange(n)
        path = folder/f"images_{width}.npy"
        np.save(path, np.stack(sorted(a, key=lambda x: sha256(x).digest())), allow_pickle=False)
        buckets.append(dict(width=width, n=n, sha256=obs.net.digest(path)))
    return dict(version=obs.old.VERSION, n=sum(sizes.values()), buckets=buckets)


def scripted():
    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, pixels):
            n, _, _, w = pixels.shape
            self.calls.append((w, n))
            y = torch.zeros((n, w//4, 165))
            y[:, :2, 162] = 1.
            y[:, 3, 162] = 1.
            y[:, 4, 163:] = 1.
            label = ((1-pixels[:, 0, 3, 8])*255).round().long() % 100 + 1
            y[torch.arange(n), 7, label] = 1.
            y[:, -1, 164] = 1.
            return y
    return Reader().eval()


@unittest.skipUnless(READY, "Requires PyTorch, NumPy and safetensors")
class Observation(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        obs.isolate()
        self.env = obs.configure()
        self.addCleanup(os.umask, os.umask(0o077))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.blind = self.root/"inputs"
        self.sizes = {512: 33, 768: 32, 1024: 3, 1280: 2, 1536: 1}
        self.doc = private_inputs(self.blind, self.sizes)
        self.signature = self.seal(self.doc)
        self.out = self.root/"output"

    def seal(self, doc):
        data = doc if isinstance(doc, bytes) else compact(doc)
        (self.blind/"hashes.json").write_bytes(data)
        return pin(data)

    def test_reviewed_sources(self):
        self.assertEqual(obs.sources().keys(), {"observe98.py", "GUARD98.md", "emit_rows74.py",
            "emit_variation.py", "emit_line.py", "read_line.py", "order.py", "line_crnn.py"})
        self.assertEqual(obs.LOCK, collector.LOCK)
        self.assertEqual(obs.OBSERVER, collector.OBSERVER)
        self.assertEqual(self.env, obs.settings())
        self.assertFalse(torch.cuda.is_initialized())
        with patch.object(obs, "PROTOCOL", "0"*64), self.assertRaises(ValueError):
            obs.sources()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"), self.assertRaises(ValueError):
            obs.settings()

    def test_paths_and_74_parity(self):
        arrays = obs.arrays(self.blind, self.signature)
        self.out.mkdir()
        model = scripted()
        report = obs.observe(model, arrays, self.out)
        schedule = [(512, 32), (512, 1), (768, 32), (1024, 3), (1280, 2), (1536, 1)]
        self.assertEqual(model.calls, [(512, 32)]*2 + schedule)
        self.assertEqual([(b["width"], b["n"]) for b in report["batches"]], schedule)
        self.assertEqual(report["n"], 71)
        self.assertEqual(report["malformed"], 4*71)
        self.assertTrue(all(b["seconds"] > 0 and b["copy_seconds"] > 0 for b in report["batches"]))
        tables = collector.inspect(self.out, report, self.sizes)
        lines = [json.loads(x) for x in (self.out/"predictions.jsonl").read_bytes().splitlines()]
        j = 0
        for width, images in arrays.items():
            expected = scripted()(obs.net.transform(images))
            np.testing.assert_array_equal(expected.numpy(), tables[width])
            for slot, image in enumerate(images):
                ids = [131, 131, 136, int(image[3, 8])+1, 137]
                self.assertEqual(lines[j], dict(bucket=width, slot=slot, ids=ids))
                j += 1
        self.assertEqual(j, 71)
        # A recomputed file hash alone must not authenticate a corrupted frame path.
        path = self.out/"paths.jsonl"
        rows = [json.loads(x) for x in path.read_bytes().splitlines()]
        rows[0]["path"][-1] = 0
        path.write_bytes(b"".join((json.dumps(r, sort_keys=True)+"\n").encode() for r in rows))
        report["files"][path.name] = obs.net.digest(path)
        with self.assertRaises(ValueError):
            collector.inspect(self.out, report, self.sizes)

    def test_repeat_and_invalid_frames(self):
        for failure in ("nan", "precision", "shape", "repeat"):
            with self.subTest(failure=failure):
                model = scripted()
                original = model.forward

                def changed(x):
                    y = original(x)
                    if failure == "nan":
                        y[0, 1, 1] = float("nan")
                    if failure == "repeat":
                        y[0, 1, 1] = len(model.calls)
                    if failure == "shape":
                        return y[:, :-1]
                    return y.double() if failure == "precision" else y

                with patch.object(model, "forward", changed), self.assertRaises(ValueError):
                    obs.probe(model)
        data = obs.arrays(self.blind, self.signature)
        with self.assertRaises(ValueError):
            obs.observe(scripted().train(), data, self.out)
        with self.assertRaises(ValueError):
            obs.observe(scripted(), dict(reversed(list(data.items()))), self.out)

    def test_bounded_manifest(self):
        for edit in [lambda d: d.update(n=True), lambda d: d.update(extra=0),
                     lambda d: d["buckets"].reverse(), lambda d: d["buckets"][1].update(width=512),
                     lambda d: d["buckets"][0].update(n=33.), lambda d: d["buckets"][0].update(label="x"),
                     lambda d: d["buckets"][0].update(sha256="0"*64)]:
            changed = deepcopy(self.doc)
            edit(changed)
            with self.assertRaises(ValueError):
                obs.arrays(self.blind, self.seal(changed))
        for data in [b" "+compact(self.doc), compact(self.doc).replace(b'{"buckets"', b'{"n":71,"buckets"')]:
            with self.assertRaises(ValueError):
                obs.arrays(self.blind, self.seal(data))
        top = dict(self.doc, n=1411, buckets=[dict(self.doc["buckets"][0], n=1411)])
        with patch.object(obs.old, "arrays", side_effect=AssertionError), self.assertRaises(ValueError):
            obs.arrays(self.blind, self.seal(top))
        self.seal(self.doc)
        (self.blind/"answers.json").touch()
        with self.assertRaises(ValueError):
            obs.arrays(self.blind, self.signature)

    def test_margins_sorting_and_npy(self):
        path = self.blind/"images_512.npy"
        original = np.load(path, allow_pickle=False)
        for bad in ("margin", "duplicate", "order", "dtype", "trailing"):
            with self.subTest(bad=bad):
                x = original.copy()
                if bad == "margin":
                    x[0, 8, -8] = 254
                    x = np.stack(sorted(x, key=lambda r: sha256(r).digest()))
                if bad == "duplicate":
                    x[0] = x[1]
                if bad == "order":
                    x = x[::-1]
                if bad == "dtype":
                    x = x.view("i1")
                np.save(path, x, allow_pickle=False)
                if bad == "trailing":
                    with path.open("ab") as f:
                        f.write(b"x")
                self.doc["buckets"][0]["sha256"] = obs.net.digest(path)
                with self.assertRaises(ValueError):
                    obs.arrays(self.blind, self.seal(self.doc))

    def test_private_storage(self):
        path = self.blind/"images_512.npy"
        link = self.root/"hardlink"
        os.link(path, link)
        with self.assertRaises(ValueError):
            obs.arrays(self.blind, self.signature)
        link.unlink()
        path.chmod(0o640)
        with self.assertRaises(ValueError):
            obs.arrays(self.blind, self.signature)
        path.chmod(0o600)
        path.rename(link)
        path.symlink_to(link)
        with self.assertRaises(ValueError):
            obs.arrays(self.blind, self.signature)

    def test_drift_before_summary(self):
        # The initial read can succeed. Do not issue a receipt for an altered run.
        lock = self.root/"fit"/"models.lock"
        original = obs.observe
        for kind in ("state", "input", "output"):
            with self.subTest(kind=kind):
                def drift(model, data, out):
                    info = original(model, data, out)
                    if kind == "state":
                        model.register_buffer("extra", torch.ones(1))
                    if kind == "input":
                        data[512][0, 0, 0] = 0
                    if kind == "output":
                        (out/"paths.jsonl").write_bytes(b"")
                    return info

                out = self.root/kind
                with patch.object(obs, "checkpoint", return_value=dict(pins=dict(weights="0"*64))), \
                     patch.object(obs, "restore", return_value=scripted()), patch.object(obs, "observe", drift):
                    with self.assertRaisesRegex(ValueError, "Observation drift"):
                        obs.run(lock.parent/"both-1217", lock, self.blind, self.signature, 1217, out)
                self.assertFalse((out/"summary.json").exists())

    def make_fake(self):
        # Produce an initialized CRNN and a wholly invented training record.
        reader = obs.net.LineReader().eval()
        self.fit = self.root/"fit"
        self.fit.mkdir()
        self.checkpoint = self.fit/"both-1217"
        self.checkpoint.mkdir()
        for name, value in reader.state_dict().items():
            if name.endswith(".num_batches_tracked"):
                value.fill_(11456)
        state = self.checkpoint/obs.WEIGHTS
        save_file(reader.state_dict(), state)
        config = dict(env={}, version=obs.net.NAME, inputs=obs.net.TRAIN_PIN, scripts=obs.trained.TRAINING,
                      condition="both", seed=1217, extra_seed=62217, arm="logical", dtype="bfloat16",
                      tf32=False, n=11234, params=6766725, batch=64, warmup_steps=537, peak_lr=.0012)
        report = dict(config, steps=11456, weights=obs.net.digest(state),
                      epochs=[dict(epoch=i, steps=i*179) for i in range(1, 65)])
        (self.checkpoint/"config.json").write_bytes(compact(config))
        (self.checkpoint/"training.json").write_bytes(compact(report))
        models = {tag: {} for tag in obs.trained.TAGS}
        models["both-1217"] = dict(config=pin(compact(config)), training=pin(compact(report)),
                                   weights=report["weights"])
        doc = dict(schedule=list(obs.trained.TAGS), models=models, observer=obs.old.PREVIOUS,
                   loader=obs.trained.LOADER, emitter=obs.trained.EMITTER, scripts=obs.trained.TRAINING,
                   version=obs.net.NAME, inputs=obs.net.BLIND_PIN, env={})
        self.lock = self.fit/"models.lock"
        self.lock.write_bytes(compact(doc))
        self.fake_pin = pin(compact(doc))
        return reader

    def test_full_synthetic_replay(self):
        model = self.make_fake()
        # No example other than these private random tensors can use our synthetic lock.
        with self.assertRaises(ValueError):
            obs.checkpoint(self.checkpoint, self.lock, 1217)
        blind = self.root/"tiny"
        data = private_inputs(blind, {512: 1, 768: 2})
        (blind/"hashes.json").write_bytes(compact(data))
        args = (self.checkpoint, self.lock, blind, pin(compact(data)), 1217, self.out)
        with patch.object(obs, "LOCK", self.fake_pin), patch.object(obs.old, "LOCK", self.fake_pin):
            with self.assertRaises(ValueError):
                obs.checkpoint(self.checkpoint, self.lock, 1218)
            with self.assertRaises(ValueError):
                obs.checkpoint(self.checkpoint, self.lock, 1216)
            with self.assertRaises(ValueError):
                obs.run(*args[:-1], blind/"out")
            receipt = obs.run(*args)
            with self.assertRaises(ValueError):
                obs.run(*args)
            raw = (self.out/"summary.json").read_bytes()
            summary = json.loads(raw)
            self.assertEqual(receipt, pin(raw))
            self.assertEqual(raw, (json.dumps(summary, sort_keys=True, allow_nan=False)+"\n").encode())
            self.assertEqual(summary["env"], self.env)
            self.assertEqual(summary["source"], summary["sources"]["observe98.py"])
            self.assertEqual(summary["probe_sha256"], obs.probe(model))
            self.assertGreater(summary["max_rss_kib"], 0)
            measured = sum(b["seconds"]+b["copy_seconds"] for b in summary["batches"])
            for k in ("load_seconds", "prep_seconds", "warmup_seconds"):
                self.assertGreater(summary[k], 0)
                measured += summary[k]
            self.assertGreaterEqual(summary["elapsed_seconds"], measured)
            tables = collector.inspect(self.out, summary, {512: 1, 768: 2})
            with torch.inference_mode():
                for w, inputs in obs.arrays(blind, args[3]).items():
                    expected = model(obs.net.transform(inputs))
                    np.testing.assert_array_equal(expected.numpy(), tables[w])
            self.assertFalse(torch.cuda.is_initialized())
            for name in ("config.json", "training.json", obs.WEIGHTS):
                f = self.checkpoint/name
                length = f.stat().st_size
                with f.open("ab") as stream:
                    stream.write(b" ")
                with self.assertRaises(ValueError):
                    obs.checkpoint(self.checkpoint, self.lock, 1217)
                with f.open("r+b") as stream:
                    stream.truncate(length)
            with self.assertRaises(ValueError):
                obs.restore(self.checkpoint, "0"*64)
            model.vision[0][1].num_batches_tracked.sub_(1)
            save_file(model.state_dict(), self.checkpoint/obs.WEIGHTS)
            with self.assertRaises(ValueError):
                obs.restore(self.checkpoint, obs.net.digest(self.checkpoint/obs.WEIGHTS))


if __name__ == "__main__":
    unittest.main()
