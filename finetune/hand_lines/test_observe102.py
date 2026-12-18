"""Study 102 observer checks with invented pixel arrays and a scripted CPU reader."""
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


READY = all(find_spec(name) for name in ("torch", "numpy", "safetensors"))
if READY:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import observe102 as obs
    import numpy as np
    import torch


SIZES = ((512, 407), (768, 836), (1024, 162), (1280, 4))


def compact(doc):
    return (json.dumps(doc, sort_keys=True, separators=(",", ":"))+"\n").encode()


def invented(n, width):
    x = np.full((n, 48, width), 255, dtype=np.uint8)
    x[:, 7, 8] = np.arange(n) % 100
    x[:, 7, 9] = np.arange(n) // 100
    x[1] = x[0]  # The common mask may erase the only distinguishing marks.
    return x


def scripted():
    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, pixels):
            n, _, _, w = pixels.shape
            self.calls.append((w, n))
            y = torch.zeros((n, w//4, 165))
            labels = ((1-pixels[:, 0, 7, 8])*255).round().long() % 100 + 1
            y[torch.arange(n), 5, labels] = 1.
            return y
    return Reader().eval()


@unittest.skipUnless(READY, "Requires PyTorch, NumPy and safetensors")
class CommonObservation(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        obs.isolate()
        self.env = obs.prior.configure()
        self.addCleanup(os.umask, os.umask(0o077))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.blind = self.root/"blind"
        self.blind.mkdir()
        self.out = self.root/"output"
        self.lock = self.root/"fit"/"models.lock"
        self.checkpoint = self.lock.parent/"both-1217"
        self.doc = dict(version="hand-common102-blind-v1", n=1409,
                        buckets=[dict(width=w, n=n, sha256="a"*64) for w, n in SIZES])

    def seal(self, doc):
        raw = doc if type(doc) is bytes else compact(doc)
        (self.blind/"hashes.json").write_bytes(raw)
        return sha256(raw).hexdigest()

    def build(self):
        for row in self.doc["buckets"]:
            w = row["width"]
            path = self.blind/f"images_{w}.npy"
            np.save(path, invented(row["n"], w), allow_pickle=False)
            row["sha256"] = obs.net.digest(path)
        return self.seal(self.doc)

    def stand_in(self):
        meta = dict(seed=1217, pins=dict(weights="1"*64))
        checkpoint = self.enterContext(patch.object(obs.prior, "checkpoint", return_value=meta))
        model = scripted()
        self.enterContext(patch.object(obs.prior, "restore", return_value=model))
        return model, checkpoint

    def test_pinned_dependencies(self):
        self.assertEqual(obs.LOCK, obs.prior.LOCK)
        self.assertEqual(obs.BUCKETS, SIZES)
        self.assertEqual(obs.sources(), dict(obs.prior.sources(), **{
            "COMMON102.md": obs.PROTOCOL, "observe102.py": obs.net.digest(Path(obs.__file__))}))
        self.assertEqual(obs.sources()["observe98.py"], obs.OBSERVER)
        self.assertFalse(torch.cuda.is_initialized())
        with patch.object(obs, "PROTOCOL", "f"*64), self.assertRaises(ValueError):
            obs.sources()
        with patch.object(obs, "OBSERVER", "f"*64), self.assertRaises(ValueError):
            obs.sources()

    def test_preserve_every_slot_and_tail(self):
        pin = self.build()
        model, checkpoint = self.stand_in()
        receipt = obs.run(self.checkpoint, self.lock, self.blind, pin, 1217, self.out)
        self.assertEqual(checkpoint.call_count, 2)
        self.assertEqual(receipt, obs.net.digest(self.out/"summary.json"))
        summary = json.loads((self.out/"summary.json").read_bytes())
        self.assertEqual(summary["source"], obs.sources()["observe102.py"])
        self.assertEqual(summary["sources"], obs.sources())
        self.assertEqual(summary["env"], self.env)
        self.assertEqual((summary["inputs"], summary["batch"], summary["n"]), (pin, 32, 1409))
        expected = ([(512, 32)]*12 + [(512, 23)] + [(768, 32)]*26 + [(768, 4)]
                    + [(1024, 32)]*5 + [(1024, 2), (1280, 4)])
        self.assertEqual(model.calls, [(512, 32)]*2 + expected)
        self.assertEqual([(b["width"], b["n"]) for b in summary["batches"]], expected)
        self.assertEqual(set(summary["files"]), {"predictions.jsonl", "paths.jsonl",
                                                *(f"logits_{w}.npy" for w, _ in SIZES)})
        for name, digest in summary["files"].items():
            self.assertEqual(digest, obs.net.digest(self.out/name))
        expected_rows = []
        for w, n in SIZES:
            table = np.load(self.out/f"logits_{w}.npy", mmap_mode="r", allow_pickle=False)
            self.assertEqual(table.shape, (n, w//4, 165))
            labels = [1 if i == 1 else i % 100 + 1 for i in range(n)]
            np.testing.assert_array_equal(table[:, 5].argmax(1), labels)
            expected_rows.extend((w, i, label) for i, label in enumerate(labels))
        with (self.out/"paths.jsonl").open() as lines:
            for line, (w, i, label) in zip(lines, expected_rows, strict=True):
                row = json.loads(line)
                self.assertEqual((row["bucket"], row["slot"], row["path"][5]), (w, i, label))
        with (self.out/"predictions.jsonl").open() as lines:
            for line, (w, i, label) in zip(lines, expected_rows, strict=True):
                self.assertEqual(json.loads(line), dict(bucket=w, slot=i, ids=[label]))

    def test_require_canonical_ordered_inventory(self):
        for w, _ in SIZES:
            (self.blind/f"images_{w}.npy").touch()
        edits = [lambda d: d.update(version=obs.prior.old.VERSION), lambda d: d.update(n=1405),
                 lambda d: d.update(n=1409.), lambda d: d.update(label="x"),
                 lambda d: d["buckets"].reverse(), lambda d: d["buckets"].pop(),
                 lambda d: d["buckets"][0].update(n=407.), lambda d: d["buckets"][0].update(width=512.),
                 lambda d: d["buckets"][0].update(extra=True), lambda d: d["buckets"][0].update(sha256="F"*64)]
        with patch.object(obs, "images", side_effect=AssertionError):
            for edit in edits:
                changed = deepcopy(self.doc)
                edit(changed)
                with self.assertRaises(ValueError):
                    obs.arrays(self.blind, self.seal(changed))
            raw = compact(self.doc)
            for bad in (raw[:-1], raw[:-1]+b"\r\n", b" "+raw, b'{"n":1409,'+raw[1:], b" "*2049):
                with self.assertRaises(ValueError):
                    obs.arrays(self.blind, self.seal(bad))
            pin = self.seal(self.doc)
            with self.assertRaises(ValueError):
                obs.arrays(self.blind, "0"*64)
            (self.blind/"provenance.json").touch()
            with self.assertRaises(ValueError):
                obs.arrays(self.blind, pin)

    def test_even_resealed_images_must_be_canonical(self):
        path = self.blind/"images_1280.npy"
        x = invented(4, 1280)
        for bad in ("left", "right", "dtype", "shape", "fortran", "v2", "trailing", "short"):
            with self.subTest(change=bad):
                a = x.copy()
                if bad in ("left", "right"):
                    a[-1, -1, 7 if bad == "left" else -8] = 254
                if bad == "dtype":
                    a = a.view("i1")
                if bad == "shape":
                    a = a.reshape(8, 24, 1280)
                if bad == "fortran":
                    a = np.asfortranarray(a)
                with path.open("wb") as f:
                    np.lib.format.write_array(f, a, version=(2 if bad == "v2" else 1, 0), allow_pickle=False)
                    if bad == "trailing":
                        f.write(b"x")
                    if bad == "short":
                        f.truncate(f.tell()-1)
                with self.assertRaises(ValueError):
                    obs.images(path, 1280, 4, obs.net.digest(path))

    def test_order_bound_by_external_digest(self):
        pin = self.build()
        path = self.blind/"images_512.npy"
        np.save(path, invented(407, 512)[::-1], allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "Image digest"):
            obs.arrays(self.blind, pin)
        self.doc["buckets"][0]["sha256"] = obs.net.digest(path)
        self.seal(self.doc)
        with self.assertRaisesRegex(ValueError, "Receipt digest"):
            obs.arrays(self.blind, pin)

    def test_private_unlinked_paths_and_separate_output(self):
        pin = self.build()
        self.checkpoint.mkdir(parents=True)
        for out in (self.blind/"output", self.checkpoint/"output", self.lock.parent/"output", self.blind):
            with self.assertRaisesRegex(ValueError, "fresh separate"):
                obs.run(self.checkpoint, self.lock, self.blind, pin, 1217, out)
        path = self.blind/"images_512.npy"
        link = self.root/"outside"
        os.link(path, link)
        with self.assertRaises(ValueError):
            obs.arrays(self.blind, pin)
        link.unlink()
        path.chmod(0o640)
        with self.assertRaises(ValueError):
            obs.arrays(self.blind, pin)
        path.chmod(0o600)
        path.rename(link)
        path.symlink_to(link)
        with self.assertRaises(ValueError):
            obs.arrays(self.blind, pin)

    def test_post_observation_drift_has_no_receipt(self):
        self.stand_in()
        pin = self.build()
        for kind, error in [("memory", "Observation drift"), ("disk", "Image digest")]:
            def drift(model, data, out):
                if kind == "memory":
                    data[1280][0, 7, 8] = 42
                else:
                    np.save(self.blind/"images_512.npy", invented(407, 512)[::-1], allow_pickle=False)
                return {}
            with self.subTest(kind=kind), patch.object(obs.prior, "observe", drift):
                out = self.root/kind
                with self.assertRaisesRegex(ValueError, error):
                    obs.run(self.checkpoint, self.lock, self.blind, pin, 1217, out)
                self.assertFalse((out/"summary.json").exists())


if __name__ == "__main__":
    unittest.main()
