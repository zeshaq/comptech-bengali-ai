"""CPU path parity with invented boxes, masks and logits."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("torch") and find_spec("safetensors"):
    import torch
    import read_captures83 as run
else:
    run = None


def fixture():
    pixels = np.full((80, 512), 235, dtype=np.uint8)
    a, b = pixels.copy(), pixels.copy()
    a[33:62,11:41] = a[32:65,78:112] = 42
    b[27:56,90:132] = 189
    return [a,b,pixels]


def runtime():
    def fake(x):
        logits = torch.zeros((len(x),64,3))
        logits[:,:,0] = 10.
        logits[:,1,2] = logits[:,4,1] = 20.
        return logits
    return (SimpleNamespace(training=False, reader=fake, alphabet="4৪"), None, {"varied":None},
            run.trial.factory("robust"), torch.device("cpu"))


@unittest.skipUnless(run, "Requires Torch and safetensors")
class Capture(unittest.TestCase):
    def test_modes(self):
        gpu = runtime()
        raw = fixture()
        lines = run.prepare(raw, gpu[3])
        self.assertEqual([len(x.gaps) for x in lines["line"]], [1,0,0])
        for plain, revised in zip(lines["line"], lines["robust"], strict=True):
            self.assertIs(plain.corrected, revised.corrected)
            self.assertIs(plain.ink, revised.ink)
            self.assertEqual(plain.extent, revised.extent)
            self.assertEqual(revised.gaps, [])
            self.assertEqual(plain.regions([False]*len(plain.gaps)), revised.regions([]))
        with patch.object(run.obs, "decisions", return_value=[1.]) as classify:
            for mode in run.MODES:
                trail = run.observe(gpu, mode, lines[mode])
                words = [r["words"] for r in trail]
                if mode != "line":
                    self.assertEqual(words, run.obs.read.predict(gpu[0],lines[mode],gpu[-1]))
                for line, info in zip(lines[mode],trail,strict=True):
                    run.prior.project(line, info)
                self.assertEqual(list(map(len,words)), {"original":[1,0,0], "robust":[1,1,0],
                                                        "line":[2,1,0]}[mode])
            classify.assert_called_once()
        with self.assertRaises(ValueError):
            run.observe(gpu, "robust", lines["line"])

    def test_blind_roster(self):
        gpu = runtime()
        raw = fixture()
        rows = [dict(id=str(i), width=512, height=80) for i in range(len(raw))]
        with TemporaryDirectory() as root, patch.object(run, "TOTAL", 3), patch.object(run, "BATCH", 2):
            output = Path(root)/"out"
            for bad in ([], rows[::-1], [rows[0]]*3, [*rows[:2], dict(rows[2],width=510)]):
                with self.assertRaises(ValueError):
                    run.collect(None,bad,output,gpu)
            with patch.object(run.ink,"load_image",side_effect=raw), patch.object(torch.cuda,"synchronize"), \
                    patch.object(run.obs,"decisions",side_effect=[[0.],[]]):
                report = run.collect(None, rows, output, gpu)
            self.assertEqual(report["gaps"], 1)
            self.assertEqual(len(report["batch_seconds"]), 2)
            for mode, doc in report["receipts"].items():
                path = output/(mode+".jsonl")
                self.assertEqual(doc["sha256"], run.digest(path))
                loaded = list(map(json.loads,path.read_bytes().splitlines()))
                self.assertEqual([r["id"] for r in loaded], ["0","1","2"])
                self.assertEqual(sum(len(r["words"]) for r in loaded), doc["regions"])
