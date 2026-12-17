from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(n) for n in ("torch", "safetensors")), "Lab Torch required")
class TestReadCuts(unittest.TestCase):
    def setUp(self):
        import read_cuts as entry
        from scratch_net import PrintedModel
        self.entry = entry
        self.model = PrintedModel("AB")
        self.reader = entry.fingerprint(self.model.reader)
        self.initial = entry.fingerprint(self.model.cuts)
        bind = patch.multiple(entry, READER=self.reader, INITIAL=self.initial)
        bind.start()
        self.addCleanup(bind.stop)

    def test_parent(self):
        self.assertIsNone(self.entry.attach(self.model, "parent", None))
        with self.assertRaisesRegex(ValueError, "mount"):
            self.entry.attach(self.model, "parent", Path("."))
        self.model.reader.head[1].bias.data.add_(1.)
        with self.assertRaisesRegex(ValueError, "unmodified"):
            self.entry.attach(self.model, "parent", None)

    def test_only_cuts(self):
        from safetensors.torch import save_file
        from copy import deepcopy
        entry = self.entry
        other = deepcopy(self.model.cuts)
        other.head[-1].weight.data.add_(.1)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            cfg = dict(arm="example", parent=entry.observer.MODEL, reader_sha256=self.reader,
                       initial_cuts_sha256=self.initial)
            (p / "config.json").write_text(json.dumps(cfg))
            file = p / "cuts.safetensors"
            save_file(other.state_dict(), file, metadata=dict(parent=entry.observer.MODEL,
                      config_sha256=entry.digest(p / "config.json")))
            report = dict(cfg, cuts_sha256=entry.digest(file), final_state_sha256=entry.fingerprint(other))
            (p / "training.json").write_text(json.dumps(report))
            pins = entry.digest(p / "training.json"), entry.digest(file)
            with patch.dict(entry.HEADS, {"example": pins}):
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    entry.attach(self.model, "unexpected", p)
                wrong = deepcopy(self.model)
                evidence = entry.attach(self.model, "example", p)
                self.assertEqual(evidence["state"], entry.fingerprint(other))
                self.assertEqual(entry.fingerprint(self.model.reader), self.reader)
                self.assertEqual(entry.fingerprint(self.model.cuts), entry.fingerprint(other))
                with self.assertRaisesRegex(ValueError, "unmodified"):
                    entry.attach(self.model, "example", p)
                file.write_bytes(file.read_bytes() + b"0")
                with self.assertRaisesRegex(ValueError, "Changed"):
                    entry.attach(wrong, "example", p)

    def test_factories(self):
        import numpy as np
        entry = self.entry
        self.assertEqual(len(entry.source_files()), 8)
        with self.assertRaisesRegex(ValueError, "foreground"):
            entry.factory("both")
        for name in ("robust", "mask"):
            image = np.full((32, 120), 240, np.uint8)
            line = entry.factory(name)(image)
            self.assertFalse(line.extent)
            self.assertFalse(line.gaps)
            self.assertEqual(line.regions([]), [])
