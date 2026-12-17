import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import strict_training as strict


class Guard(unittest.TestCase):
    def test_requires_strict(self):
        cudnn = SimpleNamespace(benchmark=False, deterministic=True)
        torch = SimpleNamespace(backends=SimpleNamespace(cudnn=cudnn),
                                are_deterministic_algorithms_enabled=lambda: True,
                                is_deterministic_algorithms_warn_only_enabled=lambda: False)
        with patch.dict("os.environ", {"CUBLAS_WORKSPACE_CONFIG": strict.WORKSPACE}):
            self.assertTrue(strict.settings(torch)["strict"])
            for key, bad in (("benchmark", True), ("deterministic", False)):
                with patch.object(cudnn, key, bad), self.assertRaises(ValueError):
                    strict.settings(torch)
            torch.is_deterministic_algorithms_warn_only_enabled = lambda: True
            with self.assertRaises(ValueError):
                strict.settings(torch)

    def test_bind_every_file_and_mode(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("config.json", "training.json", "adapter.safetensors", "audit.json"):
                (root / name).write_bytes(name.encode())
            for mode in strict.MODES:
                pin = "f" * 64 if mode == "reuse" else None
                args = (root, mode, {"gpu": 2}, {"flag": True}, pin)
                record = strict.receipt(*args)
                (root / "strict.json").write_text(json.dumps(record))
                strict.check(*args)
                with self.assertRaises(ValueError):
                    strict.check(root, mode, {"gpu": 1}, {"flag": True}, pin)
                with self.assertRaises(ValueError):
                    strict.check(root, "serial" if mode != "serial" else "prefetch", args[2], args[3], pin)
                for name in record["files"]:
                    p = root / name
                    before = p.read_bytes()
                    p.write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        strict.check(*args)
                    p.write_bytes(before)
