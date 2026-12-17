import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import snapshot_inventory as inv


class SnapshotEvidence(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "example" / ("a" * 40)
        self.folder.mkdir(parents=True)
        sample = {"model.safetensors": b"opaque", "chat_template.jinja": b"{{ 1 }}",
                  "processor_config.json": b"{}", "LICENSE": b"terms\r\n", "README.md": b"card"}
        for name, content in sample.items():
            (self.folder / name).write_bytes(content)
        rows = [[k, len(v), hashlib.sha256(v).hexdigest()] for k, v in sorted(sample.items())]
        digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        overrides = patch.dict(inv.PINS, {self.folder.name: ("a/example", digest)})
        overrides.start()
        self.addCleanup(overrides.stop)

    def test_preserves_exact_bytes_and_checks_archive_without_tree(self):
        result = inv.collect(self.folder)
        self.assertEqual(result["bytes"], sum(p.stat().st_size for p in self.folder.iterdir()))
        self.assertEqual(result["files"][0]["sha256"], hashlib.sha256(b"terms\r\n").hexdigest())
        self.folder.rename(self.root / "moved")
        self.assertEqual(inv.review(inv.encode(result)), result)
        for field, value in [("repository", "a/another"), ("revision", "x" * 40),
                             ("bytes", 1), ("files", result["files"][:-1])]:
            with self.assertRaises(ValueError):
                inv.review(inv.encode(dict(result, **{field: value})))

    def test_incomplete_and_repeated_archive_keys(self):
        archive = inv.encode(inv.collect(self.folder))
        repeated = b'{"repository": "other",' + archive[1:]
        for raw in (b'{}', archive[:40], repeated, archive.replace(b'"bytes":', b'"sizes":')):
            with self.assertRaises(ValueError):
                inv.review(raw)

    def test_licence_card_processor_template_and_weight_changes(self):
        for file in self.folder.iterdir():
            original = file.read_bytes()
            file.write_bytes(b"X" * len(original))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                inv.collect(self.folder)
            file.write_bytes(original)
        extra = self.folder / "run.py"
        extra.write_text('raise RuntimeError("do not execute model code")')
        with self.assertRaisesRegex(ValueError, "file list"):
            inv.collect(self.folder)

    def test_replacement_during_read_is_detected(self):
        source = self.folder / "LICENSE"
        real_read = hashlib.file_digest

        def replace(stream, algorithm):
            copy = self.root / "copy"
            copy.write_bytes(source.read_bytes())
            copy.replace(source)
            return real_read(stream, algorithm)

        with patch.object(inv.hashlib, "file_digest", side_effect=replace):
            with self.assertRaisesRegex(ValueError, "changed during read"):
                inv.fingerprint(source)

    def test_rejects_links_and_subdirectories(self):
        extra = self.folder / "other"
        source = self.folder / "LICENSE"
        for create in (extra.symlink_to, extra.hardlink_to):
            create(source)
            with self.assertRaisesRegex(ValueError, "single-link"):
                inv.collect(self.folder)
            extra.unlink()
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "single-link"):
            inv.collect(self.folder)
        alias = self.root / "alias"
        alias.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "link in snapshot"):
            inv.collect(alias / "example" / self.folder.name)
        with self.assertRaisesRegex(ValueError, "pinned"):
            inv.collect(self.folder.parent)
