import unittest

from numeral_batches import check_pair, indices, value_key, OPPOSITE, sequence_hash


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.text = next(f"00{i},45" for i in range(100) if int(value_key(f"00{i},45")[:2], 16) < 192)
        self.mix = "০" + self.text[1:]
        self.a = [self.text, self.text.translate(OPPOSITE)]
        self.b = [self.mix, self.mix.translate(OPPOSITE)]

    def test_orientations_and_previously_seen_values(self):
        key = value_key(self.text)
        self.assertEqual(key, value_key(self.mix.replace(",", "")))
        self.assertNotEqual(key, value_key(self.text[1:]))
        self.assertEqual(check_pair(self.a, self.b, set()), (sequence_hash([key]), sequence_hash([key, key])))
        with self.assertRaises(ValueError):
            check_pair(self.a, self.b, {key})

    def test_refuse_changed_value_format_script_or_counts(self):
        for b in (self.a, self.b[:1], [self.mix]*2, [w.replace(",", ".") for w in self.b],
                  ["১"+self.mix[1:], self.b[1]], ["٠"+self.mix[1:], self.b[1]]):
            with self.assertRaises(ValueError):
                check_pair(self.a, b, set())
        with self.assertRaises(ValueError):
            check_pair(self.a * 2, self.b * 2, set())

    def test_heldout_bucket_never_enters_training(self):
        a = next(str(i) for i in range(100, 500) if int(value_key(str(i))[:2], 16) >= 192)
        b = a[:1] + a[1:].translate(OPPOSITE)
        with self.assertRaisesRegex(ValueError, "Excluded"):
            check_pair([a, a.translate(OPPOSITE)], [b, b.translate(OPPOSITE)], set())

    def test_rehearsal_never_reuses_a_row(self):
        texts = ["one", "দুই", "১২", "23", "4.", "four"]
        result = indices(texts, 4, 3)
        self.assertEqual(result, indices(texts, 4, 3))
        self.assertEqual(set(result["lexical"]), {0, 1, 5})
        self.assertEqual(set(result["replay"]), {2, 3, 4})
        self.assertEqual(len(set(result["syllables"])), 3)


class PreparedPanelTests(unittest.TestCase):
    def test_loader_separates_development_and_checks_every_byte(self):
        from importlib.util import find_spec
        if not (find_spec("torch") and find_spec("safetensors")):
            self.skipTest("Isolated PyTorch lab test")
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from safetensors.torch import save_file
        import torch
        import train_numerals as job
        from ink import digest, HEIGHT, WIDTH
        import numeral_batches as panels
        with tempfile.TemporaryDirectory() as d, patch.object(panels, "COUNT", 2):
            root = Path(d)
            meta = root / "dataset.json"
            job.save_json(meta, dict(version=panels.VERSION, prior=panels.PRIOR, count=2,
                                     alphabet="ক", scripts=job.sources(), torch=str(torch.__version__)))
            entries = {}
            for i, group in enumerate(("lexical", "syllables", *panels.ARMS, "dev")):
                n = 4736 if group == "dev" else 2
                entries[group+".word_images"] = torch.full((n, HEIGHT, WIDTH), i, dtype=torch.uint8)
                entries[group+".targets"] = torch.zeros((n, 24), dtype=torch.int32)
                entries[group+".targets"][:, 0] = 1
                entries[group+".sizes"] = torch.ones(n, dtype=torch.int64)
                entries[group+".frames"] = torch.full((n,), 16, dtype=torch.int64)
            p = root / "panels.safetensors"
            save_file(entries, p, metadata={"dataset_sha256": digest(meta)})
            receipt = root / "receipt.json"
            job.save_json(receipt, dict(dataset=digest(meta), tensors=job.file_hash(p)))
            for i, arm in enumerate(panels.ARMS, 2):
                train, dev, _ = job.load(root, digest(receipt), arm, "ক", "cpu")
                self.assertEqual(train["word_images"][:, 0, 0].tolist(), [0, 0, 1, 1, i, i])
                self.assertEqual(dev["texts"], ["ক"] * 4736)
                self.assertTrue(dev["word_images"].eq(5).all())
            with p.open("ab") as stream:
                stream.write(b"x")
            with self.assertRaisesRegex(ValueError, "Changed"):
                job.load(root, digest(receipt), "mixed", "ক", "cpu")
