import itertools
import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(find_spec("numpy") and find_spec("PIL"), "Needs NumPy and Pillow")
class InkTests(unittest.TestCase):
    def test_localization(self):
        import numpy as np
        from ink import Line

        pixels = np.full((40, 100), 238, np.uint8)
        pixels[12:32, 11:29] = 43
        pixels[12:32, 30:40] = 43
        pixels[10:31, 57:82] = 90
        line = Line.observe(pixels)
        gold = [[11, 12, 40, 32], [57, 10, 82, 31]]
        flags = line.targets([{"box": b} for b in gold])
        self.assertEqual(flags, [False, True])
        self.assertEqual(len(list(line.contexts())), 2)
        self.assertEqual(line.regions(flags), gold)
        self.assertEqual(line.regions([False, False]), [[11, 10, 82, 32]])
        self.assertEqual(line.word(gold[1])[0].shape, (32, 256))
        with self.assertRaises(ValueError):
            line.regions([])
        with self.assertRaises(ValueError):
            line.targets([])

    def test_white_paper(self):
        import numpy as np
        from ink import Line
        for value in (245, 170, 130, 0):
            line = Line.observe(np.full((12, 12), value, np.uint8))
            self.assertEqual(line.regions([]), [])
            self.assertEqual(line.targets([]), [])

    def test_manifest_hash(self):
        from ink import digest, load_image, manifest
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "test.png"
            Image.new("L", (10, 6), 210).save(p)
            code = digest(p)
            item = dict(id=code, image_sha256=code, img=code + ".png", width=10, height=6)
            img = p.rename(root / item["img"])
            path = root / "manifest.jsonl"
            path.write_text(json.dumps(item) + "\n")
            self.assertEqual(manifest(root, digest(path)), [item])
            self.assertEqual(load_image(root, item).shape, (6, 10))
            with self.assertRaises(ValueError):
                load_image(root, dict(item, img="../bad"))
            img.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_image(root, item)


@unittest.skipUnless(find_spec("torch"), "Needs lab Torch")
class SequenceTests(unittest.TestCase):
    def test_probability_by_enumeration(self):
        import torch
        from scratch_net import readings
        # Every legal path contributes once, with repeats merged before blank deletion.
        probs = torch.tensor([[[.10, .75, .15], [.7, .2, .1], [.1, .85, .05]],
                              [[.25, .45, .3], [.1, .7, .2], [.04, .1, .86]],
                              [[.8, .1, .1], [.8, .1, .1], [.3, .3, .4]]])
        lengths = torch.tensor([3, 2, 2])
        answers = readings(probs.log(), lengths, "৬6")
        self.assertEqual([a[0] for a in answers], ["৬৬", "৬", ""])
        for i, (answer, confidence) in enumerate(answers):
            total = 0.
            for path in itertools.product(range(3), repeat=int(lengths[i])):
                text = "".join(" ৬6"[k] for k, _ in itertools.groupby(path) if k)
                if text == answer:
                    chance = 1.
                    for t, c in enumerate(path):
                        chance *= float(probs[i, t, c])
                    total += chance
            self.assertAlmostEqual(confidence, total, places=6)

    def test_replay_only_bengali_letter_words(self):
        import supplement
        words = ["বাংলা", "চালান:", "English", "০৮", "word", "নগর", "সংখ্যা৫"]
        chosen, count = supplement.select(words, 11)
        self.assertEqual(count, 3)
        self.assertEqual(chosen, supplement.select(words, 11)[0])
        for i in (0, 3, 6):
            self.assertEqual(set(chosen[i:i + 3]), {0, 1, 5})
        self.assertEqual(supplement.core("(নগর)!"), "নগর")
        with self.assertRaises(ValueError):
            supplement.select(["English", "৮"])

    def test_all_empty_sequences(self):
        import torch
        from scratch_net import readings
        p = torch.tensor([[[.8, .2], [.6, .4]], [[.9, .1], [.55, .45]]])
        answers = readings(p.log(), torch.tensor([2, 1]), "ক")
        self.assertEqual([word for word, _ in answers], ["", ""])
        self.assertAlmostEqual(answers[0][1], .48, places=6)
        self.assertAlmostEqual(answers[1][1], .90, places=6)

    def test_shapes_and_loss(self):
        import torch
        from scratch_net import PrintedModel
        from train_scratch import augment
        model = PrintedModel("a১২")
        x = torch.rand(2, 1, 32, 256)
        images, lens = augment(x, torch.tensor([64, 12]))
        self.assertLessEqual(lens.max(), 64)
        logits = model.reader(images)
        self.assertEqual(tuple(logits.shape), (2, 64, 4))
        loss = torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0, 1).contiguous(),
                                            torch.tensor([[1, 1], [2, 3]], dtype=torch.int32),
                                            lens, torch.tensor([2, 2]))
        cut = model.cuts(torch.rand(2, 1, 32, 64), torch.tensor([.1, .4]))
        self.assertEqual(tuple(cut.shape), (2,))
        (loss + cut.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        with self.assertRaises(ValueError):
            PrintedModel("a a")
