"""Only invented PNGs, synthetic decisions and CPU execution."""
from copy import deepcopy
from functools import partial
from hashlib import sha256
from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PIXELS = all(find_spec(name) for name in ("numpy", "PIL"))
if PIXELS:
    import numpy as np
    from PIL import Image
    from adaptive_ink import AdaptiveLine
    import ink
    import line_pipeline as pipeline


def fixtures(folder, n):
    """Write unique blind inputs including blanks, narrow gaps and faint strokes."""
    items = []
    for i in range(n):
        width = 145 + i
        pixels = np.full((40, width), 240, np.uint8)
        if i % 8:
            tone = 210 if i % 3 else 26
            for x in range(7, width-48, 33):
                pixels[9:12, x:x+30] = tone
                pixels[9:29, x:x+4] = tone
                pixels[9:29, x+26:x+30] = tone
            pixels[10:26, -23:-17] = tone
            pixels[10:26, -15:-6] = tone
        path = folder / "sample.png"
        Image.fromarray(pixels).save(path)
        key = ink.digest(path)
        item = dict(id=key, img=key + ".png", image_sha256=key, width=width, height=40)
        path.rename(folder / item["img"])
        items.append(item)
    return items


def encode(record):
    return (json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def artificial(model, lines, device):
    """Make changes in view or crop pixels observable without loading weights."""
    result = []
    for line in lines:
        values = [width - .25 + float(view.sum()) * 1e-10 for view, width in line.contexts()]
        gaps = [[a, b, logit] for (a, b), logit in zip(line.gaps, values, strict=True)]
        words = []
        for box in line.regions([z >= 0 for z in values]):
            pixels, size = line.word(box)
            words.append(dict(text="৭" if size % 2 else "", box=box, score=float(pixels.mean()) / 255))
        result.append(dict(contrast=int(line.pixels.max()) - int(line.pixels.min()),
                           extent=list(line.extent), words=words, gaps=gaps))
    return result


@unittest.skipUnless(PIXELS, "Needs NumPy and Pillow")
class Pipeline(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.folder = self.root / "inputs"
        self.folder.mkdir()
        self.items = fixtures(self.folder, 7)

    def collect(self, mode, **overrides):
        kw = dict(model=None, device="cpu", line_factory=ink.Line.observe, observe=artificial,
                  synchronize=lambda: None, batch=2)
        kw.update(overrides)
        return pipeline.collect(self.folder, self.items, mode=mode, **kw)

    def test_original_and_adaptive_exact_order_partial_batch(self):
        self.items = fixtures(self.folder, 67)
        for factory in (ink.Line.observe, partial(AdaptiveLine.observe, mode="both")):
            reference = [dict(item, **artificial(None, [factory(ink.load_image(self.folder, item))], "cpu")[0])
                         for item in self.items]
            expected = b"".join(map(encode, reference))
            for mode in pipeline.MODES:
                syncs, batches = [], []

                def observe(model, lines, device):
                    batches.append(len(lines))
                    return artificial(model, lines, device)

                rows, profile = self.collect(mode, batch=32, line_factory=factory, observe=observe,
                                             synchronize=lambda: syncs.append(1))
                self.assertEqual(expected, b"".join(map(encode, rows)))
                self.assertEqual(batches, [32, 32, 3])
                self.assertEqual(len(syncs), len(profile["batch_seconds"]))
                self.assertEqual(profile["workers"], int(mode != "serial"))
                self.assertEqual(profile["order_sha256"], sha256(encode(dict(batch=32, items=self.items))).hexdigest())
                self.assertAlmostEqual(math.fsum(profile["batch_seconds"]), profile["seconds"])
                self.assertGreaterEqual(profile["wait_seconds"], profile["fill_seconds"])
                self.assertGreaterEqual(profile["peak_process_rss_kib"], profile["initial_peak_process_rss_kib"])
                self.assertLessEqual(sum(profile[k] for k in ("wait_seconds", "observe_seconds", "drain_seconds")),
                                     profile["seconds"] + 1e-9)
                self.assertLessEqual(profile["prepare_seconds"], profile["seconds"])
                self.assertAlmostEqual(profile["lines_s"], len(rows)/profile["seconds"])

    def test_exactly_one_ahead_and_main_thread_only_observer(self):
        owner = threading.current_thread()
        for mode in ("prefetch", "contexts"):
            made, views, observations = [], [], []
            second_ready = threading.Event()

            class Tracked(ink.Line):
                def contexts(self):
                    views.append(threading.current_thread())
                    return super().contexts()

                def word(self, box):
                    if threading.current_thread() is not owner:
                        raise AssertionError("word recognition off main thread")
                    return super().word(box)

            def factory(pixels):
                self.assertLess(len(made), 2*(len(observations)+2))
                made.append(threading.current_thread())
                if len(made) == 4:
                    second_ready.set()
                return Tracked.observe(pixels)

            def consume(model, lines, device):
                self.assertIs(threading.current_thread(), owner)
                self.assertTrue(second_ready.wait(3))
                if not observations:
                    self.assertEqual(len(made), 4)
                observations.append(len(lines))
                return artificial(model, lines, device)

            self.collect(mode, line_factory=factory, observe=consume)
            self.assertEqual(observations, [2, 2, 2, 1])
            self.assertEqual(len(set(made)), 1)
            self.assertIsNot(made[0], owner)
            self.assertEqual(views, [made[0] if mode == "contexts" else owner]*len(made))
            self.assertFalse(made[0].is_alive())

    def test_failure_stops_and_joins(self):
        for failure in ("producer", "observer", "sync", "truncated", "unexpected"):
            workers = set()

            def factory(pixels):
                workers.add(threading.current_thread())
                if failure == "producer" and pixels.shape[1] == 148:
                    raise RuntimeError("producer")
                return ink.Line.observe(pixels)

            def consume(model, lines, device):
                if failure == "observer":
                    raise RuntimeError("observer")
                if failure == "truncated":
                    return []
                if failure == "unexpected":
                    return [dict(id="replacement") for _ in lines]
                return artificial(model, lines, device)

            def sync():
                if failure == "sync":
                    raise RuntimeError("sync")

            with self.assertRaises((ValueError, RuntimeError)):
                self.collect("contexts", line_factory=factory, observe=consume, synchronize=sync)
            self.assertTrue(workers)
            self.assertFalse(any(worker.is_alive() for worker in workers))

    def test_no_label_or_unverified_image_access(self):
        source = self.items
        with patch.object(ink, "load_image") as load:
            for malformed in ([], source*2, [dict(source[0], ref="x")], [dict(source[0], width=True)]):
                self.items = malformed
                with self.assertRaises(ValueError):
                    self.collect("prefetch")
            self.items = source
            for mode, batch in (("unapproved", 2), ("serial", 0), ("contexts", True)):
                with self.assertRaises(ValueError):
                    self.collect(mode, batch=batch)
            load.assert_not_called()
        (self.folder / source[-1]["img"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Image bytes"):
            self.collect("contexts")

    def test_byte_gate_includes_scores_rejected_gaps_boxes_and_empty_answers(self):
        rows, _ = self.collect("serial", line_factory=AdaptiveLine.observe)
        records = b"".join(map(encode, rows))
        projection = b"".join(encode(dict(item, words=r["words"])) for item, r in zip(self.items, rows, strict=True))
        a, b = self.root / "a", self.root / "b"
        a.write_bytes(records)
        b.write_bytes(records)
        result = pipeline.verify(a, b, self.items)
        self.assertEqual(result["observations_sha256"], sha256(records).hexdigest())
        self.assertEqual(result["predictions_sha256"], sha256(projection).hexdigest())
        self.assertGreater(result["gaps"], 0)
        self.assertLess(rows[1]["gaps"][-1][2], 0.)
        for mutate in (lambda r: r["words"][0].update(text="changed"),
                       lambda r: r["words"][0]["box"].__setitem__(1, 88),
                       lambda r: r["words"][0].update(score=math.nextafter(r["words"][0]["score"], 1.)),
                       lambda r: r["gaps"][-1].__setitem__(2, math.nextafter(r["gaps"][-1][2], 1.))):
            bad = deepcopy(rows)
            mutate(bad[1])
            b.write_bytes(b"".join(map(encode, bad)))
            with self.assertRaises(ValueError):
                pipeline.verify(a, b, self.items)
        with self.assertRaises(ValueError):
            pipeline.verify(a, a, self.items)
        for bad in (b"".join(map(encode, rows[:-1])), records + b"\n", records[:-1],
                    b"".join(map(encode, reversed(rows)))):
            a.write_bytes(bad)
            b.write_bytes(bad)
            with self.assertRaises(ValueError):
                pipeline.verify(a, b, self.items)

    @unittest.skipUnless(all(find_spec(name) for name in ("torch", "safetensors")), "Needs lab Torch")
    def test_real_observation_hook_with_artificial_logits(self):
        import observe_confidence as backend
        torch = backend.torch

        class Cuts(torch.nn.Module):
            def forward(self, masks, widths):
                return widths - .25

        model = SimpleNamespace(training=False, alphabet="৭", cuts=Cuts(),
                                reader=lambda pixels: torch.zeros(len(pixels), 64, 2))
        for mode in pipeline.MODES:
            rows, _ = self.collect(mode, model=model, line_factory=AdaptiveLine.observe, observe=backend.observe)
            path = self.root / mode
            projection = backend.write_observations(path, rows)
            self.assertFalse(model.cuts._forward_hooks)
            if mode != "serial":
                proof = pipeline.verify(self.root / "serial", path, self.items)
                self.assertEqual(proof["predictions_sha256"], projection)


if __name__ == "__main__":
    unittest.main()
