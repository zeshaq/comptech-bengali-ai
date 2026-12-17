"""Offline spotting checks with invented predictions and measured polygons."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

import spotting as s
from score_ocr_lines import SPOTTING_RUNNER, UNTRIMMED, bench, load_run
import bench_spotting as runner


def rectangle(x, y, width, height):
    return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]


def tokens(points):
    return "".join(f"<|LOC_{v}|>" for point in points for v in point)


class SpottingTests(unittest.TestCase):
    def test_decoder_keeps_locations_only_strips_final_eos(self):
        class Processor:
            def decode(self, ids, **kwargs):
                self.kwargs, self.ids = kwargs, ids
                return " ক<|LOC_0|> "

        proc = Processor()
        row = runner.decode(proc, [57, 100297, 2])
        self.assertEqual(proc.ids, [57, 100297])
        self.assertEqual(proc.kwargs, dict(skip_special_tokens=False, clean_up_tokenization_spaces=False))
        self.assertEqual(row, dict(hyp="ক<|LOC_0|>", raw_hyp=" ক<|LOC_0|> ", tokens=3, truncated=False))
        self.assertFalse(runner.decode(proc, [2])["truncated"])
        self.assertEqual(proc.ids, [])
        self.assertTrue(runner.decode(proc, [3] * 512)["truncated"])
        for bad in ([], [3], [2, 2], [3] * 512 + [2]):
            with self.assertRaises(ValueError):
                runner.decode(proc, bad)

    def test_strict_parse(self):
        box = rectangle(0, 100, 1000, 400)
        payload = "  ধরা ০১" + tokens(box)
        lines, error = s.parse(payload + "\n" + payload, 800, 100, False)
        self.assertIsNone(error)
        self.assertEqual(lines, [dict(quad=rectangle(0, 10, 800, 40), text="ধরা ০১")] * 2)
        self.assertEqual(s.parse(" \n ", 800, 100, False), ([], None))
        self.assertEqual(s.parse(payload, 800, 100, True), ([], "cap"))
        for bad in ("nobox", tokens(box), payload + "x", payload + "<|LOC_1|>", payload + "</s>",
                    payload[:-1], "x\n" + payload, payload.replace("1000", "1001"),
                    payload.replace("LOC_0", "LOC_00"), payload.replace("LOC_0", "LOC_০")):
            self.assertEqual(s.parse(bad, 800, 100, False), ([], "syntax"))
        for invalid in (box[::-1], box[1:] + box[:1], rectangle(0, 0, 5, 0),
                        [(0, 0), (40, 50), (60, 70), (30, 90)]):
            self.assertEqual(s.parse(payload + "a" + tokens(invalid), 20, 30, False), ([], "geometry"))
        tilted = [(10, 20), (600, 10), (610, 80), (20, 90)]
        self.assertIsNone(s.parse("a" + tokens(tilted), 928, 704, False)[1])
        for invalid in (tilted[1:] + tilted[:1], [(0, 0), (20, 32), (60, 96), (0, 96)]):
            self.assertEqual(s.parse("a" + tokens(invalid), 928, 704, False), ([], "geometry"))

    def test_convex_iou_and_matching(self):
        square = rectangle(0, 0, 10, 10)
        diamond = [(5, 0), (10, 5), (5, 10), (0, 5)]
        for other, expected in [(square, 1), (diamond, .5), (rectangle(5, 0, 10, 10), 1 / 3),
                                (rectangle(10, 0, 10, 10), 0), (rectangle(20, 40, 2, 2), 0)]:
            self.assertAlmostEqual(s.iou(square, other), expected)
            self.assertAlmostEqual(s.iou(other, square), expected)
        self.assertEqual(s.match([[.7, .5], [.6, .4]]), ((0, 1), (1, 0)))
        self.assertEqual(s.match([[.7, .5], [.6, .9]]), ((0, 0), (1, 1)))
        self.assertEqual(s.match([[.5], [.5], [.49]]), ((0, 0),))
        self.assertEqual(s.match([[], []]), ())

    def test_disjoint_instances_order_duplicates_misses_and_blank(self):
        a, b = rectangle(1, 2, 30, 10), rectangle(3, 40, 30, 10)
        truth = [dict(quad=q, ref="ক ২", hyp="ক ২", truncated=False) for q in (a, b)]
        pred = [dict(quad=q, text="ক 2", hyp="ক ২", truncated=False) for q in (b, a, b)]
        page = dict(lines=truth, detected=pred, error=None, nonempty=True, raw_nonempty=True)
        m = s.measure(page)
        self.assertEqual([m[k] for k in ("matches", "duplicates", "inversions", "misses")], [2, 1, 1, 0])
        self.assertEqual((m["native_exact"], m["reread_exact"], m["reread_pages"]), (0, 2, 0))
        self.assertGreater(m["reread_g_err"], 0)
        self.assertEqual((m["control_pages"], m["control_g_err"]), (1, 0))
        pred[1]["truncated"] = True
        self.assertEqual(s.measure(page)["reread_exact"], 1)
        m = s.measure(dict(page, detected=[], error="cap"))
        self.assertEqual((m["cap"], m["misses"], m["native_g_err"]), (1, 2, m["g_ref"]))
        m = s.measure(dict(page, lines=[], detected=[], error="syntax"))
        self.assertEqual((m["blank_nonempty"], m["blank_abstained"], m["syntax"]), (1, 0, 1))
        m = s.measure(dict(page, lines=[], detected=[], nonempty=False))
        self.assertEqual((m["blank_raw_nonempty"], m["blank_abstained"]), (1, 1))

    def test_crop_clamp_repeated_pixels_and_stable_private_join(self):
        box = rectangle(0, 0, 30, 10)
        self.assertEqual(s.crop_bounds(box, 50, 50), (0, 0, 31, 11))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            Image.new("L", (50, 50), color=255).save(root / "inputs/test.png")
            page = dict(id="test", width=50, height=50, detected=[dict(quad=box)],
                        lines=[dict(quad=box, ref="sensitive")])
            records, joins = s.crops(root, [page], root / "out")
            self.assertEqual(joins, [(0, "detected", 0), (0, "lines", 0)])
            self.assertEqual((records, joins), s.crops(root, [page]))
            self.assertEqual(records, bench.load_records(root / "out"))
            self.assertNotEqual(records[0]["id"], records[1]["id"])
            self.assertEqual(records[0]["image_sha256"], records[1]["image_sha256"])
            self.assertNotIn("sensitive", json.dumps(records))
            with self.assertRaises(FileExistsError):
                s.crops(root, [page], root / "out")
            (root / "refs.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "fixture"):
                s.cases(root, root)

    def test_pinned_protocol_must_opt_in(self):
        self.assertEqual(sha256(Path(runner.__file__).read_bytes()).hexdigest(), SPOTTING_RUNNER)
        self.assertEqual(sha256(Path(bench.__file__).read_bytes()).hexdigest(), UNTRIMMED)
        ref = [dict(id="item", img="x.png", image_sha256="fake")]
        model = bench.MODELS["base"]
        row = dict(ref[0], engine=model.repo, revision=model.revision, raw_hyp="x ", hyp="x",
                   truncated=True, tokens=512, prompt_tokens=100)
        batch = dict(n=1, tokens=512, padded_input_width=100, seconds=2.0, generate_seconds=1.0)
        summary = dict(bench.summarize([batch]), script_sha256=SPOTTING_RUNNER, loader_sha256=UNTRIMMED,
                       repo=model.repo, revision=model.revision, seed=bench.SEED, batch_size=1,
                       decode=runner.DECODE, prompt=runner.PROMPT, dtype="torch.bfloat16",
                       warmup=batch, torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1",
                       text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24],
                       input_sha256=sha256(json.dumps(ref, sort_keys=True).encode()).hexdigest(),
                       truncated=1, empty=0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "predictions.jsonl").write_text(json.dumps(row))
            (root / "batches.jsonl").write_text(json.dumps(batch))
            path = root / "summary.json"
            path.write_text(json.dumps(summary))
            self.assertEqual(load_run(root, ref, spotting=True), (summary, [row]))
            with self.assertRaises(ValueError):
                load_run(root, ref)
            for change in [dict(script_sha256=UNTRIMMED), dict(loader_sha256="x"), dict(seed=0),
                           dict(vision_attention="eager"), dict(prompt="OCR:"), dict(decode=bench.DECODE),
                           dict(batch_size=2), dict(adapter_sha256="a" * 64), dict(decode_experiment={})]:
                path.write_text(json.dumps(dict(summary, **change)))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_run(root, ref, spotting=True)


if __name__ == "__main__":
    unittest.main()
