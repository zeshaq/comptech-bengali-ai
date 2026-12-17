"""Synthetic CPU tests for the two-pass development comparison."""
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import printed_batches as pb
from printed_evidence import IDENTITY, digest, encode, parse


def word(x, text, score=.8):
    return dict(box=[x, 0, x + 7, 8], text=text, score=score)


def line(i, *words):
    key = f"{i:064x}"
    return dict(id=key, img=key + ".png", image_sha256=key, width=80, height=10,
                blank=not words, words=[dict(box=w["box"], text=w["text"]) for w in words])


def response(ref, *words):
    return encode(dict({k: ref[k] for k in IDENTITY}, words=words))


class ComparisonTests(unittest.TestCase):
    def test_literal_deltas_and_inclusive_crossings(self):
        a = [[word(0, "কো", .89), word(10, "A", .99), word(20, "2", .98), word(30, "A", .9)]]
        b = [[word(0, "ক\u09c7\u09be", .90), word(10, "a", .98), word(20, "2", .99), word(30, "A", .89)]]
        c = pb.differences(a, b)
        self.assertEqual([c[k] for k in ("box_lines", "raw_lines", "raw_changes", "nfc_changes")], [0, 1, 2, 1])
        self.assertEqual([c[k] for k in ("score_lines", "score_changes", "up90", "down90", "up99", "down99")],
                         [1, 4, 1, 1, 1, 1])
        self.assertAlmostEqual(c["max_abs_delta"], .01)
        self.assertAlmostEqual(c["mean_abs_delta"], .01)

    def test_exact_pairs_do_not_shift_after_deletion(self):
        a = [[word(0, "A"), word(10, "B", .99)], [word(0, "C")]]
        b = [[word(10, "B", .99)], [word(1, "C", .91)]]
        c = pb.differences(a, b)
        self.assertEqual([c[k] for k in ("box_lines", "removed_boxes", "added_boxes", "same_boxes")], [2, 2, 1, 1])
        self.assertEqual([c[k] for k in ("raw_changes", "score_changes", "up90")], [0, 0, 0])
        self.assertIsNone(pb.differences([[]], [[]])["mean_abs_delta"])

    def test_geometry_and_recognition_denominators(self):
        a, b = word(0, "A"), word(10, "B")
        r, s, t = line(1, a, b), line(2, b), line(3)
        raw = response(r, a) + response(s, word(10, "X")) + response(t, a)
        _, c = pb.quality([r, s, t], raw)
        self.assertEqual(c["missed_rate"], 1 / 3)
        self.assertEqual(c["extra_rate"], 1 / 3)
        self.assertEqual(c["matched_incorrect_rate"], .5)
        self.assertEqual(c["geometry_or_order_rate"], .5)
        self.assertEqual(c["ordered_incorrect_rate"], 1.)
        for bad in (response(r, a, a), response(r, b, a), response(r, a) * 2,
                    response(s, a), response(r, word(0, "A", True)), b""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pb.quality([r], bad)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)
        self.refs = [line(i, word(0, "A")) for i in range(1, 130)]
        raw = b"".join(response(r, word(0, "A")) for r in self.refs)
        self.split = dict(inputs_sha256="b" * 64, manifest_sha256="c" * 64)
        self.enterContext(patch.object(pb.dev, "development", return_value=(self.refs, self.split)))
        self.reports = {}
        start = datetime(2026, 12, 17, tzinfo=timezone.utc)
        for idx, (p, n) in enumerate(pb.ORDER):
            path = self.runs / f"read-dev-{p}-first-25-b{n}"
            path.mkdir(mode=0o700)
            (path / "predictions.jsonl").write_bytes(raw)
            timings = [i / 1000 for i in range(math.ceil(129 / n), 0, -1)]
            secs = math.fsum(timings)
            info = dict(pb.SETTINGS, n=129, regions=129, batch=n, gpu="12345678-1234-1234-1234-123456789012",
                        timestamp=(start + timedelta(minutes=idx)).isoformat(), input_sha256=self.split["inputs_sha256"],
                        predictions_sha256=digest(raw), load_seconds=.1, batch_seconds=timings, seconds=secs,
                        lines_s=129 / secs, batch_p50=math.ceil(.5 * len(timings)) / 1000,
                        batch_p95=math.ceil(.95 * len(timings)) / 1000, peak_allocated_mib=90., peak_reserved_mib=100.)
            (path / "summary.json").write_bytes(encode(info))
            self.reports[p, n] = path, info

    def compare(self):
        return pb.compare(None, pb.MODEL, self.runs)

    def test_forward_reverse_and_nearest_rank(self):
        result = self.compare()
        self.assertEqual(list(result["runs"]), ["a1", "a8", "a32", "a128", "b128", "b32", "b8", "b1"])
        self.assertEqual(result["runs"]["a8"]["batch_p95"], .017)
        self.assertEqual(result["runs"]["a128"]["batches"], 2)
        self.assertEqual(result["runs"]["a128"]["batch_p50"], .001)
        self.assertTrue(all(item["byte_identical"] for item in result["repeats"]))
        self.assertEqual([pair["baseline"] for pair in result["vs_one"]], ["a1"] * 3 + ["b1"] * 3)
        self.assertEqual(result["pooled_lines_s"][128], 129 / .003)
        self.assertNotIn(b"12345678-1234", encode(result))

    def test_altered_run(self):
        path, info = self.reports["a", 1]
        bad = dict(tag="other", model_sha256="f" * 64, gpu_name="other", torch="other", cuda="other",
                   script_sha256="a" * 64, training_scripts={}, stage="0" * 64, score_kind="logit", gpu="invalid",
                   batch=True, n=128, input_sha256="", regions=130, predictions_sha256="", batch_seconds=[.1],
                   batch_p50=.001, batch_p95=.001, seconds=.5, lines_s=.1, peak_allocated_mib=201.,
                   peak_reserved_mib=10., load_seconds=-.1, timestamp="2026-12-17", unexpected=0)
        for key, value in bad.items():
            (path / "summary.json").write_bytes(encode(dict(info, **{key: value})))
            with self.subTest(key=key), self.assertRaises(ValueError):
                pb.load_run(path, 1, self.refs, self.split["inputs_sha256"])
        with self.assertRaises(ValueError):
            pb.compare(None, "f" * 64, self.runs)
        for raw in (b"1e-999", b"1e999", b"false", b"0.0"):
            with self.assertRaises(ValueError):
                pb.positive(parse(raw))

    def test_check_actual_process_order_and_device(self):
        path, info = self.reports["a", 8]
        for override in (dict(gpu="13345678-1234-1234-1234-123456789012"),
                         dict(timestamp="2026-12-17T00:00:08+00:00")):
            (path / "summary.json").write_bytes(encode(dict(info, **override)))
            with self.assertRaises(ValueError):
                self.compare()


if __name__ == "__main__":
    unittest.main()
