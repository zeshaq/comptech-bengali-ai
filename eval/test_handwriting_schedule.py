"""CPU tests for the paired development-only scheduling experiment."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import handwriting_schedule as hs
import score_ocr_lines as scorer


class ScheduleTests(unittest.TestCase):
    def test_stability_area_blocks_and_partial_batch(self):
        self.assertEqual(hs.schedule([(100, 10)] * 499), list(range(499)))
        sizes = [(1000 - i, 20 + i % 7) for i in range(499)]
        order = hs.schedule(sizes)
        self.assertEqual(sorted(order), list(range(499)))
        batches = list(hs.chunks(order))
        self.assertEqual([len(b) for b in batches], [8] * 62 + [3])
        area = [w*h for w, h in sizes]
        original_rank = sorted(range(len(sizes)), key=area.__getitem__, reverse=True)
        blocks = {key: i // 64 for i, key in enumerate(original_rank)}
        peaks = []
        for batch in batches:
            self.assertEqual(len({blocks[i] for i in batch}), 1)
            aspect = [sizes[k][0] / sizes[k][1] for k in batch]
            self.assertEqual(aspect, sorted(aspect, reverse=True))
            peaks.append(max(area[i] for i in batch))
        self.assertEqual(peaks[:-1], sorted(peaks[:-1], reverse=True))

    def test_staging_reads_jpegs_only_and_blinds_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            images = base / "images"
            images.mkdir()
            (images / "manifest.jsonl").write_text("not a public record")
            for i in range(2):
                (images / f"original-{i}.jpg").write_bytes(bytes([i]))
            rows = [hs.blind(hs.digest(bytes([i]))) for i in range(2)]
            plans = dict(original=rows, geometry=rows[::-1])
            pins = {}
            for name, items in plans.items():
                payload = hs.encode(items)
                (base / (name + ".jsonl")).write_bytes(payload)
                pins[name] = hs.digest(payload)
            with patch.object(hs, "ORDERS", pins):
                out = base / "input"
                hs.stage(images, base, out)
                for name, items in plans.items():
                    self.assertEqual(scorer.bench.load_records(out / name), items)
                    self.assertEqual(set(items[0]), {"id", "img", "image_sha256"})
                (images / "original-1.jpg").unlink()
                with self.assertRaisesRegex(ValueError, "missing"):
                    hs.stage(images, base, base / "incomplete")
                (images / "duplicate.jpg").write_bytes(bytes([0]))
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    hs.stage(images, base, base / "duplicate")
                (base / "geometry.jsonl").write_text("changed")
                with self.assertRaisesRegex(ValueError, "changed"):
                    hs.read_plan(base)
            with self.assertRaisesRegex(ValueError, "revision"):
                hs.source_rows(images)

    def test_restore_raw_output_and_reject_unpaired(self):
        a = dict(id="a", raw_hyp=" শব্দ ")
        b = dict(id="b", raw_hyp="১২৩")
        self.assertEqual(hs.align([b, a], ["a", "b"]), [a, b])
        for rows in ([b, b], [b], [dict(id="c"), b]):
            with self.assertRaises(ValueError):
                hs.align(rows, ["a", "b"])

    def test_padding_uses_actual_batch_length(self):
        rows = [dict(prompt_tokens=5, tokens=t) for t in (1, 2, 3, 1, 1, 1, 1, 2, 2, 4, 1)]
        self.assertEqual(hs.slots(rows), {"prompt_tokens": 55, "tokens": 8*3 + 3*4})

    def test_digit_script_values_and_whitespace(self):
        refs = [dict(ref=word) for word in ("০১২", "কলম", "ঘর", "৯৯")]
        def output(raw):
            return dict(raw_hyp=raw, hyp=raw.strip())

        base = [output(text) for text in ("০১২", "ক", "ঘর", "৯৯")]
        trial = [output(text) for text in ("012", "কলম", " ঘর ", "৯")]
        result = hs.measure(refs, trial, base)
        expected = dict(exact=2, gained=1, lost=2, changed_raw=4, changed_normalized=3,
                        digit_refs=2, digit_errors=2, digit_value_errors=1, invented_digits=0,
                        changed_digits=2, changed_values=1)
        for field, count in expected.items():
            self.assertEqual(result[field], count)
        self.assertEqual(hs.measure([dict(ref="ক")], [output("ক১")], [output("ক")])["invented_digits"], 1)

    def test_identifier_spelling_and_digit_values(self):
        def output(value):
            return dict(raw_hyp=value, hyp=value)

        for source, reading, spelling_error, value_error in (
            ("০১২৩", "০১২৩", 0, 0),
            ("০১২৩", "0123", 1, 0),
            ("০১২৩", "১২৩", 1, 1),
            ("৫০০", "৫৫০", 1, 1),
        ):
            with self.subTest(source=source, reading=reading):
                metrics = hs.measure([dict(ref=source)], [output(reading)], [output(source)])
                self.assertEqual(metrics["digit_errors"], spelling_error)
                self.assertEqual(metrics["digit_value_errors"], value_error)

    def test_trial_rejects_wrong_model_batch_device_and_extra_fields(self):
        model = scorer.bench.MODELS["v1"]
        meta = dict(repo=model.repo, revision=model.revision, gpu="NVIDIA L40S", gpu_uuid="card",
                    batch_size=8, peak_allocated_mib=1, peak_reserved_mib=2)
        row = dict(hs.blind("a"), engine=model.repo, revision=model.revision, hyp="", raw_hyp=" ",
                   tokens=1, prompt_tokens=10, truncated=False)
        plans = dict(original=[hs.blind("a")])
        args = (Path("trial"), hs.CONTROL, plans, ["a"])
        with patch.object(scorer, "load_run", return_value=(meta, [row])) as loader:
            self.assertEqual(hs.load(*args)[2], [row])
            loader.assert_called_once_with(Path("trial/run"), plans["original"], allow_experiment=True)
        for changes in (dict(repo="other"), dict(batch_size=1), dict(gpu_uuid=None), dict(peak_reserved_mib=0),
                        dict(decode_experiment=dict(strategy="graph"))):
            with patch.object(scorer, "load_run", return_value=(dict(meta, **changes), [row])), self.assertRaises(ValueError):
                hs.load(*args)
        with patch.object(scorer, "load_run", return_value=(meta, [dict(row, ref="label")])), self.assertRaises(ValueError):
            hs.load(*args)


    def test_complete_comparison_requires_static_check_and_reversal(self):
        ids = [hs.digest(bytes([n])) for n in range(11)]
        labels = [dict(image_sha256=key, ref="১২") for key in ids]
        anonymous = [hs.blind(key) for key in ids]
        plans = dict(original=anonymous, geometry=anonymous[::-1])
        model = scorer.bench.MODELS["v1"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(hs, "source_rows", return_value=labels), \
                patch.object(hs, "read_plan", return_value=plans):
            root = Path(tmp)

            def create(name, seconds=1.0):
                order, mode = name.removeprefix("repeat-").split("-")
                rows = []
                for record in plans[order]:
                    changed = order == "original" and mode != "dynamic" and record["id"] == ids[0]
                    raw = " 12 " if changed else "১২"
                    rows.append(dict(record, engine=model.repo, revision=model.revision, raw_hyp=raw,
                                     hyp=raw.strip(), tokens=5, prompt_tokens=100, truncated=False))
                batches = [dict(n=len(group), padded_input_width=100, tokens=len(group)*5,
                                seconds=seconds, generate_seconds=seconds*0.9) for group in hs.chunks(rows)]
                meta = dict(scorer.bench.summarize(batches), repo=model.repo, revision=model.revision,
                            gpu="NVIDIA L40S", gpu_uuid="card", batch_size=8, script_sha256=scorer.UNTRIMMED,
                            prompt=scorer.bench.PROMPT, seed=scorer.bench.SEED, decode=scorer.bench.DECODE,
                            input_sha256=hs.digest(json.dumps(plans[order], sort_keys=True).encode()),
                            dtype="torch.bfloat16", torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1",
                            text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24],
                            warmup=batches[0], peak_allocated_mib=2, peak_reserved_mib=3, empty=0, truncated=0)
                if mode != "dynamic":
                    meta["decode_experiment"] = dict(strategy=mode, cache_floor=512, script_sha256=scorer.GRAPH_RUNNER,
                                                     captures=2 if mode == "graph" else 0, replays=8 if mode == "graph" else 0)
                folder = root / name / "run"
                folder.mkdir(parents=True)
                (folder / "predictions.jsonl").write_bytes(hs.encode(rows))
                (folder / "batches.jsonl").write_bytes(hs.encode(batches))
                (folder / "summary.json").write_text(json.dumps(meta))

            for tag in (hs.CONTROL, *hs.ALTERNATIVES):
                create(tag, 0.5 if tag == "geometry-graph" else 1.0)
            args = (root, root, root, root / "aligned")
            with self.assertRaisesRegex(FileNotFoundError, "original-static"):
                hs.compare(*args)
            create("original-static")
            with self.assertRaisesRegex(FileNotFoundError, "repeat-geometry-graph"):
                hs.compare(*args)
            create("repeat-geometry-graph")
            create("repeat-original-dynamic")
            report = hs.compare(*args)
            self.assertEqual(report["fastest_alternative"], "geometry-graph")
            self.assertEqual(report["original-graph"]["graph_control"], "original-static")
            self.assertEqual(report["original-graph"]["different_control_rows"], 0)
            self.assertEqual(report["original-graph"]["quality"]["changed_digits"], 1)
            self.assertEqual(report["geometry-graph"]["quality"]["changed_digits"], 0)
            self.assertEqual(report["repeat-geometry-graph"]["different_repeat_rows"], 0)
            saved = scorer.read_rows(root / "aligned/geometry-graph.jsonl")
            self.assertEqual([r["id"] for r in saved], ids)
            self.assertTrue(all("ref" not in row for row in saved))
            self.assertEqual(scorer.read_rows(root / "aligned/original-graph.jsonl")[0]["raw_hyp"], " 12 ")


if __name__ == "__main__":
    unittest.main()
