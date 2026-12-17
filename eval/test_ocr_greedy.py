"""Synthetic traces for the offline greedy CPU verifier."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import ocr_greedy as verifier

UTC = datetime(2026, 12, 17, 9, tzinfo=timezone.utc)


def fixture():
    # Reuse the warmup cache, grow it on the next prompt and shrink on the singleton.
    snapshot = verifier.ocr.bench.MODELS["v1"]
    manifest, rows, batches, traces = [], [], [], []
    for width, ids, capacity, issued, polls, captures, replays in (
            (10, [[2, 0, 0, 0], [7, 7, 7, 2]], 512, 5, 2, 0, 4),
            (300, [[3, 2, 0], [1, 1, 2]], 555, 5, 2, 1, 2),
            (11, [[3]*256], 512, 256, 65, 1, 253)):
        for seq in ids:
            ref = dict(id=str(len(rows)))
            manifest.append(ref)
            rows.append(dict(ref, engine=snapshot.repo, revision=snapshot.revision, raw_hyp=" ", hyp="",
                             prompt_tokens=width, truncated=2 not in seq, tokens=seq.index(2)+1 if 2 in seq else 256))
        timing = dict(n=len(ids), padded_input_width=width, tokens=sum(x["tokens"] for x in rows[-len(ids):]),
                      seconds=.05, generate_seconds=.04)
        batches.append(timing)
        progress = (len(ids[0]), issued, polls)
        traces.append(verifier.runner.batch_report(ids, timing, capacity, progress, captures, replays, 4))
    totals = {k: sum(x[k] for x in traces) for k in verifier.COUNTS}
    proof = dict(strategy="greedy", poll=4, runner_sha256=verifier.SCRIPT, sources=verifier.runner.PINS,
                 warmup=dict(traces[0], eager=2, captures=1, replays=2), batches=traces, measured=totals,
                 span_seconds=.5, start_utc=(UTC+timedelta(seconds=1)).isoformat(),
                 end_utc=(UTC+timedelta(seconds=1.5)).isoformat())
    meta = dict(verifier.ocr.bench.summarize(batches), repo=snapshot.repo, revision=snapshot.revision, seed=42,
                batch_size=2, timestamp=UTC.isoformat(), warmup=batches[0], load_seconds=.5,
                peak_allocated_mib=4200., peak_reserved_mib=4400., empty=5, truncated=1, gpu_uuid="fake",
                torch="2.8.0+cu128", transformers="5.14.1", cuda="12.8", gpu="NVIDIA L40S",
                text_attention="sdpa", vision_attention="sdpa", mrope_section=[16,24,24],
                dtype="torch.bfloat16", prompt="OCR:", decode=verifier.ocr.bench.DECODE,
                input_sha256=verifier.digest(verifier.pack(manifest)), script_sha256=verifier.ocr.UNTRIMMED,
                greedy_experiment=proof, decode_experiment=dict(strategy="greedy", cache_floor=512,
                    script_sha256=verifier.SCRIPT, captures=3, replays=261))
    return meta, rows, batches, manifest, 2, snapshot


class TraceTests(unittest.TestCase):
    def test_growth_short_batch_and_no_eos(self):
        sample = fixture()
        verifier.predictions(*sample)
        meta, rows, batches = sample[:3]
        counts, ids, _ = verifier.trace(meta, batches, rows, "p4")
        self.assertEqual((counts["visible_steps"], counts["issued_steps"], counts["completion_polls"]), (263,266,69))
        self.assertEqual((counts["replays"], counts["captures"], counts["eager"]), (259,2,4))
        self.assertEqual((counts["pad_slots"], counts["tail_slots"]), (4,6))
        self.assertEqual(ids[0], ids[1])

    def test_tampering_detected(self):
        for k in ("cache_capacity", "visible_steps", "issued_steps", "tokens", "pad_slots", "tail_steps",
                  "tail_slots", "eager", "captures", "replays", "completion_polls"):
            meta, rows, batches = fixture()[:3]
            meta["greedy_experiment"]["batches"][1][k] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                verifier.trace(meta, batches, rows, "p4")
        for key, value in (("poll", 8), ("span_seconds", 1), ("end_utc", UTC.isoformat()),
                           ("runner_sha256", "x"), ("measured", {})):
            meta, rows, batches = fixture()[:3]
            meta["greedy_experiment"][key] = value
            with self.subTest(k=key), self.assertRaises(ValueError):
                verifier.trace(meta, batches, rows, "p4")
        meta, rows, batches = fixture()[:3]
        meta["greedy_experiment"]["warmup"]["ids_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            verifier.trace(meta, batches, rows, "p4")

    def test_manifest_and_generation_integrity(self):
        for k, value in (("id", "x"), ("hyp", "x"), ("truncated", 1), ("tokens", 0), ("extra", 1)):
            sample = fixture()
            sample[1][0][k] = value
            with self.subTest(k=k), self.assertRaises(ValueError):
                verifier.predictions(*sample)
        with self.assertRaises(ValueError):
            verifier.parse(b'{"n":1,"n":2}')
        with self.assertRaises(ValueError):
            verifier.parse(b'{"seconds":NaN}')

    def test_hash_receipt_and_inventory(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"run"
            folder.mkdir()
            lines = []
            for name in verifier.NAMES:
                raw = name.encode()
                (folder/name).write_bytes(raw)
                lines.append(f"{verifier.digest(raw)}  {name}\n")
            folder.with_suffix(".hashes").write_text("".join(lines))
            self.assertEqual(set(verifier.transferred(folder)[0]), set(verifier.NAMES))
            (folder/"summary.json").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verifier.transferred(folder)

    def test_telemetry_uses_timed_window_and_device(self):
        raw = {"inventory": b"Driver Version: 580.196.07 NVIDIA L40S | 0MiB / 46068MiB |",
               "gpu.csv": b"2026/12/17 09:00:00.000,GPU-FAKE,900,40000,10,80\n"
                          b"2026/12/17 09:00:00.200,GPU-FAKE,100,42000,70,240\n"
                          b"2026/12/17 09:00:00.400,GPU-FAKE,200,41000,80,250\n"
                          b"2026/12/17 09:00:00.600,GPU-FAKE,800,40000,10,80\n"}
        stamps = [UTC+timedelta(seconds=q) for q in (0, .1, .5)]
        with patch.object(verifier, "DEVICE", verifier.device("fake")):
            gpu = verifier.telemetry(raw, stamps, "fake")
            self.assertEqual((gpu["samples"], gpu["peak_used_mib"], gpu["mean_watts"]), (2,200,245))
            self.assertEqual((gpu["minimum_free_mib"], gpu["whole_run_minimum_free_mib"]), (41000,40000))
            for changed in (dict(raw, **{"gpu.csv": raw["gpu.csv"].replace(b"FAKE", b"WRONG", 1)}),
                            dict(raw, **{"gpu.csv": raw["gpu.csv"].splitlines()[0]})):
                with self.assertRaises(ValueError):
                    verifier.telemetry(changed, stamps, "fake")

    def test_reverse_sweeps_and_global_speed_gate(self):
        totals = {k:1 for k in verifier.COUNTS}
        gpu = dict(samples=20, minimum_free_mib=30000, mean_watts=215, peak_watts=300)
        base = dict(sha256={"predictions.jsonl":"same"}, seconds=2, generate_seconds=1,
                    peak_allocated_mib=1, peak_reserved_mib=2, counts=totals, gpu=gpu)
        model = verifier.ocr.bench.MODELS["v1"]
        for mismatch in ("none", "ids", "predictions"):
            calls = []

            def fake_load(folder, mode, *args):
                calls.append(mode)
                rows = [{"raw_hyp":"", "hyp":"", "tokens":1, "truncated":False, "prompt_tokens":20}]
                stamps = [UTC+timedelta(seconds=len(calls)*5+i) for i in range(3)]
                report = deepcopy(base)
                ids = ["warm", "measured"]
                if len(calls) == 6:
                    if mismatch == "ids":
                        ids[1] = "changed"
                    if mismatch == "predictions":
                        report["sha256"]["predictions.jsonl"] = "changed"
                return report, rows, ids, stamps

            with (patch.object(verifier.ocr_offsets, "data", return_value=([], [], 8, model)),
                  patch.object(verifier.ocr_varlen, "quality", return_value=({}, [])),
                  patch.object(verifier, "load", fake_load)):
                result = verifier.panel(Path("."), None, "bn")
            self.assertEqual(calls, ["graph", "p1", "p4", "p8", "p8", "p4", "p1", "graph"])
            self.assertEqual(result["all_exact"], mismatch == "none")
            for pair in result["comparisons"].values():
                self.assertEqual(pair["throughput_ratio"], 1 if mismatch == "none" else None)


if __name__ == "__main__":
    unittest.main()
