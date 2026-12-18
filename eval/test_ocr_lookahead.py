"""Independent CPU timing, parity and coverage checks on invented measurements."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import ocr_lookahead as study

runner = study.runner


def example(mode="lookahead"):
    base = dict(ready_wait=.125, hash=.125, submit=.03125, h2d=.03125, generate=.5,
                d2h=.0625, next_wait=.0625, decode=.0625, seconds=1.,
                prepare=.0625, prep_start=.03125, prep_end=.09375, prep_bytes=12, prep_sha256="1"*64,
                overlap=0., generation_overlap=0.)
    rows = [base.copy(), dict(base, prep_sha256="2"*64, prep_start=1.03125, prep_end=1.09375)]
    if mode == "lookahead":
        rows[0].update(overlap=.59375, generation_overlap=.5)
        rows[1].update(prepare=.625, prep_start=.25, prep_end=.875)
    timings = [dict(seconds=1., generate_seconds=.5) for _ in rows]
    meta = dict(warmup=timings[0].copy(), greedy_experiment=dict(span_seconds=2.))
    proof = dict(runner.aggregate(rows, 2.), strategy=mode, runner_sha256=study.SCRIPT, workers=1,
                 warmup=base, batches=rows)
    return proof, mode, meta, timings


class LookaheadTest(unittest.TestCase):
    def test_same_inputs_and_inclusive_timer(self):
        serial = example("serial")
        ahead = example()
        self.assertEqual(study.pipeline(*serial), study.pipeline(*ahead))
        self.assertEqual(ahead[0]["hash_adjusted_seconds"], 1.75)
        self.assertEqual(ahead[0]["stages"]["prepare"], dict(total=.6875, p50=.34375, p95=.625))
        self.assertEqual(ahead[0]["stages"]["overlap"]["p95"], .59375)

    def test_changed_start_end_and_impossible_overlap(self):
        for i, edits in ((0, dict(ready_wait=.12)), (0, dict(overlap=.6)), (0, dict(generation_overlap=0.)),
                         (1, dict(prep_start=.125, prep_end=.75)), (1, dict(prep_start=.375, prep_end=1.)),
                         (1, dict(generation_overlap=.2)), (1, dict(prepare=1.)),
                         (1, dict(hash=float("nan"))), (1, dict(prep_bytes=0))):
            proof, mode, meta, timings = example()
            proof["batches"][i].update(edits)
            with self.subTest(i=i, edits=edits), self.assertRaises(ValueError):
                study.schedule(proof["batches"], timings, mode)
        proof, mode, meta, timings = example("serial")
        proof["batches"][0]["overlap"] = .01
        with self.assertRaises(ValueError):
            study.schedule(proof["batches"], timings, mode)

    def test_changed_summary_or_warmup(self):
        for k, v in (("workers", 2), ("runner_sha256", "x"), ("hash_adjusted_seconds", 2.),
                     ("fill_seconds", 0), ("stages", {})):
            args = example()
            args[0][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                study.pipeline(*args)
        args = example()
        args[0]["warmup"]["prep_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            study.pipeline(*args)

    def test_threads_with_actual_runner_clock(self):
        def prepare(proc, group):
            return NS(input_ids=NS(shape=(len(group), 4))), [4]*len(group)

        def device(x):
            n = x.input_ids.shape[0]
            return perf_counter(), perf_counter(), [[6, 2]]*n, (512, (2, 2, 2), 0, 1)

        with (patch.object(runner, "prepare", prepare), patch.object(runner, "fingerprint", return_value=("f"*64,64)),
              ThreadPoolExecutor(max_workers=1) as pool):
            for mode in study.MODES:
                proc = NS(decode=lambda *a, **kw: "x")
                groups = [[1,2], [3,4], [5]]
                _, timings, _, stages, clock = runner.execute(groups, pool, proc, device, mode == "lookahead")
                duration = study.schedule(stages, timings, mode)
                self.assertAlmostEqual(duration, clock["span_seconds"])
                self.assertEqual(study.distribution(stages), runner.aggregate(stages, duration)["stages"])

    def test_ratios_pool_elapsed_time_and_keep_directions(self):
        def trial(x):
            return dict(seconds=x, hash_adjusted_seconds=x-.5, generate_seconds=x/2)
        serial = [trial(t) for t in (1,2,3,4,5,6)]
        ahead = [trial(t) for t in (1,1,2,2,4,4)]
        ratio = study.comparison(serial, ahead)["seconds"]
        self.assertEqual(ratio["faster_pairs"], 5)
        self.assertEqual(ratio["pooled_ratio"], 21/14)
        self.assertEqual((ratio["serial_first"], ratio["lookahead_first"]), (9/7,12/7))
        with self.assertRaises(ValueError):
            study.comparison(serial[:-1], ahead)

    def test_every_pair_including_last_controls_parity(self):
        origin = datetime(2026, 12, 17, tzinfo=timezone.utc)
        for failure in (None, "predictions_identical", "padded_ids_identical", "inputs"):
            calls = []

            def load(folder, mode, *args):
                calls.append(mode)
                i = len(calls)
                keys = ["k", "k"]
                checks = dict(predictions_identical=True, padded_ids_identical=True)
                if i == 12 and failure:
                    if failure == "inputs":
                        keys[-1] = "bad"
                    else:
                        checks[failure] = False
                report = dict(versus_archive=checks, seconds=1, hash_adjusted_seconds=.9, generate_seconds=.8)
                times = [origin+timedelta(seconds=i*3+j) for j in range(3)]
                return report, [], keys, times

            with (patch.object(study.prior.ocr_offsets, "data", return_value=([], [], 8, NS(revision="fake"))),
                  patch.object(study, "archive", return_value=(None,origin)), patch.object(study, "load", load),
                  patch.object(study, "summarize", return_value={})):
                output = study.panel(Path("."), Path("."), "bn")
            self.assertEqual(calls, ["serial", "lookahead", "lookahead", "serial"]*3)
            self.assertEqual(output["all_exact"], failure is None)
            self.assertEqual(output["comparison"] is None, failure is not None)


if __name__ == "__main__":
    unittest.main()
