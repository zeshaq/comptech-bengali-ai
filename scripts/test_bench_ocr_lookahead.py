"""CPU-only synthetic tests for the bounded serial and lookahead schedules."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from time import perf_counter
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import bench_ocr_lookahead as trial

try:
    import torch
except ImportError:
    torch = None


class PipelineTests(unittest.TestCase):
    def simulate(self, ahead, groups):
        owner = get_ident()
        workers, jobs, calls, decoded = set(), [], [], []
        entered = [Event() for _ in groups]
        release = [Event() for _ in groups]
        finished = [Event() for _ in groups]

        def prepare(proc, group):
            workers.add(get_ident())
            self.assertNotEqual(get_ident(), owner)
            i = len(jobs)
            jobs.append(i)
            entered[i].set()
            if i and ahead:
                self.assertTrue(release[i].wait(3))
            finished[i].set()
            return NS(index=i, input_ids=NS(shape=(len(group), 9))), [9]*len(group)

        def fingerprint(x):
            self.assertEqual(get_ident(), owner)
            self.assertEqual(len(jobs), x.index+1)
            self.assertTrue(finished[x.index].is_set())
            return str(x.index), 100

        def device(x):
            self.assertEqual(get_ident(), owner)
            self.assertEqual(len(calls), x.index)
            i = x.index
            calls.append(i)
            start = perf_counter()
            if i+1 < len(groups):
                if ahead:
                    self.assertTrue(entered[i+1].wait(3))
                    release[i+1].set()
                    self.assertTrue(finished[i+1].wait(3))
                self.assertEqual(len(jobs), i+1+int(ahead))
            ids = [[5+i, 2] for _ in groups[i]]
            return start, perf_counter(), ids, (512, (2, 2, 2), 0, 1)

        def decode(ids, skip_special_tokens):
            self.assertTrue(skip_special_tokens)
            self.assertEqual(get_ident(), owner)
            self.assertTrue(all(finished[j].is_set() for j in jobs))
            decoded.append(ids[0])
            return str(ids[0])

        with (patch.object(trial, "prepare", prepare), patch.object(trial, "fingerprint", fingerprint),
              ThreadPoolExecutor(max_workers=1) as pool):
            result = trial.execute(groups, pool, NS(decode=decode), device, ahead)
        self.assertEqual(len(workers), 1)
        self.assertEqual(jobs, list(range(len(groups))))
        self.assertEqual(calls, jobs)
        self.assertEqual(decoded, [5+i for i, g in enumerate(groups) for _ in g])
        return result

    def test_serial_and_overlap_differ_only_in_schedule(self):
        groups = [[1, 2], [3, 4], [5]]
        original, pipeline = [self.simulate(mode, groups) for mode in (False, True)]
        self.assertEqual(original[0], pipeline[0])
        self.assertEqual(original[2], pipeline[2])
        self.assertEqual([t["n"] for t in original[1]], [2, 2, 1])
        for ahead, result in enumerate((original, pipeline)):
            rows, timings, trace, stages, clocks = result
            self.assertEqual([s["prep_sha256"] for s in stages], ["0", "1", "2"])
            self.assertEqual([s["generation_overlap"] > 0 for s in stages], [bool(ahead)]*2 + [False])
            for record, batch in zip(stages, timings, strict=True):
                self.assertEqual(record["generate"], batch["generate_seconds"])
                self.assertAlmostEqual(record["seconds"], sum(record[k] for k in
                    ("ready_wait", "hash", "submit", "h2d", "generate", "d2h", "next_wait", "decode")))
            report = trial.aggregate(stages, clocks["span_seconds"])
            self.assertEqual(report["fill_seconds"], stages[0]["ready_wait"])
            self.assertEqual(report["drain_seconds"], stages[-1]["seconds"]-stages[-1]["ready_wait"])
            self.assertAlmostEqual(report["hash_adjusted_seconds"],
                                   sum(s["seconds"]-s["hash"] for s in stages))
            with self.assertRaises(ValueError):
                trial.aggregate(stages, clocks["span_seconds"]+1)

    def test_single_batch_uses_no_lookahead(self):
        result = self.simulate(True, [[1]])
        self.assertEqual(result[3][0]["overlap"], 0)
        self.assertEqual(result[1][0]["n"], 1)

    def test_failure_in_next_job_is_propagated_before_decode(self):
        def prepare(proc, group):
            if group == [2]:
                raise RuntimeError("worker failed")
            return NS(input_ids=NS(shape=(1, 9))), [9]

        with (patch.object(trial, "prepare", prepare), patch.object(trial, "fingerprint", return_value=("x", 0)),
              ThreadPoolExecutor(max_workers=1) as pool, self.assertRaisesRegex(RuntimeError, "worker failed")):
            trial.execute([[1], [2]], pool, None, lambda x: (0, 0, [[2]], None), True)

    def test_overlap_is_an_intersection(self):
        self.assertEqual(trial.overlap(None, 2, 5), 0.)
        self.assertEqual(trial.overlap((0, 1), 2, 5), 0.)
        self.assertEqual(trial.overlap((1, 4), 2, 5), 2.)
        self.assertEqual(trial.overlap((3, 7), 2, 5), 2.)


@unittest.skipUnless(torch is not None, "Uses the installed Torch wheel on CPU")
class FingerprintTests(unittest.TestCase):
    def test_exact_bytes_shapes_strides_and_dtype(self):
        x = torch.ones((2, 2), dtype=torch.bfloat16)
        mask = torch.ones((2, 2), dtype=torch.bool)
        first = trial.fingerprint(dict(x=x, mask=mask))
        self.assertEqual(first[1], 12)
        self.assertEqual(first, trial.fingerprint(dict(mask=mask, x=x.clone())))
        for other in (x.t(), x.flatten(), x.view(torch.int16), x*2):
            self.assertNotEqual(first, trial.fingerprint(dict(mask=mask, x=other)))
        self.assertNotEqual(first, trial.fingerprint(dict(mask=mask, y=x)))
        with self.assertRaises(ValueError):
            trial.fingerprint(dict(x=torch.ones(3, requires_grad=True)))


if __name__ == "__main__":
    unittest.main()
