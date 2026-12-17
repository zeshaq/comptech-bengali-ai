import unittest

import benchmark_lines as bench


class ClockTest(unittest.TestCase):
    def test_overlapping_worker_time(self):
        profile = dict(mode="prefetch", n=33, workers=1, lookahead_batches=1, batch=32,
                       ink_sha256=bench.line_pipeline.INK, script_sha256=bench.PIPELINE,
                       order_sha256="order", seconds=1., lines_s=33, batch_seconds=[.7, .3],
                       prepare_seconds=.9, wait_seconds=.1, observe_seconds=.8, fill_seconds=.07,
                       drain_seconds=.01, initial_peak_process_rss_kib=34, peak_process_rss_kib=40)
        bench.check_profile(profile, "prefetch", 33, "order")
        for changed in (dict(seconds=2), dict(batch_seconds=[1.]), dict(order_sha256="new"),
                        dict(workers=True), dict(lookahead_batches=2), dict(initial_peak_process_rss_kib=42),
                        dict(fill_seconds=.2), dict(wait_seconds=.3), dict(prepare_seconds=float("nan"))):
            with self.assertRaises(ValueError):
                bench.check_profile(dict(profile, **changed), "prefetch", 33, "order")
        with self.assertRaises(ValueError):
            bench.check_profile(profile, "contexts", 33, "order")
        self.assertEqual(bench.ORDER, ("serial", "prefetch", "contexts", "contexts", "prefetch", "serial"))
