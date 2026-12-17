from copy import deepcopy
import unittest

import spacing_trial as s


class SpacingTest(unittest.TestCase):
    def test_relative_replay_uses_signed_raw_logit(self):
        row = dict(extent=[1, 1, 75, 21], gaps=[[36, 43, 1.]])
        data = {key: [deepcopy(row)] for key in ("parent", "narrow", "relative")}
        data["narrow"][0]["gaps"][0][-1] = -4.
        s.verify_routes(data)
        data["relative"][0]["gaps"][0][-1] = .8
        with self.assertRaisesRegex(ValueError, "differs"):
            s.verify_routes(data)

    def test_uneven_comparisons_exclude_double_and_single(self):
        refs = [dict(words=[{}]*n, spacing=key, tone="strong") for n, key in
                ((1, "regular"), (2, "regular"), (3, "regular"), (3, "uneven"))]
        scores = [(dict(images=1, positive=1, gold=len(row["words"])), []) for row in refs]
        out = s.strata(refs, scores)
        self.assertEqual(out["paired/regular"]["gold"], 3)
        self.assertEqual(out["paired/uneven"]["gold"], 3)
        self.assertEqual(out["multi/regular"]["gold"], 5)
        self.assertEqual(out["length/1"]["gold"], 1)

    def test_summary_fields_and_checkpoint_binding(self):
        cfg = dict(images=32, inputs_sha256="input")
        p = dict(mode="prefetch", n=32, workers=1, lookahead_batches=1, batch=32,
                 ink_sha256=s.SOURCES["ink.py"], script_sha256=s.SOURCES["line_pipeline.py"],
                 order_sha256="order", seconds=1., lines_s=32, batch_seconds=[1.],
                 prepare_seconds=.9, wait_seconds=.1, observe_seconds=.8, fill_seconds=.1,
                 drain_seconds=.01, initial_peak_process_rss_kib=34, peak_process_rss_kib=40)
        from unittest.mock import patch
        with patch.object(s, "DEVICE", s.digest(b"gpu")):
            for arm in s.ARMS:
                info = dict(s.settings(arm, "fit", cfg), gpu="gpu", profile=p, seconds=1., lines_s=32,
                            setup_seconds=.1, peak_allocated_mib=1., peak_reserved_mib=2., batch_p50=1., batch_p95=1.)
                s.check_summary(info, arm, "fit", cfg, "order")
                for change in (dict(input_sha256="other"), dict(profile=dict(p, order_sha256="wrong")),
                               dict(narrow={}), dict(learned={}), dict(batch_p95=.9), dict(cut_threshold=False),
                               dict(mask="other"), dict(gpu="wrong")):
                    with self.assertRaises(ValueError):
                        s.check_summary(dict(info, **change), arm, "fit", cfg, "order")
                with self.assertRaises(ValueError):
                    s.check_summary(info, arm, "test", cfg, "order")
