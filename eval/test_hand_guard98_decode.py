"""No lab paths. Exercise the complete search and receipt checks on invented inputs."""
from copy import deepcopy
from hashlib import sha256
import unittest

import numpy as np

from . import hand_guard98_decode as d


class Search(unittest.TestCase):
    def test_every_width_and_mode(self):
        gen = np.random.default_rng(98)
        lm = d.beam.CharacterLM([bytes([1, 2, 2, 4, 2]), bytes([2, 2, 4, 1, 3]), bytes([160, 161, 162, 163])])
        priors = d.unweighted(), d.engine.Prior(lm)
        with d.engine.compiled() as (lib, _):
            for width in d.obs.WIDTHS:
                block = gen.standard_normal((2, 3, width//4, 165), dtype=np.float32)
                block[1] = -80
                block[1, :, :, 1:3] = 20
                block[1, :, 1::3, 0] = 21
                with self.subTest(width=width):
                    expected = [d.obs.old.one(x, lm) for x in block]
                    self.assertEqual(d.compiled_paths(lib, block, priors), expected)
                    self.assertEqual(set(expected[0]), set(d.obs.replay.KEYS))
            block[0, 0, -1, -1] = np.inf
            with self.assertRaises(ValueError):
                d.compiled_paths(lib, block, priors)

    def test_marker_and_slot_checks(self):
        rows = [dict(bucket=512, slot=0, raw={k:[1, 2] for k in d.obs.replay.KEYS})]
        runs = {}
        for tag in d.obs.TAGS:
            raw = d.obs.previous.predictions(rows, "logical-"+tag[-4:])
            runs[tag] = dict(files={"predictions.jsonl":sha256(raw).hexdigest()})
        self.assertEqual(sum(d.markers(rows, runs, {512:1}).values()), 0)
        for key, new in (("beam", [1]*65), ("logical-1217", [2, 1]), ("beam_lm", [False])):
            bad = deepcopy(rows)
            bad[0]["raw"][key] = new
            with self.assertRaises(ValueError):
                d.markers(bad, runs, {512:1})
        with self.assertRaises(ValueError):
            d.markers(rows, runs, {768:1})

    def test_resource_checks(self):
        plan = {512:33, 1280:1}
        record = dict(prep_seconds=.1, load_seconds=.2, warmup_seconds=.5, elapsed_seconds=6.,
                      start="2026-12-18T00:00:01+00:00", max_rss_kib=42, probe_sha256="7"*64, malformed=0,
                      batches=[dict(width=w, n=n, seconds=1., copy_seconds=.2)
                               for w,n in ((512,32), (512,1), (1280,1))])
        self.assertEqual(d.times(record, plan)[0]["forward"], 3.)
        for k, value in (("elapsed_seconds", 3.1), ("start","2026-12-18T00:00:01"),
                         ("probe_sha256","a"), ("malformed",True), ("batches",record["batches"][::-1]),
                         ("max_rss_kib",0), ("load_seconds", float("nan"))):
            with self.subTest(field=k), self.assertRaises(ValueError):
                d.times(dict(record, **{k:value}), plan)
        record["batches"][1]["n"] = True
        with self.assertRaises(ValueError):
            d.times(record, plan)


if __name__ == "__main__":
    unittest.main()
