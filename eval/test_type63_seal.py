from copy import deepcopy
import unittest

if __package__:
    from . import type63_seal as seal
else:
    import type63_seal as seal


class FitReceipt(unittest.TestCase):
    def setUp(self):
        self.meta = dict(order_sha256="a"*64, alphabet="01A")
        self.scripts = {"train_type63.py": seal.TRAIN}
        self.hashes = {seal.runs.FILES[0]: "b"*64}
        self.report = dict(
            seal.previous.EXPECTED, seed=1217, arm="noto", supplement=seal.EXTRA,
            stage=seal.sha256((seal.previous.REPLAY+"/"+seal.EXTRA+"/noto").encode()).hexdigest(),
            pair_order=self.meta["order_sha256"], alphabet=self.meta["alphabet"],
            weight_sha256=seal.WEIGHTS, model_sha256="b"*64, scripts=self.scripts, cudnn=91002,
            rng_sha256=seal.STREAMS[1217][0], order_sha256=seal.STREAMS[1217][1], reader_sha256="c"*64,
            peak_allocated_mib=1, peak_reserved_mib=2, staging_seconds=1, fit_seconds=7, total_seconds=9,
            timestamp="2026-12-17T18:00:00+00:00",
            recognition=[dict(epoch=i, steps=i*448, loss=.5, unweighted_ctc=.6, seconds=1., words_per_second=86016.)
                         for i in range(1, 7)])
        self.cfg = deepcopy({k: v for k, v in self.report.items() if k not in seal.DETAILS})

    def verify(self):
        return seal.verify("noto-1217", self.meta, self.scripts, self.cfg, self.report, self.hashes)

    def test_stream(self):
        self.assertGreater(self.verify(), 0)
        self.report["rng_sha256"] = seal.STREAMS[1219][0]
        with self.assertRaises(ValueError):
            self.verify()

    def test_report(self):
        self.cfg["seed"] = 1219
        with self.assertRaises(ValueError):
            self.verify()
        self.cfg["seed"] = 1217
        self.report["recognition"][-1]["steps"] -= 1
        with self.assertRaises(ValueError):
            self.verify()

    def test_retention(self):
        self.report["coefficient"] = self.cfg["coefficient"] = 0.1
        with self.assertRaises(ValueError):
            self.verify()


if __name__ == "__main__":
    unittest.main()
