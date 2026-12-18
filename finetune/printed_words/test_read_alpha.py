from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import unittest

import read_alpha as study


def samples():
    result = {}
    for i, name in enumerate(study.FITS):
        arm, seed = name.split("-")
        start = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)+timedelta(minutes=i)
        stage = sha256((study.REPLAY+"/"+study.EXTRA+"/"+arm).encode()).hexdigest()
        result[name] = dict(study.EXPECTED, arm=arm, seed=int(seed), stage=stage,
                            scripts={"train_alpha.py":study.TRAIN, "train_retention.py":study.old.TRAIN},
                            reader_sha256=name, order_sha256=seed, rng_sha256=seed, weight_sha256="same",
                            timestamp=start.isoformat(), fit_seconds=40, total_seconds=45,
                            peak_allocated_mib=100, peak_reserved_mib=110,
                            recognition=[dict(epoch=j, steps=j*448, loss=.01, unweighted_ctc=.01,
                                              seconds=6, words_per_second=86016/6) for j in range(1,7)])
    return result


class SixFits(unittest.TestCase):
    def test_unequal_inputs(self):
        valid = samples()
        study.validate(valid)
        for key, value in (("rows",73728), ("steps",2304), ("weight_sha256","other"),
                           ("rng_sha256","changed"), ("order_sha256","changed"),
                           ("recognition",[]), ("frozen_cuts","changed"), ("seed",1218)):
            rows = deepcopy(valid)
            rows["number-1217"][key] = value
            with self.assertRaises(ValueError):
                study.validate(rows)
        del valid["alpha-1217"]
        with self.assertRaises(ValueError):
            study.validate(valid)

    def test_order(self):
        rows = samples()
        rows["alpha-1217"]["timestamp"] = rows["number-1217"]["timestamp"]
        with self.assertRaises(ValueError):
            study.validate(rows)

    def test_trimmed_final_batch(self):
        n = study.SPLITS["fields"][1]
        batch = study.observer.BATCH
        self.assertEqual(divmod(n,batch),(175,16))
