"""Exercise the lock and paired-stream requirements without training a model."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import read_retention as reader


class Checkpoints(unittest.TestCase):
    def test_locked_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "fit"
            model.mkdir()
            for file in reader.FILES:
                (model / file).write_text(file)
            state = reader.bundle(model)
            states = {tag: state for tag in reader.TAGS}
            lock = root / "models.lock"
            lock.write_text(json.dumps(states))
            pin = reader.digest(lock)
            with patch.object(reader, "PARENT", state[reader.FILES[0]]):
                self.assertEqual(reader.verify(lock, pin, "both-1218", model), reader.PARENT)
                for changed in (dict(pin="0"*64, tag="both-1218"), dict(pin=pin, tag="both-1216")):
                    with self.assertRaises(ValueError):
                        reader.verify(lock, model=model, **changed)
                (model / "config.json").write_text("changed")
                with self.assertRaises(ValueError):
                    reader.verify(lock, pin, "both-1218", model)
                (model / "extra").touch()
                with self.assertRaises(ValueError):
                    reader.bundle(model)

    def test_balanced_design(self):
        def report(arm, seed):
            scale, coef = reader.ARMS[arm]
            return dict(arm=arm, seed=seed, parent=reader.PARENT, gpu=reader.GPU, batch=192, steps=2304, epochs=6,
                        peak_lr=.00015, boundary_epochs=0, rows=73728, latin_count=9177, protected_count=49152,
                        panel="6de39accd247cf8a333708e9326ad5e4f81421ca4a31258e94a574725c49bafa",
                        initial="0d82cd008c23f7f1b89fa72ef5fb5df00ac5c79caf9831a4b50fd1ad80f55dc0",
                        frozen_cuts="3c279d26e6dcd80bfcb5c1819f88500fc31b8ed9146a996bc407c4d9d963edb7",
                        latin_multiplier=scale, coefficient=coef, temperature=2., torch="2.8.0+cu128", cuda="12.8",
                        scripts={"train_retention.py": reader.TRAIN}, order_sha256=f"{seed:064x}",
                        rng_sha256=f"{seed+100:064x}", recognition=[dict(epoch=e, loss=.01) for e in range(1, 7)])
        data = {f"{a}-{s}": report(a, s) for s in reader.SEEDS for a in reader.ARMS}
        reader.validate(data)
        for key, value in (("order_sha256", "f"*64), ("rng_sha256", "0"*64), ("coefficient", .0),
                           ("recognition", []), ("frozen_cuts", "bad")):
            row = dict(data["both-1218"], **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader.validate(dict(data, **{"both-1218": row}))
        del data["control-1217"]
        with self.assertRaises(ValueError):
            reader.validate(data)
