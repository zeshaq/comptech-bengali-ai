"""Checks for the two thin Sharp 113 wrappers. They need the training environment."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from ink import digest

TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH, "needs the training environment")
class Wrappers(unittest.TestCase):
    def test_the_trainer_adds_three_seeds_and_changes_nothing_else(self):
        import train_blur111 as earlier
        import train_sharp113 as train
        self.assertEqual(train.SEEDS, (1220, 1221, 1222))
        self.assertFalse(set(train.SEEDS) & set(earlier.SEEDS))
        self.assertEqual(digest(Path(earlier.__file__)), train.PIN)
        before = {arm: vars(earlier.plan(arm, 1217, Path("/d"), Path("/e"), Path("/o"))) for arm in earlier.STAGES}
        saved = earlier.SEEDS
        try:
            earlier.SEEDS = train.SEEDS
            for arm in earlier.STAGES:
                for seed in train.SEEDS:
                    self.assertEqual(vars(earlier.plan(arm, seed, Path("/d"), Path("/e"), Path("/o"))), before[arm])
            with self.assertRaises(ValueError):
                earlier.plan("blur", 1223, Path("/d"), Path("/e"), Path("/o"))
        finally:
            earlier.SEEDS = saved

    def test_the_observer_accepts_only_a_fit_listed_in_the_pinned_lock(self):
        import observe_sharp113 as observe
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        lock = folder / "models.lock"
        lock.write_text(json.dumps(dict(version="sharp113-models-1", models={
            "blur-1221": dict(model_sha256="a" * 64), "control-1217": dict(model_sha256="c" * 64)})))
        pin = digest(lock)
        observe.listed(lock, pin, "blur-1221", "a" * 64)
        observe.listed(lock, pin, "control-1217", "c" * 64)
        for bad in ((lock, "0" * 64, "blur-1221", "a" * 64), (lock, pin, "blur-1221", "b" * 64),
                    (lock, pin, "control-1221", "a" * 64), (lock, pin, "syllable-27", "a" * 64),
                    (lock, pin, "blur-1223", "a" * 64)):
            with self.assertRaises(ValueError):
                observe.listed(*bad)
        other = folder / "other.lock"
        other.write_text(json.dumps(dict(version="blur111-models-1", models={"blur-1221": dict(model_sha256="a" * 64)})))
        with self.assertRaises(ValueError):
            observe.listed(other, digest(other), "blur-1221", "a" * 64)
        self.assertEqual((observe.frozen.TAG, observe.frozen.BATCH), ("syllable-27", 32))


if __name__ == "__main__":
    unittest.main()
