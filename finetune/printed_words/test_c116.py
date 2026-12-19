"""Checks for the C116 wrapper. They need the training environment."""
import importlib.util
from pathlib import Path
import unittest

from ink import digest

TORCH = importlib.util.find_spec("torch") is not None

SYLLABLES_ORIGINAL = "9c469a6d82cf938019f365e9f7ef7cce5ae8a3b2a300af9c642180b0455438c8"
SYLLABLES_BLURRED = "05d3abc69d21e6352abd71c9f7e6066aaf2de3bdc05ed106038abbec7393e9fa"


@unittest.skipUnless(TORCH, "needs the training environment")
class Wrapper(unittest.TestCase):
    def test_the_wrapper_repoints_stages_and_seeds_and_nothing_else(self):
        import scratch_data
        import train_blur111 as earlier
        import train_c116 as train
        self.assertEqual(train.SEEDS, (1223, 1224, 1225))
        self.assertFalse(set(train.SEEDS) & set(earlier.SEEDS))
        self.assertEqual(digest(Path(earlier.__file__)), train.PIN)
        # The words stages are the new C116 ones; the syllable stages are Blur 111's.
        self.assertEqual(train.STAGES["control"], (train.C116_WORDS, SYLLABLES_ORIGINAL))
        self.assertEqual(train.STAGES["blur"], (train.C116_BLAIR, SYLLABLES_BLURRED))
        self.assertNotEqual(train.C116_WORDS, earlier.STAGES["control"][0])
        self.assertNotEqual(train.C116_BLAIR, earlier.STAGES["blur"][0])
        self.assertEqual(SYLLABLES_ORIGINAL, earlier.STAGES["control"][1])
        self.assertEqual(SYLLABLES_BLURRED, earlier.STAGES["blur"][1])
        # Repoint exactly as run() does; the plan must then use the C116 stages.
        saved = (earlier.SEEDS, earlier.STAGES, scratch_data.FULL)
        try:
            earlier.SEEDS = train.SEEDS
            earlier.STAGES = train.STAGES
            scratch_data.FULL = train.C116_WORDS
            self.assertEqual(scratch_data.FULL, earlier.STAGES["control"][0])
            control = vars(earlier.plan("control", 1223, Path("/d"), Path("/e"), Path("/o")))
            blur = vars(earlier.plan("blur", 1224, Path("/d"), Path("/e"), Path("/o")))
            self.assertEqual(control["expected"], train.C116_WORDS)
            self.assertEqual(blur["expected"], train.C116_BLAIR)
            self.assertEqual(control["added"], ["/e", SYLLABLES_ORIGINAL])
            self.assertEqual(blur["added"], ["/e", SYLLABLES_BLURRED])
            self.assertEqual(control["epochs"], 20)
            self.assertEqual(control["batch"], 192)
            with self.assertRaises(ValueError):
                earlier.plan("control", 1220, Path("/d"), Path("/e"), Path("/o"))
        finally:
            earlier.SEEDS, earlier.STAGES, scratch_data.FULL = saved

    def test_the_wrapper_repoints_the_word_exclusion_pin(self):
        import argparse
        import supplement
        import train_c116 as train
        self.assertRegex(train.C116_WORD_DENY, "^[0-9a-f]{64}$")
        self.assertNotEqual(train.C116_WORD_DENY, supplement.WORD_DENY)
        import scratch_data
        import train_blur111 as earlier
        saved = (supplement.WORD_DENY, earlier.SEEDS, earlier.STAGES, scratch_data.FULL)
        calls, seen = [], None
        real_run = earlier.run
        try:
            earlier.run = lambda args: calls.append(args)
            train.run(argparse.Namespace(arm="control", seed=1223, root=Path("/d"),
                                         added=Path("/e"), out=Path("/o")))
            seen = supplement.WORD_DENY
        finally:
            earlier.run = real_run
            supplement.WORD_DENY, earlier.SEEDS, earlier.STAGES, scratch_data.FULL = saved
        self.assertEqual([a.arm for a in calls], ["control"])
        self.assertEqual(seen, train.C116_WORD_DENY)


if __name__ == "__main__":
    unittest.main()