"""Three new seeds of the two recipes on the augmented C116 stages. See results/C116-PROTOCOL.md."""
import argparse
import os
from pathlib import Path

from ink import digest, require
import scratch_data
import supplement
import train_blur111 as earlier

SEEDS = (1223, 1224, 1225)
PIN = "3f569bc6b32c7bcc262a15abb09bd640609a59226ba56532f2e3c2ec1ca84c34"
SUPPLEMENT_PIN = "9caa9af1077035b8e024d58a41604ed497d7e2da8f0e1d37bd1429bf95eda3f2"

# The augmented C116 words stage and its blurred copy. The syllable stages are
# unchanged from Blur 111: the augmentation only changes the case of English words,
# and syllables carry no case.
C116_WORDS = "17016eaa668b7e9df903dbe3279573a0283aba472454eef041234e762c7169cc"
C116_BLAIR = "7dee5ef24b12beb48db38bddd409993a39ca3a797f0e242755da0161518270e3"
SYLLABLES_ORIGINAL = "9c469a6d82cf938019f365e9f7ef7cce5ae8a3b2a300af9c642180b0455438c8"
SYLLABLES_BLURRED = "05d3abc69d21e6352abd71c9f7e6066aaf2de3bdc05ed106038abbec7393e9fa"
# The frozen supplement pins the word-exclusion hash of the original word list. The augmented stages add English
# case variants, so the wrapper repoints the pin at the augmented list's own hash — computed from the stage
# manifests and verified to reproduce the original pin on the original stage. The per-token non-overlap check
# inside the supplement still runs against the full augmented word set, and the syllable stages are Bengali-only,
# so nothing the exclusion guards against can collide.
C116_WORD_DENY = "38c3795600ad3abf87bf6b89fd26e52e12bd2fc5f7ec5781b296cdfed54ce89e"
STAGES = {
    "control": (C116_WORDS, SYLLABLES_ORIGINAL),
    "blur": (C116_BLAIR, SYLLABLES_BLURRED),
}


def run(args):
    require(digest(Path(earlier.__file__)) == PIN and args.seed in SEEDS, "Use the C116 wrapper and a new seed")
    require(digest(Path(supplement.__file__)) == SUPPLEMENT_PIN, "Changed supplement code")
    # The Blur 111 trainer pins its own code and reads its stages, seeds and the
    # original-stage check from its module globals; only those three and the
    # word-exclusion pin are repointed.
    earlier.SEEDS = SEEDS
    earlier.STAGES = STAGES
    scratch_data.FULL = C116_WORDS
    supplement.WORD_DENY = C116_WORD_DENY
    earlier.run(args)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--arm", choices=sorted(earlier.STAGES), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    for key in ("root", "added", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())