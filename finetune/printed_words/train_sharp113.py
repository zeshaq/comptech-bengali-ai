"""Three more seeds of the two Blur 111 recipes, with nothing else changed. See results/SHARP113-PROTOCOL.md."""
import argparse
import os
from pathlib import Path

from ink import digest, require
import train_blur111 as earlier

SEEDS = (1220, 1221, 1222)
PIN = "3f569bc6b32c7bcc262a15abb09bd640609a59226ba56532f2e3c2ec1ca84c34"


def run(args):
    require(digest(Path(earlier.__file__)) == PIN and args.seed in SEEDS, "Use the Blur 111 wrapper and a new seed")
    # The Blur 111 wrapper pins its code and both stages. Only its list of seeds is replaced.
    earlier.SEEDS = SEEDS
    earlier.run(args)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--arm", choices=sorted(earlier.STAGES), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    for key in ("root", "added", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
