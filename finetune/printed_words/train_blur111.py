"""Fit the unchanged printed-word recipe on the original stage or on its half-blurred copy, with a planned seed.

Only the stage and the seed differ between fits. See results/BLUR111-PROTOCOL.md.
"""
import argparse
import json
import os
from pathlib import Path

from ink import digest, require
import scratch_data as data
import train_scratch as recipe

SEEDS = (1217, 1218, 1219)
STAGES = {
    "control": ("3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a",
                "9c469a6d82cf938019f365e9f7ef7cce5ae8a3b2a300af9c642180b0455438c8"),
    "blur": ("c33010e7efa6748c5fdca1855efc9eec8efeae6e60bcfb11d1a4323989865d8f",
             "05d3abc69d21e6352abd71c9f7e6066aaf2de3bdc05ed106038abbec7393e9fa"),
}
PINS = {
    "train_scratch.py": "d6b9251385cc4eb1d2cedc5b955a66abbecc371ee063d3b87661307583fc77a2",
    "scratch_data.py": "c58d6207329d985549f2e4417a9929efcf0564b1e768fd58d30617e8e0c9ce86",
    "supplement.py": "9caa9af1077035b8e024d58a41604ed497d7e2da8f0e1d37bd1429bf95eda3f2",
    "scratch_net.py": "cb7b878c036c4cd407e60c594684d551213c8ea8a7a3c78fac44c5075799d1cd",
    "ink.py": "bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172",
}


def plan(arm, seed, root, added, out):
    """The frozen recipe's own arguments for one planned fit."""
    require(arm in STAGES and seed in SEEDS, "Use a planned arm and seed")
    words, extra = STAGES[arm]
    return argparse.Namespace(root=root, out=out, expected=words, epochs=20, boundary_epochs=6, batch=192, lr=.0015,
                              extension="syllables", added=[str(added), extra])


def run(args):
    here = Path(__file__).resolve().parent
    require(all(digest(here / name) == pin for name, pin in PINS.items()), "Changed training code")
    require(data.FULL == STAGES["control"][0], "Unexpected original stage")
    settings = plan(args.arm, args.seed, args.root, args.added, args.out)
    recipe.SEED = args.seed
    # The unchanged loader accepts exactly one full stage. For a blur fit that is the blurred copy.
    data.FULL = settings.expected
    recipe.run(settings)
    with (args.out / "arm.json").open("x") as stream:
        print(json.dumps(dict(arm=args.arm, seed=args.seed, stage=settings.expected, supplement=settings.added[1],
                              wrapper_sha256=digest(Path(__file__))), sort_keys=True), file=stream)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--arm", choices=sorted(STAGES), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    for key in ("root", "added", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
