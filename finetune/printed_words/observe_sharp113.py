"""Blind observations from one of the twelve Sharp 113 fits, through the unchanged syllable-27 observer.

The fit must be listed in a model lock whose digest the caller supplies. See results/SHARP113-PROTOCOL.md.
"""
import argparse
import json
import os
from pathlib import Path
import re

from ink import digest, require
import observe_confidence as frozen

TAG = "(control|blur)-12(1[789]|2[012])"


def listed(lock, pin, tag, model):
    """Whether the lock, fixed after training and before any reading, names this fit with these weights."""
    require(re.fullmatch("[0-9a-f]{64}", pin) and not lock.is_symlink() and digest(lock) == pin, "Changed model lock")
    info = json.loads(lock.read_bytes())
    require(info.get("version") == "sharp113-models-1" and re.fullmatch(TAG, tag)
            and info["models"].get(tag, {}).get("model_sha256") == model, "Unlisted fit")


def run(args):
    listed(args.lock, args.pin, args.tag, args.model_sha256)
    # The frozen observer checks one tag and one checkpoint. Point both at the listed fit and change nothing else.
    frozen.TAG, frozen.MODEL = args.tag, args.model_sha256
    frozen.run(args)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("model", "input", "out", "lock"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("tag", "model-sha256", "input-sha256", "pin"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch", type=int, default=frozen.BATCH)
    run(parser.parse_args())
