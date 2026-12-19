"""Build the blurred copy of the C116 augmented printed-words stage.

The Blur 111 blur recipe in blur111_stage.py is reused unchanged: the same
treatment, the same 0.5-1.2 pixel Gaussian blur on a fixed half of the
training lines, the same output format. That script pins its frozen source
stage, so the C116 stage is registered as a buildable source for this run
only; blur111_stage.py itself is not edited. See results/C116-PROTOCOL.md.
"""
import argparse
import json
import os
from pathlib import Path

import blur111_stage
from ink import digest

SOURCE_KIND = "c116_words"
SOURCE_VERSION = "printed-words-1"


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the C116 augmented words stage")
    parser.add_argument("dest", type=Path, help="a fresh private directory outside Git")
    args = parser.parse_args()
    # Register the C116 stage as a source for this run; the recipe is unchanged.
    blur111_stage.SOURCES[SOURCE_KIND] = (digest(args.source / "summary.json"), SOURCE_VERSION)
    result = blur111_stage.build(args.source, args.dest, SOURCE_KIND)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()