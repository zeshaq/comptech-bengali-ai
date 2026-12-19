"""Build the C116 printed-words stage with same-shape capitals and small letters.

The augmentation is backward-compatible: vocabulary.Labels keeps its 7:2:1 base mix
unless an augment config is passed, so no existing stage, panel or study is disturbed.
See results/C116-PROTOCOL.md.
"""
import argparse
import json
import os
from pathlib import Path

import render
import vocabulary as vocab

# English words: 40% lower case, 30% title, 30% upper -> 60% capitals, where the base
# mix gave three in ten. Same-shape-letter words are drawn twice as often, so the
# same-shape letters appear at least as often as any other letter in both case forms.
# The lower-case share falls from 70% to 40%, so the absolute rate of same-shape small
# forms drops below the base mix (about 0.65x its count in a direct Labels test); protocol
# constraint 3 is met on its guardrail reading — the reader still sees both cases of each
# letter — and the report states the measured rates. The mix and oversample were fixed
# before any fit.
AUGMENT = {"mix": (4, 3, 3), "oversample": 2}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    result = render.prepare(options.destination, options.smoke, augment=AUGMENT)
    sidecar = {"augment": {"mix": list(AUGMENT["mix"]), "oversample": AUGMENT["oversample"]},
               "same_shape": sorted(vocab.SAME_SHAPE),
               "builder_sha256": render.digest(Path(__file__))}
    (options.destination / "c116_augment.json").write_text(
        json.dumps(sidecar, sort_keys=True) + "\n", encoding="utf-8")
    for name, summary in result["splits"].items():
        print(name, summary["images"], summary["words"], summary["manifest_sha256"])


if __name__ == "__main__":
    main()