"""Fresh paired single-letter training values with symmetric opaque decimal exclusions."""
import argparse
import os
from pathlib import Path
from random import Random
import sys

from PIL import features
import numpy as np

import alpha_train as original
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"eval"))
import alpha2_guards as guards

VERSION = guards.TRAIN
check = guards.check


def plans(tasks, pool):
    used = set()
    rng = Random(VERSION+"/codes")
    items = []
    retries = 0
    for task in tasks:
        for _ in range(128):
            # Keep rejected digests unavailable to later draws as well.
            labels = original.draw_code(task, pool, used, rng)
            if all(guards.admissible(label, pool) for label in labels):
                items.append((task, labels))
                break
            retries += 1
        else:
            raise ValueError("Exhausted replacement values")
    return items, retries


def prepare(root, lab):
    guards.fields.private(root.parent)
    check(not root.is_symlink() and not root.exists(), "Expected a new private training stage")
    hb = original.preflight()
    pool = guards.guard(lab)
    tasks = original.schedule()
    items, retries = plans(tasks, pool)
    root.mkdir(mode=0o700)
    result = original.export(root, items, pool)
    check(result["count"] == original.COUNT and result["unique"]["values"] == 30720
          and result["counts"]["pairs"]["forced_repeat"] == 3072
          and all(s["leading"] == 3072 for s in result["arms"].values()), "Changed assignment")
    fonts = {p.name: h for p, h in (*original.sy.FONTS.values(), *original.LATIN.values())}
    summary = dict(version=VERSION, alphabet=original.ALPHABET, **result, fonts=fonts,
                   exclusions_sha256=guards.GUARDS, guards={k: len(v) for k, v in pool.items()},
                   scripts=guards.scripts([__file__, original.__file__, original.numeral.__file__]),
                   alias_limit=guards.LIMIT, redrawn_pairs=retries, python=sys.version.split()[0],
                   numpy=np.__version__, pillow=original.render.pillow_version, harfbuzz=hb,
                   raqm=features.version("raqm"), freetype=features.version("freetype2"))
    return original.numeral.save(root/"summary.json", original.numeral.lines([original.render.encode(summary)]))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--lab", type=Path, required=True)
    print(prepare(**vars(p.parse_args())))
