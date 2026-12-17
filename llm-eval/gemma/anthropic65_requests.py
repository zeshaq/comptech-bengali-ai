"""Offline construction of the only two authorized synthetic text streams. No API access."""
import argparse
import os
from pathlib import Path

import line_guard_b_set as fixture
import line_guard_run as local
from receipt_run import canonical, digest, require
from role_study import private

MODELS = {"haiku":"claude-haiku-4-5-20251001", "sonnet":"claude-sonnet-4-6"}
PINS = {"haiku":"771a6beba806e38777c91188a27b0f359f2d7ba6de9182aa0027c4026ab9ca0f",
        "sonnet":"9db0267fd869cc3e3d2fcfa5606d8f3345f1d4afd9754e247c34b9e18baf1b2b"}
PROMPTS = "fc7f7ac30cbf3ae77a491637fe71d6c451d4da9fa1594f4027264809b36af459"


def render():
    # No source path or free-text argument. The synthetic generator owns every string.
    pairs = fixture.build()
    fixture.audit(pairs)
    raw = b"".join(canonical(page) for page, _ in pairs)
    schedule = local.schedule()
    texts = [s for ((prompt, decoder), i), s in zip(schedule, local.blind(raw, local.PAGES), strict=True)
             if (prompt, decoder) == ("precise", "free")]
    require(len(texts) == 240 and digest(canonical(texts)) == PROMPTS
            and texts == [local.prompts.compose("precise", p["text"]) for p, _ in pairs],
            "Changed detailed prompt, order or source")
    streams = {}
    for name, model in MODELS.items():
        data = b"".join(canonical(dict(model=model, temperature=0, max_tokens=128,
                                       messages=[dict(role="user", content=text)])) for text in texts)
        require(digest(data) == PINS[name], "Changed stream")
        streams[name] = data
    return streams


def prepare(path):
    private(path)
    require(not any(path.iterdir()), "Use an empty holder")
    for key, data in render().items():
        with (path/(key+".jsonl")).open("xb") as out:
            out.write(data)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("folder", type=Path)
    prepare(cli.parse_args().folder)
