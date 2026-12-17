"""Build a fixed 30-group schema comparison using only the earlier invented input generator."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import anthropic65_requests as original
from receipt_run import digest, require
from role_study import private

PINS = {'haiku': 'f740de15f7d521db34f45f93b22d9aa7b07861cd6a4f58eb96ca5c5a76336e8f', 'sonnet': '0d8c187d6fb2a59f9890f8d1e6ff0c489457e552243e46d8ddae10728eb1021d'}
MODELS = original.MODELS


def selection(pages):
    cells = defaultdict(set)
    for _, ref in pages:
        cells[ref["target"], ref["change"]].add(ref["group"])
    require(len(cells) == 15 and {len(v) for v in cells.values()} == {4}, "Wrong candidate groups")
    chosen = set()
    for options in cells.values():
        ranked = sorted(options, key=lambda s:digest(("schema66/"+s).encode("utf-8")))
        chosen.update(ranked[:2])
    index = [i for i, (_, r) in enumerate(pages) if r["group"] in chosen]
    require(len(pages) == 240 and len(index) == 120 and len(chosen) == 30, "Incomplete pairs")
    return index


def render():
    streams = original.render()
    indices = selection(original.fixture.build())
    result = {}
    for name, data in streams.items():
        rows = data.splitlines()
        out = []
        for i in indices:
            body = json.loads(rows[i])
            body["output_config"] = {"format": {"type": "json_schema", "schema":original.local.SCHEMA}}
            # Use insertion order for the field properties. Keep every original prompt unchanged.
            out.append((json.dumps(body, ensure_ascii=False, allow_nan=False)+"\n").encode())
        result[name] = b"".join(out)
    return indices, result


def prepare(root):
    private(root)
    indices, streams = render()
    require(not any(root.iterdir()) and PINS == {k:digest(b) for k, b in streams.items()}, "Unexpected inputs")
    for name, raw in streams.items():
        with (root/(name+".jsonl")).open("xb") as f:
            f.write(raw)
    return len(indices)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(prepare(cli.parse_args().folder))
