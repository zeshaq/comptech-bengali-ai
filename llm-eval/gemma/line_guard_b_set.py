"""Exchange whole candidate lines within a source to balance recoverable layout slots."""
import argparse
from collections import Counter
from itertools import combinations
import os
from pathlib import Path
import sys

import line_guard_set as prior
from line_guard_set import check, digest, pack, FIELDS

VERSION = "receipt-line-guard-64-2"
PINS = {**prior.PINS, "line_guard_set.py":"1c99a3c8ed3cfa3e70259c94919f910a0f9cd57c66cd2873f906eff256aa6357"}
SWAPS = "725316064136322574507074070226132514156724104056453742713361"


def assignment():
    groups, pairs, strata, near = {}, Counter(), Counter(), Counter()
    for i, (g, code) in enumerate(zip(prior._schedule(), SWAPS, strict=True)):
        group = digest(f"{prior.VERSION}/quartet/{i}".encode())
        slots = g["slots"]
        bits = tuple((int(code) >> j) & 1 for j in (2, 1, 0))
        groups[group] = slots, bits
        for f, b in enumerate(bits):
            adj = abs(slots.index(2*f)-slots.index(2*f+1)) == 1
            near[f, adj, b] += 1
            strata[g["focus"], g["edit"], f, b] += 1
        for f, k in combinations(range(3), 2):
            pairs[f, k, bits[f], bits[k]] += 1
    check(sorted(Counter(SWAPS).values()) == [7]*4+[8]*4 and len(groups) == 60,
          "Incomplete exchange pattern")
    check(len(strata) == 90 and set(strata.values()) <= {1, 2, 3} and
          len(near) == len(pairs) == 12 and set(near.values()) == set(pairs.values()) == {15},
          "Unbalanced assignments")
    for f in range(3):
        check(sum(strata[f, change, f, 1] for change in prior.CHANGES) == 10, "Unbalanced targets")
    return groups


def permute(page, ref, slots, bits):
    """Map each physical line to its counterpart, preserving the reference offsets."""
    lines = page["text"].split("\n")
    parts = [(s, None, None) for s in lines]
    for f, field in enumerate(FIELDS):
        pair = ref["candidates"][field]
        for pos, src in enumerate(pair):
            dest = pair[pos ^ bits[f]]["line"]-1
            parts[dest] = (lines[src["line"]-1], f, {k:v for k,v in src.items() if k != "line"})
    sequence = parts[::-1] if ref["order"] else parts
    check(all(part[1] == (k//2 if k < 6 else None) for part,k in zip(sequence, slots, strict=True)),
          "Inconsistent source template")
    return prior.base.document(sequence, ref["order"], ref["group"], ref["target"], ref["change"], ref["state"])


def build():
    roster = assignment()
    rows = [permute(p, r, *roster[r["group"]]) for p, r in prior.build()]
    return sorted(rows, key=lambda item: item[0]["id"])


def audit(rows):
    summary = prior.audit(rows)
    roster = assignment()
    slots, types, focus = Counter(), Counter(), Counter()
    original = {(r["group"], r["state"], r["order"]):(p, r) for p, r in prior.build()}
    for page, ref in rows:
        key = ref["group"], ref["state"], ref["order"]
        place, bits = roster[key[0]]
        check((page, ref) == permute(*original[key], place, bits), "Unplanned change to source")
        if ref["order"]:
            place = place[::-1]
        for f, field in enumerate(FIELDS):
            line = ref["answers"][field]
            if line is None:
                continue
            slot = place[line-1] - 2*f
            close = abs(place.index(2*f)-place.index(2*f+1)) == 1
            slots[f, close, slot] += 1
            types[f, slot] += 1
            focus[f, slot, ref["target"] == field] += 1
    check(len(slots) == 12 and all(28 <= v <= 32 for v in slots.values())
          and types == {(f, k):60 for f in range(3) for k in range(2)}
          and focus == {(f, k, flag):28 if flag else 32 for f in range(3) for k in range(2) for flag in (0, 1)},
          "Imbalanced layout slots")
    return dict(summary, swaps=SWAPS, orientation={field:{
        label:[slots[f, near, b] for b in (0, 1)] for near, label in ((False, "far"), (True, "near"))}
        for f, field in enumerate(FIELDS)})


def prepare(root, *, verify=False):
    root = Path(root).absolute()
    check(root.resolve() == root and prior._private(root.parent)
          and not any((p/".git").exists() for p in (root, *root.parents)), "Private stage required")
    here = Path(__file__)
    check(all(digest(here.with_name(k).read_bytes()) == v for k, v in PINS.items()), "Changed base source")
    rows = build()
    summary = audit(rows)
    raw, refs = (prior.revision._bytes(rows, i) for i in range(2))
    requests = prior.prompt.build(raw)
    summary.update(version=VERSION, python=sys.version.split()[0], scripts={**PINS, here.name:digest(here.read_bytes())},
                   inputs_sha256=digest(raw), references_sha256=digest(refs), requests=len(requests),
                   prompts_sha256=digest(pack(requests)))
    files = {"inputs/pages.jsonl":raw, "references.jsonl":refs, "summary.json":pack(summary)}
    if not verify:
        root.mkdir(mode=0o700)
        (root/"inputs").mkdir(mode=0o700)
        for name, data in files.items():
            with open(root/name, "xb", opener=lambda p, flags:os.open(p, flags, 0o600)) as output:
                output.write(data)
    check(prior._private(root) and prior._private(root/"inputs") and
          {p.relative_to(root).as_posix() for p in root.rglob("*")} == set(files) | {"inputs"},
          "Unexpected stage roster or permissions")
    for name, data in files.items():
        path = root/name
        check(prior._private(path) and path.is_file() and path.stat().st_nlink == 1 and path.read_bytes() == data,
              "Altered staged bytes or permissions")
    return digest(files["summary.json"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(prepare(args.root, verify=args.verify))
