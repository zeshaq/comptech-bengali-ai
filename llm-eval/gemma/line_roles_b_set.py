"""Assemble and verify the revised receipt panel offline from the frozen synthetic design."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys
from unicodedata import normalize

import line_roles_b_prompt as prompt
from line_roles_b_labels import REPLACEMENTS
import line_roles_control as cpu
import line_roles_set as base
from line_roles_set import check, digest, pack

VERSION = "receipt-lines-57-2"
PINS = {
    **base.PINS,
    "line_roles_set.py": "5ff3de46d5da29f01662333797235332803726c404edd89f14e58b966e3f5988",
    "line_roles_b_labels.py": "f67179d77de6b8608cde1e4af01d854a5e4c6b7c50d6457a99a6e25e3550ee6b",
    "line_roles_b_prompt.py": "76673e0417549c41389cbd7e4779259bed73ec4e3f23259b8f5e2b6b757ccd6b",
}
ORIGINAL = ("0550b8a53a35f127fd34e5d128a92bb7e3149bb9e713714e91835636c27c64d0",
            "d28ae24989bf8436d288a57c46bead7cf41e6f9abeea5df01701d4eb68cd8c84")


def _move(src, ref, *, reverse=False):
    """Change complete visible labels and move only the spans after them."""
    lines = src["text"].split("\n")
    result = deepcopy(ref)
    for (field,index),replacement in REPLACEMENTS.items():
        prior = base.CURRENT[field][index]
        old, new = (replacement,prior) if reverse else (prior,replacement)
        for p in result["candidates"][base.FIELDS[field]]:
            i = p["line"]-1
            line = lines[i]
            if old not in line:
                continue
            check(p["current"] and line.count(old) == 1 and
                  (line.startswith(old) or line.rstrip(".।").endswith(old)), "Incomplete label")
            literal = line[p["start"]:p["end"]]
            lines[i] = line.replace(old,new)
            if line.startswith(old):
                p["start"] += len(new)-len(old)
                p["end"] += len(new)-len(old)
            check(lines[i][p["start"]:p["end"]] == literal, "Lost literal")
    text = "\n".join(lines)
    result["id"] = digest(text.encode())
    return dict(id=result["id"],text=text),result


def _ordered(rows):
    return sorted(rows,key=lambda row:row[0]["id"])


def _bytes(rows, idx):
    return b"".join(pack(row[idx]) for row in rows)


def build():
    return _ordered(_move(s,r) for s,r in base.build())


def audit(rows):
    """Undo the edits, verify both original digests, then check every new span directly."""
    check(base.FIELDS == prompt.FIELDS == cpu.FIELDS, "Changed keys")
    check(len(rows) == 240 and [s["id"] for s,r in rows] == sorted({s["id"] for s,r in rows}),
          "Changed blind roster")
    originals, changed, found = [], set(), set()
    all_labels = [s for group in base.CURRENT + base.OTHER for s in group] + list(REPLACEMENTS.values())
    check(not any(normalize("NFC",label) in normalize("NFC",prefix)
                  for label in all_labels for prefix in prompt.PREFIX.values()), "Prompt repeats a full label")
    for src,ref in rows:
        text = src["text"]
        check(src.keys() == {"id","text"} and src["id"] == ref["id"] == digest(text.encode()), "Broken page ID")
        original = _move(src,ref,reverse=True)
        check(_move(*original) == (src,ref), "Incomplete substitution")
        originals.append(original)
        if original[0] != src:
            changed.add(src["id"])
        for key,label in REPLACEMENTS.items():
            if label in text:
                found.add(key)
        raw = cpu.scan(text)
        bound = cpu.bind(text,ref["answers"])
        for field,spans in ref["candidates"].items():
            expected = [{k:p[k] for k in ("line","start","end")} for p in spans]
            check(raw[field] == expected, "Changed syntax spans")
            support = [loc for loc,p in zip(expected,spans) if p["current"]]
            check(bound[field] == (support[0] if len(support)==1 else None), "Wrong answer binding")
    ordered = _ordered(originals)
    check(tuple(digest(_bytes(ordered,i)) for i in (0,1)) == ORIGINAL, "Unexpected change to original design")
    check(found == REPLACEMENTS.keys(), "Missing revised label")
    return dict(base.audit(ordered),reworded_pages=len(changed))


def prepare(root, *, verify=False):
    folder = Path(__file__).resolve().parent
    check(all(digest((folder/name).read_bytes()) == pin for name,pin in PINS.items()), "Changed dependency")
    rows = build()
    summary = audit(rows)
    raw, refs = _bytes(rows,0), _bytes(rows,1)
    requests = prompt.build(raw)
    summary.update(version=VERSION, python=sys.version.split()[0],
                   scripts={**PINS, "line_roles_b_set.py":digest(Path(__file__).read_bytes())},
                   inputs_sha256=digest(raw),references_sha256=digest(refs),requests=len(requests),
                   prompts_sha256=digest(pack(requests)))
    files = {"inputs/pages.jsonl":raw, "references.jsonl":refs, "summary.json":pack(summary)}
    root = Path(root).absolute()

    def private(path):
        return not path.is_symlink() and path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077

    check(root.resolve() == root and folder.parents[1] not in root.parents and private(root.parent),
          "Require owner-only external staging")
    if not verify:
        root.mkdir(mode=0o700)
        (root/"inputs").mkdir(mode=0o700)
        for name,data in files.items():
            with open(root/name,"xb",opener=lambda p,flags:os.open(p,flags,0o600)) as output:
                output.write(data)
    check(private(root) and private(root/"inputs") and
          {p.relative_to(root).as_posix() for p in root.rglob("*")} == set(files) | {"inputs"},
          "Changed private roster or permissions")
    for name,data in files.items():
        path = root/name
        check(private(path) and path.is_file() and path.read_bytes() == data, "Changed staged bytes or mode")
    return digest(files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    print(prepare(args.destination,verify=args.verify))
