"""Study 93. Seal the independent training vocabulary and anonymous paired receipt task."""
import argparse
from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from unicodedata import normalize

import line_roles_control as syntax


FIELDS = ("id", "total", "date")
ROLES = ("positive", "revoked", "other", "other_revoked")
BITS = ((1, 1), (1, 0), (0, 1), (0, 0))
CASES = (
    ("revoked", 0, 1, False), ("other", 0, 2, False), ("inactive", 0, 3, False),
    ("equal_inactive", 1, 0, True), ("absent", 1, 2, False), ("absent_equal", 2, 3, True),
    ("conflict", 0, 0, False), ("duplicate", 0, 0, True))
METHOD = "3b6eace8a235cf6052aa166a471bef1db8563f7d53faeeea6ea6b6f10dafdddc"
SYNTAX = "5d7f9ea5170882f63a8748e9569b8984a2078e09cbf4bc9ee4e64d1d08e3a3a9"
ENCODER = "d386320aba53bd0c093d6b957c8474a84221f4235eabd185b3097ce7b4b8a71d"
HERE = Path(__file__).resolve().parent
MAPPING = dict(zip(FIELDS, syntax.FIELDS, strict=True))


def check(value, message):
    if not value:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            +"\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def fingerprint(path):
    return digest(path.read_bytes())


def private(path, directory=True):
    check(path.absolute() == path.resolve() and path.stat().st_uid == os.getuid()
          and not path.stat().st_mode & 0o077 and (path.is_dir() if directory else
          path.is_file() and path.stat().st_nlink == 1)
          and not any(os.path.lexists(p/".git") for p in path.parents)
          and not (directory and os.path.lexists(path/".git")), "Expected a private lab path")


def save(path, raw):
    with path.open("xb") as f:
        f.write(raw)
    return digest(raw)


def load(path, pin):
    private(path, False)
    raw = path.read_bytes()
    check(digest(raw) == pin, "Different artifact")
    return raw


def receipt(path, pin):
    raw = load(path, pin)
    obj = json.loads(raw)
    check(raw == encode(obj), "Noncanonical receipt")
    return obj


def lines(path, pin):
    raw = load(path, pin)
    rows = list(map(json.loads, raw.splitlines()))
    check(raw == b"".join(map(encode, rows)), "Noncanonical rows")
    return rows


def scripts():
    check(Path(syntax.__file__).resolve() == HERE/"line_roles_control.py"
          and fingerprint(HERE/"ROLE93-METHOD.md") == METHOD and fingerprint(Path(syntax.__file__)) == SYNTAX
          and fingerprint(HERE/"role71_model.py") == ENCODER, "Changed design or parser")
    return {k: fingerprint(HERE/k) for k in ("ROLE93-METHOD.md", "line_roles_control.py",
                                            "role71_model.py", "role93_data.py")}


def validate(families, per_type):
    check(type(families) is list and len(families) == 3*per_type, "Wrong number of families")
    seen = set()
    for j, family in enumerate(families):
        k = j//per_type
        check(family.keys() == {"field", "values"} and family["field"] == FIELDS[k]
              and type(family["values"]) is list and len(family["values"]) == 4, "Changed family format")
        for value in family["values"]:
            check(value == normalize("NFC", value) == " ".join(value.split()) and value.isprintable()
                  and 1 <= len(value.casefold()) <= 128 and not syntax.SEP.search(value)
                  and not any(c.isdecimal() for c in value), "Unsupported label")
            key = k, value.casefold()
            check(key not in seen, "Duplicate typed label")
            seen.add(key)
    return seen


def training(families):
    validate(families, 384)
    return sorted([[FIELDS.index(f["field"]), label.casefold(), *BITS[i]]
                   for f in families for i, label in enumerate(f["values"])])


def literal(kind, number, style):
    if kind == 0:
        text = ("A/", "ক-", "BP/")[number%3] + f"{number:07d}"
    elif kind == 1:
        text = "৳" + format(1000 + number, "," if number%2 else "d") + f".{number%100:02d}"
    else:
        text = (date(2020, 1, 1) + timedelta(days=number)).strftime("%Y-%m-%d" if number%2 else "%d/%m/%Y")
    result, position = [], 0
    for ch in text:
        if ch.isdecimal():
            if style == 1 or style == 2 and position%2:
                ch = chr(ord("০")+int(ch))
            position += 1
        result.append(ch)
    return "".join(result)


def build_page(segments, group, direction, trial, reverse):
    order = list(reversed(segments)) if reverse else segments
    text = "\n".join(s[0] for s in order)
    uid = digest(text.encode())
    occurrences, choices, cases = [], {}, {}
    actual = list(syntax._parts(text))
    for line, (raw, claim) in enumerate(order, 1):
        if claim is None:
            continue
        kind, family, label, value, case = claim
        which, span, visible = actual[len(occurrences)]
        check(which == syntax.FIELDS[kind] and span["line"] == line and raw[span["start"]:span["end"]] == value
              and visible == label, "Syntax changed assigned evidence")
        key = FIELDS[kind]
        cases[key] = case
        form = next(i for i, row in enumerate(family["values"]) if label == row)
        item = dict(field=key, **span, literal=value, form=form)
        occurrences.append(item)
        choices.setdefault(key, [])
        if form == 0:
            choices[key].append(dict(span, literal=value))
    check(len(actual) == len(occurrences) == 6 and set(choices) == set(FIELDS), "Incomplete page")
    answers = {k: v[0] if len(v) == 1 else None for k, v in choices.items()}
    return (dict(id=uid, text=text),
            dict(id=uid, block=group, direction=direction, trial=trial, reverse=reverse,
                 cases=cases, occurrences=occurrences, answers=answers))


def benchmark(families):
    """Each of the 16 blocks uses two disjoint families per type in both directions."""
    validate(families, 32)
    rng = Random(9301)
    pools = [families[i*32:(i+1)*32] for i in range(3)]
    for pool in pools:
        rng.shuffle(pool)
    numbers = [rng.sample(range(1, 3001), 512) for _ in FIELDS]
    pairs = []
    for block in range(16):
        for direction in (0, 1):
            assignments = [rng.sample(CASES, len(CASES)) for _ in FIELDS]
            for trial in range(8):
                segments = [("গ্রাহকের কপি", None), ("রসিদটি যত্নে রাখুন", None)]
                for k in range(3):
                    case, left, right, same = assignments[k][trial]
                    a, b = (literal(k, numbers[k].pop(), rng.randrange(3)) for _ in range(2))
                    check(a != b, "Expected distinct control values")
                    for index, (form, text) in enumerate(((left, a), (right, a if same else b))):
                        family = pools[k][2*block+(direction ^ index)]
                        label = family["values"][form]
                        sep = rng.choice((" : ", " — ", " | ", " = "))
                        raw = sep.join((label, text) if rng.randrange(2) else (text, label))
                        segments.append((raw, (k, family, label, text, case)))
                rng.shuffle(segments)
                for reverse in (False, True):
                    pairs.append(build_page(segments, block, direction, trial, reverse))
    pairs.sort(key=lambda x: x[0]["id"])
    check(len(pairs) == len({p["id"] for p, _ in pairs}) == 512 and not any(numbers),
          "Unexpected task size or duplicate")
    for field in FIELDS:
        check(Counter(r["cases"][field] for _, r in pairs) == {c[0]: 64 for c in CASES}
              and sum(r["answers"][field] is not None for _, r in pairs) == 256, "Changed balance")
    return pairs


def generate(kind, pin):
    code = scripts()
    if kind == "train":
        import role93_train as grammar
    else:
        import role93_panel as grammar
    path = HERE/("role93_"+kind+".py")
    check(Path(grammar.__file__).resolve() == path, "Invalid grammar source")
    code[path.name] = fingerprint(path)
    families = grammar.families()
    check(digest(encode(families)) == pin, "Changed author material")
    if kind == "train":
        files = {"terms.jsonl": b"".join(map(encode, training(families)))}
    else:
        pages, refs = zip(*benchmark(families))
        files = {"inputs.jsonl": b"".join(map(encode, pages)),
                 "refs.jsonl": b"".join(map(encode, refs))}
    return files, dict(split=kind, grammar=pin, scripts=code, files={k: digest(v) for k, v in files.items()})


def stage(kind, pin, out, verify):
    private(out.parent)
    files, doc = generate(kind, pin)
    files["summary.json"] = encode(doc)
    if verify:
        private(out)
        check({p.name for p in out.iterdir()} == files.keys(), "Unexpected files")
        for name, raw in files.items():
            check(load(out/name, digest(raw)) == raw, "Rebuild failed")
    else:
        out.mkdir(mode=0o700)
        for name, raw in files.items():
            save(out/name, raw)
    return digest(files["summary.json"])


def blind(path, pin):
    rows = lines(path, pin)
    ids = []
    for row in rows:
        check(row.keys() == {"id", "text"} and digest(row["text"].encode()) == row["id"]
              and len(row["text"].split("\n")) == 8, "Changed anonymous page")
        ids.append(row["id"])
    check(ids == sorted(set(ids)) and len(ids) == 512, "Wrong order or size")
    return rows


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("kind", choices=("train", "panel"))
    parser.add_argument("pin")
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    print(stage(**vars(parser.parse_args())))
