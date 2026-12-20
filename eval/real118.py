"""Real 118: sort the frozen reader's unread words on the development books and compare readers.

See results/REAL118-PROTOCOL.md. Development pages only: any other split is refused.

    python3 eval/real118.py stage --ledger L --inputs DIR --out NEW_DIR
    python3 eval/real118.py score --index I --ledger L --reader NAME=FILE ... --out NEW_JSON
"""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from multiprocessing import Pool
from pathlib import Path
import random
import re
import shutil
import unicodedata

if __package__:
    from . import real114_text as rt
else:
    import real114_text as rt

FROZEN = "syllable-27"
CLASSES = ("line_lost", "writing_form", "spacing", "one_sign", "misread")
NEAR, LOST, SEED, PER_BOOK = 8, 0.30, 118, 10
TO_EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def scored(ledger, index=None):
    """The development pages the Real 114 rule keeps; a test page stops the run."""
    if index is not None:
        bad = [p["id"] for p in ledger if index[p["id"]]["split"] != "dev"]
        if bad:
            raise SystemExit("ledger holds pages outside the development split")
    return [p for p in ledger if not p["aside"]]


def fold(text):
    """Ignore digit script, joiners and composed against decomposed nukta letters."""
    text = unicodedata.normalize("NFD", text).translate(TO_EN)
    return re.sub("[\u200b-\u200d\ufeff]", "", text)


def squeeze(text):
    return "".join(unicodedata.normalize("NFC", text).split())


def similarity(a, b):
    """Characters in matching blocks as a share of the longer text."""
    if not a or not b:
        return 0.0
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return sum(size for _, _, size in blocks) / max(len(a), len(b))


def one_edit(a, b):
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i + (len(a) == len(b)):] == b[i + 1:]


def classify(word, reading, share):
    if share < LOST:
        return "line_lost"
    tokens = rt.tokens(reading)
    if fold(word) in {fold(t) for t in tokens}:
        return "writing_form"
    if squeeze(word) in squeeze(reading):
        return "spacing"
    if len(word) >= 3 and any(one_edit(word, t) for t in tokens):
        return "one_sign"
    return "misread"


def best_band(i, line, count, readings):
    """The most similar reading within NEAR places of the line's proportional position."""
    centre = round(i * (len(readings) - 1) / max(1, count - 1)) if readings else 0
    options = [(similarity(squeeze(line), squeeze(readings[j])), -abs(j - centre), j)
               for j in range(max(0, centre - NEAR), min(len(readings), centre + NEAR + 1))]
    share, _, j = max(options, default=(0.0, 0, None))
    return share, j


def sort_page(job):
    page, lines, readings = job
    flat = [(i, tok) for i, line in enumerate(lines) for tok in rt.tokens(line)]
    got = [tok for reading in readings for tok in rt.tokens(reading)]
    kept, _ = rt.matched([tok for _, tok in flat], got)
    bands, rows = {}, []
    for (i, word), hit in zip(flat, kept, strict=True):
        if hit or rt.kind(word) == "mark":
            continue
        if i not in bands:
            bands[i] = best_band(i, lines[i], len(lines), readings)
        share, j = bands[i]
        reading = "" if j is None else readings[j]
        rows.append(dict(page=page["id"], book=page["book"], line=i, word=word, kind=rt.kind(word),
                         share=round(share, 3), band=None if j is None else page["bands"][j]["id"],
                         cause=classify(word, reading, share), reference=lines[i], reading=reading))
    return rows


def count_page(job):
    reader, book, lines, readings = job
    return reader, book, rt.page(lines, readings)


def verdict(totals, books, reader):
    mine, frozen = totals[reader], totals[FROZEN]
    gain = 100 * (mine["words_read"] - frozen["words_read"]) / frozen["words"]
    ahead = sum(books[reader][b]["words_read"] > books[FROZEN][b]["words_read"] for b in books[FROZEN])
    return dict(word_points=round(gain, 2), numbers=mine["numbers_read"] - frozen["numbers_read"],
                books_ahead=ahead, clearly_better=gain >= 5 and ahead >= 4
                and mine["numbers_read"] >= frozen["numbers_read"])


def sample(rows):
    rng, out = random.Random(SEED), []
    for book in sorted({r["book"] for r in rows}):
        pool = [r for r in rows if r["book"] == book and r["cause"] in ("one_sign", "misread")]
        out += rng.sample(pool, min(PER_BOOK, len(pool)))
    return out


def texts(path):
    """Crop id to text, from scratch-reader observations or OCR benchmark predictions."""
    out = {}
    for row in load(path):
        key = Path(str(row.get("id") or row["img"])).name.removesuffix(".png")
        if key in out:
            raise SystemExit("duplicate crop in a reading")
        out[key] = " ".join(w["text"] for w in row["words"]) if "words" in row else row["hyp"]
    return out


def stage(args):
    wanted = {b["id"] for p in scored(load(args.ledger)) for b in p["bands"]}
    rows = {r["id"]: r for r in load(args.inputs / "manifest.jsonl")}
    if wanted - rows.keys():
        raise SystemExit("crops are missing from the development inputs")
    args.out.mkdir(mode=0o700)
    for key in sorted(wanted):
        shutil.copyfile(args.inputs / rows[key]["img"], args.out / rows[key]["img"])
    (args.out / "manifest.jsonl").write_text(
        "".join(json.dumps(rows[k], sort_keys=True) + "\n" for k in sorted(wanted)))
    print(len(wanted), "crops")


def score(args):
    index = {r["id"]: r for r in json.loads(args.index.read_text())}
    pages = scored(load(args.ledger), index)
    readers = dict((name, texts(path)) for name, path in (r.split("=", 1) for r in args.reader))
    need = {b["id"] for p in pages for b in p["bands"]}
    if FROZEN not in readers or any(need - got.keys() for got in readers.values()):
        raise SystemExit("a reading is missing or incomplete")

    def reading(name, page):
        return [readers[name][b["id"]] for b in page["bands"]]

    with Pool(24) as pool:
        rows = [r for part in pool.map(sort_page, [(p, index[p["id"]]["lines"], reading(FROZEN, p))
                                                   for p in pages], chunksize=1) for r in part]
        counted = pool.map(count_page, [(n, p["book"], index[p["id"]]["lines"], reading(n, p))
                                        for n in readers for p in pages], chunksize=1)
    totals, books = {n: Counter() for n in readers}, {n: {} for n in readers}
    for name, book, counts in counted:
        totals[name].update(counts)
        books[name].setdefault(book, Counter()).update(counts)
    causes = Counter(r["cause"] for r in rows)
    out = dict(pages=len(pages), crops=len(need), totals=totals, books=books,
               causes={c: causes[c] for c in CLASSES},
               number_causes=Counter(r["cause"] for r in rows if r["kind"] == "number"),
               book_causes={b: Counter(r["cause"] for r in rows if r["book"] == b) for b in books[FROZEN]},
               verdicts={n: verdict(totals, books, n) for n in readers if n != FROZEN},
               sample=sample(rows), rows=rows)
    with args.out.open("x") as stream:
        json.dump(out, stream, ensure_ascii=False, sort_keys=True)
    shown = {k: out[k] for k in ("pages", "crops", "totals", "causes", "number_causes", "verdicts")}
    print(json.dumps(shown, ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    one = subs.add_parser("stage")
    two = subs.add_parser("score")
    for cmd, names in ((one, ("ledger", "inputs", "out")), (two, ("index", "ledger", "out"))):
        for name in names:
            cmd.add_argument("--" + name, type=Path, required=True)
    two.add_argument("--reader", action="append", required=True)
    args = parser.parse_args()
    dict(stage=stage, score=score)[args.action](args)


if __name__ == "__main__":
    main()
