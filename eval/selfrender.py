"""Does redrawing an emitted number and its close alternatives reveal a silent error?

A feasibility probe on the locked Pages 106 stage (results/SELFRENDER-PROTOCOL.md). No model
runs. The alignment and its check against the locked score come from silentnum.py.

    python3 eval/selfrender.py --stage <pages106 dir> --run <observation dir> \
        --score <locked pages106 score> --out <new json>
"""
import argparse
import json
import os
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps, ImageStat

if __package__:
    from . import pages104 as base, silentnum
else:
    import pages104 as base
    import silentnum

BN, EN = base.BN, base.EN
GROUPS = ("0০O", "8৪B", "5S", "1I", "2Z", "9৭১")
SIZES = range(12, 49)
PAD, WIDTH, STEPS = 3, 0.15, 8
LINES = {"png": (14, 18), "jpeg": (15, 17)}  # silent errors needed, correct words allowed


def swaps(char):
    out = []
    if char in EN:
        out.append(BN[EN.index(char)])
    elif char in BN:
        out.append(EN[BN.index(char)])
    for group in GROUPS:
        if char in group:
            out.extend(c for c in group if c != char and c not in out)
    return out


def neighbours(text):
    return [text[:i] + new + text[i + 1:] for i, char in enumerate(text) for new in swaps(char)]


@lru_cache(maxsize=None)
def font(face, suffix, weight, size):
    path = base.formats.FONT_ROOT / f"Noto{face}{suffix}-{weight}.ttf"
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)


@lru_cache(maxsize=200000)
def drawn(text, face, suffix, weight, size):
    """The text's ink, white on black and trimmed, or None when nothing is drawn."""
    face_font = font(face, suffix, weight, size)
    left, top, right, bottom = face_font.getbbox(text, anchor="ls")
    image = Image.new("L", (right - left + 4, bottom - top + 4), 0)
    ImageDraw.Draw(image).text((2 - left, 2 - top), text, font=face_font, anchor="ls", fill=255)
    box = image.getbbox()
    return image.crop(box) if box else None


def ink(crop, box):
    """The word's ink, white on black, trimmed to marks darker than a quarter of the range."""
    left, top, right, bottom = box
    patch = ImageOps.invert(crop.crop((max(0, left - PAD), max(0, top - PAD),
                                       min(crop.width, right + PAD), min(crop.height, bottom + PAD))))
    found = patch.point(lambda v: 255 if v > 64 else 0).getbbox()
    return patch.crop(found) if found else None


def energy(image):
    return ImageStat.Stat(image).sum2[0]


def difference(seen, made):
    """Smallest squared difference over one-pixel offsets, as a share of the seen ink."""
    size = (max(seen.width, made.width) + 2, max(seen.height, made.height) + 2)
    target = Image.new("L", size, 0)
    target.paste(seen, (1, 1))
    best = None
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            trial = Image.new("L", size, 0)
            trial.paste(made, (dx, dy))
            value = energy(ImageChops.difference(target, trial))
            best = value if best is None else min(best, value)
    return best / energy(seen)


def cost(seen, text, faces):
    best = float("inf")
    for face in faces:
        for suffix in ("", "Bengali"):
            if not suffix and any("\u0980" <= c <= "\u09ff" for c in text):
                continue  # the Latin font has no Bengali glyphs
            for weight in base.WEIGHTS:
                for size in SIZES:
                    made = drawn(text, face, suffix, weight, size)
                    if made and abs(made.width - seen.width) <= WIDTH * seen.width:
                        best = min(best, difference(seen, made))
    return best


def margin(seen, text, faces):
    first = value = cost(seen, text, faces)
    if first == float("inf"):
        return None, text
    for _ in range(STEPS):
        options = [(cost(seen, new, faces), new) for new in neighbours(text)]
        if not options or min(options)[0] >= value:
            break
        value, text = min(options)
    return first - value, text


def separate(silent, correct, allowed):
    """The threshold catching the most silent errors with at most `allowed` correct referred."""
    best = dict(caught=0, correct=0, threshold=None)
    for threshold in sorted(set(silent + correct) | {0.0}):
        cost_, caught = sum(m > threshold for m in correct), sum(m > threshold for m in silent)
        if cost_ <= allowed and caught > best["caught"]:
            best = dict(caught=caught, correct=cost_, threshold=threshold)
    return best


def words(ledger, emissions, stage):
    """silentnum's rows in its own order, each with its crop and the box inside that crop."""
    rows = iter(silentnum.per_token(ledger, emissions))
    for page, lines in zip(ledger, emissions, strict=True):
        tops = {band["id"]: band["bounds"][1] for band in page["bands"]}
        places = [(line["id"], w["text"], w["box"]) for line in lines for w in line["words"]]
        gold = base.formats.flatten(page["gold"])
        emitted = base.formats.flatten(lines)
        base.require([w["text"] for w in emitted] == [p[1] for p in places], "emission order changed")
        assigned = {i: j for j, i in base.pages.match(gold, emitted)}
        face = base.FACES[page["index"] // 4 // (len(base.WEIGHTS) * base.DRAWS)]
        for i, w in enumerate(gold):
            if silentnum.harder.label(w["text"]) is None:
                continue
            row = next(rows)
            base.require(row["ref"] == w["text"] and row["index"] == page["index"], "row order changed")
            if i in assigned:
                name, text, (left, top, right, bottom) = places[assigned[i]]
                base.require(text == row["got"], "reading changed")
                yield dict(row, face=face, path=str(Path(stage) / "inputs" / f"{name}.png"),
                           box=[left, top - tops[name], right, bottom - tops[name]])
    base.require(next(rows, None) is None, "unused rows")


def measure(row):
    with Image.open(row["path"]) as image:
        seen = ink(image.convert("L"), row["box"])
    out = dict(arm=row["arm"], kind=row["kind"], ref=row["ref"], got=row["got"],
               silent=silentnum.is_silent(row), correct=row["state"] == "exact")
    others = tuple(f for f in base.FACES if f != row["face"])
    for name, faces in (("open", base.FACES), ("withheld", others)):
        out[name], out[name + "_text"] = margin(seen, row["got"], faces) if seen else (None, None)
    return out


def summary(rows):
    out = {}
    for name in ("open", "withheld"):
        out[name] = {}
        for arm, (needed, allowed) in LINES.items():
            # A reading that cannot be drawn at the ink's width is never referred.
            part = [dict(r, m=-1.0 if r[name] is None else r[name]) for r in rows if r["arm"] == arm]
            silent = [r for r in part if r["silent"]]
            correct = [r for r in part if r["correct"]]
            best = separate([r["m"] for r in silent], [r["m"] for r in correct], allowed)
            limit = best["threshold"]
            out[name][arm] = dict(best, silent=len(silent), numeric_correct=len(correct),
                                  met=best["caught"] >= needed, undrawn=sum(r["m"] < 0 for r in part),
                                  above_zero=dict(silent=sum(r["m"] > 0 for r in silent),
                                                  correct=sum(r["m"] > 0 for r in correct)),
                                  repaired=sum(r[name + "_text"] == r["ref"] for r in silent),
                                  caught_kinds=dict(Counter(r["kind"] for r in silent
                                                            if limit is not None and r["m"] > limit)))
        out[name]["passes"] = all(out[name][arm]["met"] for arm in LINES)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("stage", "run", "score", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    ledger, meta = silentnum.load_stage(args.stage)
    observed = silentnum.load_run(args.run)
    base.require(len(observed) == meta["unique_inputs"], "incomplete observations")
    emissions = silentnum.reconstruct(ledger, observed)
    silentnum.validate(ledger, emissions, args.score)
    todo = list(words(ledger, emissions, args.stage))
    with args.out.open("x") as out:
        with Pool(min(24, max(1, (os.cpu_count() or 2) // 2))) as pool:
            rows = pool.map(measure, todo, chunksize=4)
        result = dict(summary=summary(rows), rows=rows, pages_sha256=meta["pages_sha256"])
        json.dump(result, out, sort_keys=True, ensure_ascii=False)
    print(json.dumps(result["summary"], sort_keys=True, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
