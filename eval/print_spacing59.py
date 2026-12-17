"""Build or replay the private study 59 arrays and crossed line development panel."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, features

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import print_spacing59_keys as k
import print_tracking as previous
import ink
import line_training_data as training
import robust_ink

t, check = k.t, k.check
PLANS = dict(train="87f9a23d083926164cc6a58d2b87686210d0a3bf24974b602c19feaf0f6c35b1",
             dev="c73970b70e61743439071f658ad22fa3ad4426d01a3708499b8682286e14daa8")
DARK = dict(strong=171, soft=93, rule=141, faint=47, noise=129)


def ordinary_gaps(row, piece, split):
    """Measured blank columns after rasterization, in the frozen view order."""
    rng = Random(row["group"]+"/ordinary/"+piece["kind"])
    size, n = row["size"], len(piece["tokens"])-1
    check(n >= 2 and split in k.BANDS, "Need at least three terms")
    if split == "train":
        compact = [round(size*rng.uniform(.30, .40)) for _ in range(n)]
        middle = [round(size*rng.uniform(.17, .23)) for _ in range(n)]
        narrow = [max(1, round(size*rng.uniform(.045, .105))) for _ in range(n)]
        uneven = [rng.choice((m, c)) for m, c in zip(middle, compact)]
        short, long = rng.sample(range(n), 2)
        uneven[short], uneven[long] = narrow[short], round(size*rng.uniform(.45, .60))
    else:
        # Equal-spacing contrasts and an independently permuted short/long mix.
        compact = [round(size*.355)]*n
        middle = [round(size*.195)]*n
        narrow = [max(1, round(size*.075))]*n
        uneven = [round(size*r) for r in (.055, .565, .24, .105)[:n]]
        rng.shuffle(uneven)
    views = (compact, middle, narrow, uneven)
    check(len({tuple(v) for v in views}) == 4 and min(map(min, views)) > 0, "Duplicated or touching words")
    return dict(zip(k.VIEWS, views, strict=True))


def code_gaps(row, piece):
    """Match the flanks and total width across a one-code and a two-code rendering."""
    rng = Random(row["group"]+"/code")
    size, slot = row["size"], piece["slot"]
    left, right = piece["pair"]
    center, n = len(left)-1, len(left+right)-1
    outer = [round(size*rng.uniform(.21, .415)) for _ in piece["tokens"]]
    c, inc = round(.105*size), round(.12*size)
    compensate = set(rng.sample([i for i in range(n) if i != center], inc))
    views = {}
    for j, name in enumerate(k.CODES):
        pitch = c + (j//2)*inc
        gaps = [pitch + (j%2)*(inc*(i == center) - (i in compensate)) for i in range(n)]
        check(min(gaps) > 0 and sum(gaps) == n*pitch, "Lost pitch or touching code characters")
        views[name] = outer[:slot]+gaps+outer[slot:]
    return views


def canvas(row, kind):
    rng = Random(row["group"]+"/paper/"+kind)
    style = row["paper"] if kind != "negative" else ("rule" if row["ruled"] else "plain")
    bg = Image.new("L", tuple(row.get("dimensions", (1920, 108))), rng.randint(224, 247))
    if style == "noise":
        data = rng.randbytes(bg.width*bg.height).translate(bytes(125+i*7//256 for i in range(256)))
        bg = ImageChops.add(bg, Image.frombytes("L", bg.size, data), offset=-128)
    if style == "rule":
        ImageDraw.Draw(bg).line((9, bg.height-8, bg.width-10, bg.height-8), fill=116)
    return bg, style


@lru_cache(maxsize=8192)
def stamp(text, face, size, strength):
    if t.render.language(text) == "bn":
        shaper(face).glyphs(text)
    inked, _, y = previous.cr.shape(text, face, size, 0, 0)
    inked = inked.point([round(i*strength/255) for i in range(256)])
    box = inked.getbbox()
    check(box and inked.getextrema()[1] > 22, "Empty stamp")
    return inked.crop(box), y+box[1]


shaper = lru_cache(maxsize=4)(t.sy.Shaper)


def compose(bg, stamps, gaps):
    check(len(gaps) == len(stamps)-1 and min(gaps) >= 1, "Invalid whitespace")
    width = sum(mask.width for mask, _ in stamps) + sum(gaps)
    top = min(y for _, y in stamps)
    h = max(y+mask.height for mask, y in stamps)-top
    x, baseline = (bg.width-width)//2, (bg.height-h)//2-top
    check(x > 0 and baseline+top > 9, "Unbounded line")
    image, boxes = bg.copy(), []
    for (mask, dy), gap in zip(stamps, [0, *gaps], strict=True):
        x += gap
        y = baseline+dy
        box = [x, y, x+mask.width, y+mask.height]
        patch = ImageChops.subtract(bg.crop(box), mask)
        check(ImageChops.subtract(bg.crop(box), patch).tobytes() == mask.tobytes(), "Changed raster")
        image.paste(patch, box)
        boxes.append(box)
        x = box[2]
    check(abs(boxes[0][0]-(bg.width-boxes[-1][2])) <= 1, "Off-center words")
    return image, boxes, baseline


def render(row, piece, split):
    """Shape every ordinary token once. Only the code uses separate digit masks."""
    kind = piece["kind"]
    bg, paper = canvas(row, kind)
    attrs = dict(group=row["group"], kind=kind, paper=paper, face=row["face"], size=row["size"])
    if kind == "negative":
        yield bg, dict(attrs, view="negative", words=[], roles=[], label="", blank=True,
                       script=None, code_indices=[], glyphs=[], pivot=None, baseline=None)
        return
    tokens, single = piece["tokens"].copy(), piece["roles"]
    code = kind == "target"
    if code:
        lo, hi = piece["pair"]
        slot, n = piece["slot"], len(lo+hi)
        tokens[slot:slot] = list(lo+hi)
        views = code_gaps(row, piece)
    else:
        views = ordinary_gaps(row, piece, split)
    stamps = [stamp(w, row["face"], row["size"], DARK[paper]) for w in tokens]
    for name, gaps in views.items():
        image, boxes, baseline = compose(bg, stamps, gaps)
        roles, text, glyphs, indices = single, tokens, [], []
        if code:
            two = name.endswith("_two")
            glyphs = boxes[slot:slot+n]
            segments = [glyphs[:len(lo)], glyphs[len(lo):]] if two else [glyphs]
            indices = list(range(slot, slot+len(segments)))
            boxes[slot:slot+n] = [previous.enclose(part) for part in segments]
            text = list(k.labels(piece))[int(two)]
            roles = single[:slot]+["code"]*len(segments)+single[slot:]
        words = [dict(text=w, box=b) for w, b in zip(text, boxes, strict=True)]
        t.boundary.verify(image, words, bg)
        yield image, dict(attrs, view=name, words=words, roles=roles, label=" ".join(text), blank=False,
                          script=piece.get("script"), code_indices=indices, glyphs=glyphs,
                          pivot=len(lo) if code else None, baseline=baseline)


def measured(image, ref):
    """No view may change a masked ink column or the ownership of any candidate."""
    line = robust_ink.RobustLine.observe(np.asarray(image))
    flags = line.targets(ref["words"])
    geom = list(training.geometry(line))
    check(0 < len(flags) == len(geom) <= 51, "Gap budget exceeded")
    fixed = [(None if flag else vector[0], *vector[1:]) for flag, vector in zip(flags, geom)]
    foreground = line.ink[:, line.ink.any(axis=0)].tobytes()
    signature = (image.size, ref["label"], ref["baseline"], flags, fixed, foreground)
    return line, flags, geom, signature


def paired_training(row):
    observed = []
    for image, ref in render(row, row, "train"):
        line, flags, geom, signature = measured(image, ref)
        if observed:
            check(baseline == signature, "Mismatched candidate masks or labels")
        else:
            baseline = signature
        observed.append((image, ref, line, flags, geom))
    check(tuple(v[1]["view"] for v in observed) == k.VIEWS, "Incomplete training schedule")
    return observed


class Storage(previous.Storage):
    """Use the shared create-exclusive / byte replay checks at a new private root."""
    def __init__(self, root, child, verify):
        check(not any((p/".git").exists() for p in (root.resolve(), *root.resolve().parents)),
              "Keep the stage outside Git")
        self.root, self.verify, self.files = root, verify, set()
        for path in (root.parent, root, root/child):
            if not verify and path != root.parent:
                path.mkdir(mode=0o700)
            check(not path.is_symlink() and path.is_dir() and not path.stat().st_mode & 0o077
                  and path.stat().st_uid == os.getuid(), "Expected owner-only storage")

    def finish(self):
        check({p for p in self.root.rglob("*") if p.is_symlink() or p.is_file()} == self.files,
              "Extra or missing artifacts")


def identify(image, pool, used):
    info, raw = previous.png(image)
    pixels = sha256(f"{image.width}x{image.height}\0".encode()+image.tobytes()).hexdigest()
    digest = info["id"]
    check(digest not in used["images"] and digest not in pool["images"] and pixels not in used["pixels"],
          "Repeated line pixels or PNG")
    used["images"].add(digest)
    used["pixels"].add(pixels)
    return info, raw


def training_groups(rows, pool, planned, rejected):
    # A long line is replaced in its entirety. Do not truncate any view.
    bank = None
    for i, row in enumerate(rows):
        for attempt in range(32):
            candidate = row if not attempt else k.redraw(row, attempt, bank, planned, pool)
            if candidate is None:
                rejected.append(dict(index=i, attempt=attempt, reason="Blocked redraw"))
                continue
            try:
                views = paired_training(candidate)
            except ValueError as e:
                if str(e) not in ("Gap budget exceeded", "Mismatched candidate masks or labels",
                                  "Missing whitespace boundary", "Invisible reference word",
                                  "Unowned ink in training field", "Unbounded line"):
                    raise
                rejected.append(dict(index=i, attempt=attempt, reason=str(e)))
                if bank is None:
                    bank = k.decks("train", pool, Random(k.VERSION+"/redraw"))
                continue
            if attempt:
                planned["labels"].add(k.key(" ".join(candidate["tokens"])))
                planned["families"].update(t.spacing.family(w) for w in candidate["tokens"])
            yield candidate, views
            break
        else:
            raise ValueError("Failed to supply a complete training stratum")


def train(store, rows, pool, used):
    masks, geometry, truth, offsets = [], [], [], [0]
    ledger, rejected, final = [], [], []
    planned = used.copy()
    used.update(k.inventories())
    for row, views in training_groups(rows, pool, planned, rejected):
        k.reserve(row, "train", pool, used)
        final.append(row)
        for image, ref, line, flags, geom in views:
            info, _ = identify(image, pool, used)
            ledger.append(dict(ref, **info, flags=flags, extent=line.extent, gaps=line.gaps))
            for (mask, ratio), fields in zip(line.contexts(), geom, strict=True):
                check(ratio == fields[0], "Inconsistent candidate scale")
                masks.append(mask)
                geometry.append(fields)
            truth.extend(flags)
            offsets.append(len(truth))
    check(len(masks) == len(truth) and len(offsets) == 4097, "Incomplete ordinary data")
    pins = {}
    for name, values, dtype in (("masks", masks, np.uint8), ("geometry", geometry, np.float32),
                                ("targets", truth, np.uint8), ("offsets", offsets, np.int32)):
        buffer = BytesIO()
        np.save(buffer, np.asarray(values, dtype=dtype), allow_pickle=False)
        pins[name+".npy"] = store.save("train/"+name+".npy", buffer.getvalue())
    check(k.totals(rows) == k.totals(final), "Changed factor distribution")
    files = {"plan.jsonl": store.save("plan.jsonl", t.encoded(ledger)),
             "rejected.jsonl": store.save("rejected.jsonl", t.encoded(rejected)),
             "realized.jsonl": store.save("realized.jsonl", t.encoded(final))}
    return dict(views=k.VIEWS, arrays=pins, gaps=len(truth), positives=sum(truth),
                longest=int(np.diff(offsets).max()), groups=len(rows), lines=len(ledger),
                control=[0, 0, 0, 0], varied=[0, 1, 2, 3],
                rejects=dict(Counter(r["reason"] for r in rejected))), files


def page_map(row, bands, spacing, view):
    """A page is the original grayscale rows concatenated in placement order."""
    width, h = row["dimensions"]
    y, lines, digest = 0, [], sha256()
    check(sorted(row["order"]) == sorted((*k.KINDS, "target", "negative")), "Wrong page bands")
    for kind in row["order"]:
        source = view if kind == "target" else "negative" if kind == "negative" else spacing
        image, ref = bands[kind, source]
        check(image.mode == "L" and image.size == (width, h), "Wrong page dimensions")
        digest.update(image.tobytes())
        placed = [dict(text=w["text"], box=[a, b+y, c, d+y])
                  for w in ref["words"] for a, b, c, d in [w["box"]]]
        lines.append(dict(id=ref["id"], words=placed, crop=[0, y, width, y+h]))
        y += h
    return dict(group=row["group"], spacing=spacing, view=view, width=width, height=y,
                lines=lines, pixel_sha256=digest.hexdigest())


def dev(store, rows, pool, used):
    refs, pages, appearances = [], [], Counter()
    for row in rows:
        bands = {}
        for piece in [*row["lines"], dict(kind="negative")]:
            for image, attrs in render(row, piece, "dev"):
                info, raw = identify(image, pool, used)
                ref = dict(info, **attrs)
                bands[ref["kind"], ref["view"]] = image, ref
                refs.append(ref)
                store.save("inputs/"+info["img"], raw)
        for spacing, view in product(k.VIEWS, k.CODES):
            page = page_map(row, bands, spacing, view)
            appearances.update(line["id"] for line in page["lines"])
            pages.append(page)
    check(len(refs) == 5376 and len(pages) == len({p["pixel_sha256"] for p in pages}) == 4096
          and all(appearances[r["id"]] == (16 if r["blank"] else 4) for r in refs),
          "Unexpected development coverage")
    refs.sort(key=lambda r: r["id"])
    blind = [{n: r[n] for n in ink.KEYS} for r in refs]
    pins = {"manifest.jsonl": store.save("manifest.jsonl", t.encoded(refs)),
            "pages.jsonl": store.save("pages.jsonl", t.encoded(pages)),
            "inputs/manifest.jsonl": store.save("inputs/manifest.jsonl", t.encoded(blind))}
    check(ink.manifest(store.root/"inputs", pins["inputs/manifest.jsonl"]) == blind, "Blind order changed")
    return dict(images=len(refs), pages=len(pages), words=sum(len(r["words"]) for r in refs),
                placed_words=sum(len(line["words"]) for p in pages for line in p["lines"]),
                inputs_sha256=pins["inputs/manifest.jsonl"], manifest_sha256=pins["manifest.jsonl"]), pins


def compare(used, path, expected):
    """Allow only the training inventory receipt and its seven opaque files across splits."""
    check(not path.is_symlink() and ink.digest(path) == expected, "Unexpected inventory digest")
    proof = json.loads(path.read_bytes())
    check(proof["split"] == "train" and proof["plan"] == PLANS["train"] and
          set(proof["pins"]) == set(used), "Incomplete training inventory")
    for name, pin in proof["pins"].items():
        old, _ = t.sy.exclusions([path.parent/(name+".sha256")], pin)
        check(not old & used[name], "Shared training and development "+name)


def stage(lab, split, out, train_inventory=None, pin=None, verify=False):
    train_split = split == "train"
    check(split in PLANS and ((train_inventory is None and pin is None) if train_split else
                              (train_inventory is not None and pin is not None)), "Expected training inventory for dev")
    check(features.check("raqm") and len(previous.cr.FONTS) == 8 and
          all(ink.digest(p) == h for p, h in previous.cr.FONTS.values()), "Changed fonts or RAQM")
    pool = k.guards(lab)
    rows, used = k.plan(pool, split)
    requested = t.encoded(rows)
    check(sha256(requested).hexdigest() == PLANS[split], "Changed source plan")
    store = Storage(out, "train" if train_split else "inputs", verify)
    source = store.save("sources.jsonl", requested)
    stats, files = (train if train_split else dev)(store, rows, pool, used)
    files["sources.jsonl"] = source
    if not train_split:
        compare(used, train_inventory, pin)
    opaque = {}
    for kind, values in used.items():
        check(values, "Empty inventory")
        name = kind+".sha256"
        files[name] = opaque[kind] = store.save(name, "".join(k+"\n" for k in sorted(values)).encode())
    files["inventories.json"] = store.save("inventories.json",
        t.encoded([dict(split=split, plan=source, pins=opaque)]))
    modules = (k, k.prior, k.prior.fields, t, t.cw, t.spacing, t.render, t.sy, t.vocab, t.boundary,
               previous, previous.cr, ink, training, robust_ink)
    scripts = [Path(__file__), *(Path(m.__file__) for m in modules)]
    receipt = dict(version=k.VERSION, split=split, plan=source, counts=k.totals(rows),
                   scripts={f.name: ink.digest(f) for f in scripts}, guard=k.GUARD,
                   python=sys.version.split()[0], numpy=np.__version__, pillow=t.render.pillow_version,
                   fonts={p.name: h for p, h in previous.cr.FONTS.values()},
                   raqm=features.version("raqm"), freetype=features.version("freetype2"),
                   harfbuzz=shaper(t.cw.FACES[0]).hb.VERSION_STRING, train_inventory=pin,
                   **({"local": files} if train_split else {"files": files}), **stats)
    name = "train/hashes.json" if train_split else "summary.json"
    receipt_pin = store.save(name, t.encoded([receipt]))
    store.finish()
    return dict(split=split, receipt=receipt_pin, inventories=files["inventories.json"],
                realized=files.get("realized.jsonl"), **stats)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("split", choices=PLANS)
    cli.add_argument("out", type=Path)
    cli.add_argument("--train-inventory", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--verify", action="store_true")
    print(t.render.encode(stage(**vars(cli.parse_args()))))
