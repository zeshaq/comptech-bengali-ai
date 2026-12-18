"""Offline printed-lines page preparation and aggregate original-frame OCR evaluation."""
import argparse
import base64
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets

from PIL import Image, ImageChops

if __package__:
    from . import printed_evidence as geometry, reader_line_content as reader
else:
    import printed_evidence as geometry
    import reader_line_content as reader

SOURCE = "905fec500343b0dfbcf1f9af5be22e2b813cdfd63d4f2fed91c330076a87171a"
READER = "0f0e18cd95a66b09354f01d116af5885a710526d"
PINS = {"reader_line_content.py": "cb19af02645d4234d01fea2ebd41276457187e6cc08077b18bb0f2595f574611",
        "reader_gateway.py": "858c803bd9aba042b323d987c5a2a7812ff6ade97ee78d38be99cc8b4e1f8e98",
        "printed_evidence.py": "75b9d83b40c6702fc10a3a64f2ba2c36299db57574068e8f487c3eadc5a9ffd8"}
W, H = 832, 864
STYLES = ("sans-regular", "serif-regular", "sans-bold", "serif-bold")
KINDS = ("value", "role", "distractor", "absent")
FIELDS = ("নম্বর", "মোট", "তারিখ")
TURNS = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def encode(row):
    return (json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def checked(path, pin):
    raw = reader.read(path)
    require(digest(raw) == pin, "unrecognized input bytes")
    return raw


def source(root):
    """Open only the frozen synthetic PNGs, manifest, source document order and word coordinates."""
    require(reader.READER == READER, "changed Reader archive revision")
    for name, stamp in PINS.items():
        checked(Path(__file__).with_name(name), stamp)
    meta = reader.parse(checked(root / "metadata.json", SOURCE))

    def rows(key, name):
        data = checked(root / name, meta[key + "_sha256"])
        return list(map(reader.parse, data.splitlines()))

    refs, docs = rows("refs", "refs.jsonl"), rows("receipts", "receipts.jsonl")
    manifest = rows("inputs", "inputs/manifest.jsonl")
    inputs = {}
    for ref, item in zip(refs, manifest, strict=True):
        key = item["id"]
        require(item.keys() == reader.IDENTITY and all(ref[k] == item[k] for k in item)
                and key == item["image_sha256"] and item["img"] == key + ".png", "unexpected source binding")
        raw = checked(root / "inputs" / item["img"], key)
        with Image.open(BytesIO(raw)) as image:
            require(image.mode == "L" and image.format == "PNG" and image.size == (item["width"], item["height"]),
                    "unexpected original crop")
            inputs[key] = image.copy(), ref
    require(len(inputs) == 432 and len(docs) == 96 and all(len(d["lines"]) == 8 for d in docs),
            "wrong receipt population")
    return inputs, docs


def orientation(doc):
    s = STYLES.index(doc["style"])
    k = (0, 2, 3, 1)[KINDS.index(doc["kind"])]
    f = (0, 3, 1)[FIELDS.index(doc["focus"])]
    return 90 * ((s + k + f) % 4)


def turn_box(box, turn, width=W, height=H):
    """Map an upright half-open rectangle to the counterclockwise original canvas."""
    x, y, u, v = box
    for _ in range(turn // 90):
        x, y, u, v = y, width - u, v, width - x
        width, height = height, width
    require(0 <= x < u <= width and 0 <= y < v <= height, "invalid original rectangle")
    return [x, y, u, v]


def rotate(image, turn):
    return image.transpose(TURNS[turn // 90]) if turn else image


def compose(doc, inputs):
    """Use full unscaled input rasters with their existing margins and paper tone."""
    turn = orientation(doc)
    paper = inputs[doc["lines"][0]][0].getpixel((0, 0))
    page = Image.new("L", (W, H), paper)
    gold = []
    for index, key in enumerate(doc["lines"]):
        image, ref = inputs[key]
        require(image.width <= W - 64 and image.height <= 100 and image.getpixel((0, 0)) == paper,
                "unsupported source slot")
        x, y = 32, 32 + index * 100 + (100 - image.height) // 2
        page.paste(image, (x, y))

        def lift(b):
            a, t, u, v = b
            return turn_box((x+a, y+t, x+u, y+v), turn)

        mask = ImageChops.difference(image, Image.new("L", image.size, paper))
        words = [dict(text=w["text"], box=lift(w["box"])) for w in ref["words"]]
        gold.append(dict(crop=key, slot=lift([0, 0, *image.size]), text=ref["label"],
                         box=lift(mask.getbbox()), words=words))
    original = rotate(page, turn)
    for row in gold:
        child = rotate(original.crop(row["slot"]), (-turn) % 360)
        require(child.tobytes() == inputs[row["crop"]][0].tobytes(), "source pixels changed")
    return original, gold


def prepare(engine, encoded, turn, nonce):
    """Reader printed-lines path. No reference geometry, role or line count is provided."""
    result = dict(clockwise=turn, nonce=nonce, copy=None, bands=[], error=None)
    try:
        w, h, pixels = engine.png.decode(encoded)
        copy, pixels = engine.layout.prepare_with_pixels(w, h, pixels, turn)
    except ValueError:
        result["error"] = "invalid_image"
        return result, None, {}
    prepared = base64.b64decode(copy.pop("image_base64"), validate=True)
    result.update(copy=copy, prepared_sha256=digest(prepared))
    w, h = copy["width"], copy["height"]
    bands = engine.layout.line_bands(w, h, pixels)
    if not bands:
        result["error"] = "no_lines" if bands == [] else "too_many_lines"
        return result, prepared, {}
    crops = {}
    for i, (top, bottom) in enumerate(bands):
        raw = base64.b64decode(engine.layout.line_png(w, pixels, top, bottom), validate=True)
        key = digest(raw)
        bounds = [0, top, w, bottom]
        version = f"{copy['copy_version']}-line-v1-{nonce}-{i}"
        require(engine.identifier(version), "invalid preassigned crop version")
        original = turn_box(bounds, turn, w, h)
        require(original == engine.layout.original_bounds(bounds, w, h, turn), "band mapping failed")
        result["bands"].append(dict(id=key, bounds=bounds, original=original, crop_version=version))
        with Image.open(BytesIO(raw)) as band:
            require(band.mode == "L" and band.size == (w, bottom - top)
                    and band.tobytes() == pixels[top*w:bottom*w], "band changed on encoding")
        if not (4 <= w <= 2048 and 4 <= bottom - top <= 256):
            result["error"] = "model_input_size"
        crops[key] = raw
    return result, prepared, {} if result["error"] else crops


def coverage(page):
    """Score detected band coverage after preparation. Never use it to select crops."""
    owners = []
    for band in page["bands"]:
        a, b, c, d = band["original"]
        owners.append([i for i, row in enumerate(page["gold"]) for x, y, u, v in [row["box"]]
                       if x < c and u > a and y < d and v > b])
    overlap = Counter(i for indices in owners for i in indices)
    contained = 0
    for row in page["gold"]:
        x, y, u, v = row["box"]
        contained += any(a <= x and b <= y and c >= u and d >= v
                         for a, b, c, d in (band["original"] for band in page["bands"]))
    n = len(page["gold"])
    return Counter(pages=1, gold_lines=n, bands=len(owners), missed=n-len(overlap),
                   split=sum(v > 1 for v in overlap.values()), fully_contained=contained,
                   extra=sum(not indices for indices in owners), merged=sum(len(indices) > 1 for indices in owners),
                   complete=int(owners == [[i] for i in range(n)] and contained == n))


def build(repository, receipts, nonces):
    inputs, docs = source(receipts)
    require(len(nonces) == len(set(nonces)) == len(docs)
            and all(re.fullmatch("[a-f0-9]{32}", n) for n in nonces), "invalid page versions")
    pages, files, crops = [], {}, {}
    errors, counts, angles = Counter(), Counter(), Counter()
    versions = set()
    with reader.pinned(repository) as engine:
        for doc, nonce in zip(docs, nonces, strict=True):
            image, gold = compose(doc, inputs)
            turn = orientation(doc)
            encoded = engine.png.encode(*image.size, image.tobytes())
            raw = base64.b64decode(encoded, validate=True)
            key = digest(raw)
            files["originals/" + key + ".png"] = raw
            page, prepared, items = prepare(engine, encoded, turn, nonce)
            if prepared is not None:
                files["copies/" + page["prepared_sha256"] + ".png"] = prepared
            if page["error"]:
                errors[page["error"]] += 1
            crops.update(items)
            versions.update(b["crop_version"] for b in page["bands"])
            page.update(original_sha256=key, width=image.width, height=image.height, gold=gold,
                        **{k: doc[k] for k in ("id", "style", "pair", "member", "kind", "changed_line", "changed_word")})
            pages.append(page)
            counts.update(coverage(page))
            angles[str(turn)] += 1
    require(len(versions) == counts["bands"] and len({p["original_sha256"] for p in pages}) == 96
            and angles == {str(turn): 24 for turn in range(0, 360, 90)}, "missing original, turn or crop version")
    manifest = []
    for key, raw in sorted(crops.items()):
        with Image.open(BytesIO(raw)) as png:
            manifest.append(dict(id=key, img=key + ".png", image_sha256=key, width=png.width, height=png.height))
        files["inputs/" + key + ".png"] = raw
    files["inputs/manifest.jsonl"] = blind = b"".join(map(encode, manifest))
    files["pages.jsonl"] = records = b"".join(map(encode, pages))
    meta = dict(version="reader-receipts-1", reader=READER, source_sha256=SOURCE, scripts=PINS,
                harness_sha256=digest(reader.read(Path(__file__))), inputs_sha256=digest(blind),
                pages_sha256=digest(records), coverage=counts, clockwise=angles, preparation_failures=errors,
                unique_inputs=len(manifest), words=sum(len(row["words"]) for p in pages for row in p["gold"]))
    files["metadata.json"] = encode(meta)
    return pages, files, meta


def check_tree(root, files):
    names = {p.relative_to(root).as_posix() for p in root.rglob("*")}
    require(not root.is_symlink() and names == set(files) | {"inputs", "originals", "copies"}
            and all(not (root / name).is_symlink() for name in names)
            and all(reader.read(root / name) == data for name, data in files.items()), "changed stage")


def stage(repository, receipts, root):
    parent = root.parent.resolve(strict=True)
    require(not root.exists() and not root.is_symlink() and not root.resolve().is_relative_to(receipts.resolve())
            and parent.stat().st_uid == os.getuid() and not parent.stat().st_mode & 0o077
            and not any((d / ".git").exists() for d in (parent, *parent.parents)), "use a fresh private stage")
    _, files, meta = build(repository, receipts, [secrets.token_hex(16) for _ in range(96)])
    root.mkdir(mode=0o700)
    for name in ("inputs", "originals", "copies"):
        (root / name).mkdir(mode=0o700)
    for name, raw in files.items():
        with (root / name).open("xb") as stream:
            stream.write(raw)
    check_tree(root, files)
    return dict(meta, lock_sha256=digest(files["metadata.json"]))


def verify(repository, receipts, root, lock_sha):
    lock = reader.parse(checked(root / "metadata.json", lock_sha))
    saved = checked(root / "pages.jsonl", lock["pages_sha256"])
    nonces = [reader.parse(row)["nonce"] for row in saved.splitlines()]
    pages, files, meta = build(repository, receipts, nonces)
    check_tree(root, files)
    return pages, dict(meta, lock_sha256=lock_sha)


def match(gold, predicted):
    """Solve the same one-to-one IoU assignment over each nonempty connected component."""
    # A page may have dozens of words. A page-wide subset DP would be exponential.
    forward, backward = defaultdict(set), defaultdict(set)
    for i, ref in enumerate(gold):
        for j, word in enumerate(predicted):
            if 2 * geometry.iou(ref["box"], word["box"]) >= 1:
                forward[i].add(j)
                backward[j].add(i)
    pending, pairs = set(forward), []
    while pending:
        left, right, stack = set(), set(), [min(pending)]
        while stack:
            i = stack.pop()
            if i in left:
                continue
            left.add(i)
            for j in forward[i]:
                if j not in right:
                    right.add(j)
                    stack.extend(backward[j])
        pending -= left
        a, b = sorted(left), sorted(right)
        local = geometry.match([gold[i] for i in a], [predicted[j] for j in b])
        pairs.extend((b[j], a[i]) for j, i in local)
    return sorted(pairs)


def quality(gold, predicted, digits=False):
    pairs = match(gold, predicted)
    answers = {i: predicted[j]["text"] for j, i in pairs}
    hits = sum(answers.get(i) == row["text"] for i, row in enumerate(gold))
    complete = len(pairs) == len(gold) == len(predicted)
    ordered = complete and all(i == j for j, i in pairs)
    counts = Counter(reference=len(gold), emitted=len(predicted), matched=len(pairs), exact=hits,
                     missed=len(gold)-len(pairs), extra=len(predicted)-len(pairs), wrong=len(pairs)-hits,
                     ordered=int(ordered), ordered_exact=int(ordered and hits == len(gold)))
    if digits:
        for i, item in enumerate(gold):
            counts.update(geometry.digit_counts(item["text"], answers.get(i, "")))
        used = {j for j, _ in pairs}
        counts["extra_digit_words"] = sum(j not in used and bool(geometry.digits(w["text"]))
                                           for j, w in enumerate(predicted))
    return counts, answers


def replay(engine, page, lookup):
    """Score only whole pages. Exercise all supplied occurrences to count reasons for refusal."""
    gold = page["gold"]
    words = [word for row in gold for word in row["words"]]
    lines, rejected = [], Counter()
    if not page["error"]:
        for band in page["bands"]:
            item, obs, scores = lookup[band["id"]]
            _, top, width, bottom = band["bounds"]
            require((item["width"], item["height"]) == (width, bottom-top), "changed crop shape")
            try:
                line = reader.exercise(engine, item, obs, scores, band["crop_version"],
                                       top=top, copy=page["copy"])
            except reader.Rejected as exc:
                rejected[str(exc)] += 1
            else:
                lines.append(line)
    discarded = len(lines) if rejected else 0
    if rejected:
        lines = []

    def node(item):
        return dict(text=item["text"], box=item["original_box"]["bounds"])

    line_counts, _ = quality(gold, [node(line) for line in lines])
    word_counts, assigned = quality(words, [node(w) for line in lines for w in line["words"]], digits=True)
    counts = Counter(pages=1, preparation_failed=int(bool(page["error"])), content_failed=int(bool(rejected)),
                     content_accepted=int(bool(lines)), rejected_crops=rejected.total(), discarded_lines=discarded,
                     text_exact=int([line["text"] for line in lines] == [line["text"] for line in gold]),
                     positioned_exact=int(line_counts["ordered_exact"] and word_counts["ordered_exact"]))
    return dict(pages=counts, lines=line_counts, words=word_counts, rejected=rejected), assigned


def summarize(pages, triples, engine):
    lookup = {item["id"]: (item, obs, scores) for item, obs, scores in triples}
    groups, pairs = {}, {}
    for page in pages:
        result, assigned = replay(engine, page, lookup)
        for key in ("all", "cw" + str(page["clockwise"]), page["style"]):
            group = groups.setdefault(key, {name: Counter() for name in result})
            for name, counts in result.items():
                group[name].update(counts)
        i = page["changed_line"]
        word = sum(len(line["words"]) for line in page["gold"][:i]) + page["changed_word"]
        truth = page["gold"][i]["words"][page["changed_word"]]["text"]
        pairs.setdefault(page["pair"], []).append((assigned.get(word), truth, result["pages"]["positioned_exact"]))
    edits = Counter()
    for (x, a, first), (y, b, second) in pairs.values():
        require(a != b, "missing A/B intervention")
        edits.update(pairs=1, both_pages_exact=int(first and second), both_edits_located=int(x is not None and y is not None),
                     both_edits_exact=int(x == a and y == b), observed_change=int(bool(x and y and x != y)))
    return dict(groups=groups, edited_word=edits)


def score(repository, receipts, root, lock_sha, observations, scored):
    pages, meta = verify(repository, receipts, root, lock_sha)
    triples, stamps = reader._inputs(root / "inputs", observations, scored, meta["inputs_sha256"])
    with reader.pinned(repository) as engine:
        return dict(study=meta, **stamps, **summarize(pages, triples, engine))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("stage", "verify", "score"):
        cmd = sub.add_parser(action)
        cmd.add_argument("receipts", type=Path)
        cmd.add_argument("root", type=Path)
        cmd.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
        if action != "stage":
            cmd.add_argument("--lock-sha", required=True)
        if action == "score":
            cmd.add_argument("--observations", type=Path, required=True)
            cmd.add_argument("--scored", type=Path, required=True)
    args = parser.parse_args()
    paths = (args.reader, args.receipts, args.root)
    if args.action == "stage":
        report = stage(*paths)
    elif args.action == "verify":
        _, report = verify(*paths, args.lock_sha)
    else:
        report = score(*paths, args.lock_sha, args.observations, args.scored)
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
