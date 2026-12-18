"""Study 99. Freeze invented, strictly parsed receipt reviews before counting roles.

In a fresh Python -IB:
    reader_role99.py collect READER_REPO GATEWAY_REPO NEW_PRIVATE_DIRECTORY
    reader_role99.py score PRIVATE_DIRECTORY RECEIPT_SHA256 NEW_REPORT_JSON
No HTTP requests, model, real pages or credentials. All files are private.
"""
import argparse
from base64 import b64decode, b64encode
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
PINS = {
    "READER-ROLE99.md": "4cf2055c983cc53253b56c67d818aa33cb021e8feb589b4e34cc66e3e4d33754",
    "reader_pilot_transport.py": "75018f3be0d5bace48886611114116430dd3454ed40c48fdd50b8deb5ac4ff9b",
    "reader_pilot_projection.py": "c466c3efdbe243bc171bbe0679288eece205635bdd6afbdc3276bac58e621d30",
    "reader_pilot_replay.py": "18817486bbbcc3ac4402f35d475797ee1bd09f951777a34842f6afdb6884b390",
    "reader_pilot_sheet.py": "2e8d0143d6b3903fe520288c977d067afa41aeb036a994744676eae44038d13d",
    "pilot_score.py": "9388c9b421605c96aadf7288ace313d1370d0c8f9ef9a74d1e9640463d9585c0",
    "numeric_safety.py": "e19c4757900f290d025ef02e0e45b34f41c392f3a283483836a9fb9a36e12306",
    "pilot_geometry.py": "2f530b22612e14827e2dcf9435b94c6de451188d42c1677ed01ea37a90a47de5",
    "reader_fields92_adapter.py": "13efadb8089a2a2a1671915d7b6af2962516f4805f8bae0cc37d6aa332572bd4",
    "reader_fields92_metrics.py": "ec5c292908f2eed20c52bff7073ff9d5e215507e809987814cd0fe7b89fb5a7e",
    "reader_fields92.py": "bd75d028af2959eb6dc0baa8fd23393c5d2ac29fcad5ab31f40bc576e5ad94c8",
    "reader_receipt_pages.py": "4d5513879f722066d454c2041c8f4105763abac48f5963ccef2586c6931b21ff",
    "printed_evidence.py": "75b9d83b40c6702fc10a3a64f2ba2c36299db57574068e8f487c3eadc5a9ffd8",
    "reader_line_content.py": "cb19af02645d4234d01fea2ebd41276457187e6cc08077b18bb0f2595f574611",
    "reader_gateway.py": "858c803bd9aba042b323d987c5a2a7812ff6ade97ee78d38be99cc8b4e1f8e98",
}
PACKAGES = {"Pillow": "10.2.0", "h11": "0.16.0", "httpx": "0.28.1", "starlette": "1.3.1"}


def check(ok, reason="Invalid private role evidence"):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode()


def same(a, b):
    check(encode(a) == encode(b))


def authenticate():
    for name, pin in PINS.items():
        file = ROOT/name
        check(not file.is_symlink() and digest(file.read_bytes()) == pin, "Changed frozen source")


authenticate()
if sys.flags.isolated:
    sys.path.insert(0, str(ROOT))
    sys.path.append("/usr/lib/python3/dist-packages")

if __package__:
    from . import reader_fields92_adapter as extraction, reader_pilot_replay as pilot, reader_pilot_sheet as fonts
else:
    import reader_fields92_adapter as extraction
    import reader_pilot_replay as pilot
    import reader_pilot_sheet as fonts

from PIL import Image, ImageDraw, ImageFont, features

transport, projection = pilot.t, pilot.adapter
TURNS = projection.TURNS
ISSUERS = transport.ISSUERS
CONDITIONS = ("faithful", "both", "line_only", "words_only")
ARMS = ("labels", "bounded")
ROLES = ("paid", "due")
W, H, STEP = 320, 128, 64
TO_BENGALI = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
MODEL = "reader-synthetic-" + "a"*40
FILES = ("sources.jsonl", "templates.json", "frames.jsonl", "observations.jsonl")


def identity():
    check(sys.flags.isolated and sys.dont_write_bytecode and sys.version_info[:3] == (3, 12, 3),
          "Use Python 3.12.3 -IB")
    check({k: version(k) for k in PACKAGES} == PACKAGES and features.check("raqm"), "Wrong replay environment")
    check((transport.READER, transport.GATEWAY) == (extraction.READER, extraction.GATEWAY))
    authenticate()
    local = {name: digest((ROOT/name).read_bytes()) for name in ("reader_role99.py", "reader_role99_metrics.py")}
    return dict(study="reader-role-99-v1", sources=PINS | local, python="3.12.3", packages=PACKAGES,
                reader=transport.READER, gateway=transport.GATEWAY, model=MODEL,
                reader_sources=[transport.READER_SOURCES, extraction.READER_SOURCES],
                gateway_sources=[transport.GATEWAY_SOURCES, extraction.GATEWAY_SOURCES])


def template(language, revision, arm):
    """Use only a form revision and its language. Row bands precede any drawing or reading."""
    labels = {"en": ("Paid:", "Due:"), "bn": ("জমা:", "বাকি:")}[language]
    top, bottom = [0, 0, W, STEP], [0, STEP, W, H]
    areas = {"A": (top, bottom), "B": (bottom, top)}[revision]
    check(arm in ARMS)
    fields = [dict(id=key, kind="amount", labels=[label], **({"bounds": box} if arm == "bounded" else {}))
              for key, label, box in zip(ROLES, labels, areas, strict=True)]
    return dict(version=f"roles99-{language}-{revision}-{arm}", fields=fields, tables=[])


def templates():
    return [template(*key) for key in product(("en", "bn"), ("A", "B"), ARMS)]


def spelling(number, script):
    check(script in ("ascii", "bangla", "alternating"))
    if script == "alternating":
        # Start in ASCII, alternating digits across the decimal separator.
        return "".join(c.translate(TO_BENGALI) if i in (1, 4) else c for i, c in enumerate(number))
    return number if script == "ascii" else number.translate(TO_BENGALI)


def panel():
    """One literal source per factorial cell. Keep the word ordinals and tight ink rectangles."""
    faces = {}
    check(features.check("raqm"))
    for script, (name, pin) in fonts.FONTS.items():
        data = (Path("/usr/share/fonts/truetype/noto")/name).read_bytes()
        check(digest(data) == pin)
        faces[script] = ImageFont.truetype(BytesIO(data), 32, layout_engine=ImageFont.Layout.RAQM)
    anchors = {"en": {"paid": "Paid:", "due": "Due:"}, "bn": {"paid": "জমা:", "due": "বাকি:"}}
    seen = set()
    for lang, script, rev, relation in product(("en", "bn"), ("ascii", "bangla", "alternating"),
                                                ("A", "B"), ("distinct", "equal")):
        roles = ("paid", "due") if rev == "A" else ("due", "paid")
        amounts = {"paid": "42.75", "due": "68.31" if relation == "distinct" else "42.75"}
        page = Image.new("L", (W, H), 255)
        rows = []
        for i, role in enumerate(roles):
            words = []
            texts = anchors[lang][role], spelling(amounts[role], script)
            for x, text in zip((16, 156), texts, strict=True):
                mask = Image.new("L", (W, H), 0)
                face = faces["Bengali" if any("\u0980" <= c <= "\u09ff" for c in text) else "Latin"]
                ImageDraw.Draw(mask).text((x, STEP*i+42), text, fill=255, anchor="ls", font=face)
                l, t, r, b = mask.getbbox()
                check(0 < l < r < W and STEP*i < t < b < STEP*(i+1) and
                      (not words or words[-1]["bounds"][2] < l), "Overlapping or clipped word")
                words.append(dict(text=text, bounds=[l, t, r, b]))
                page.paste(0, (0, 0, W, H), mask)
            rows.append(dict(role=role, words=words))
        pixels = page.tobytes()
        check(digest(pixels) not in seen)
        seen.add(digest(pixels))
        yield dict(id=f"{lang}-{script}-{rev}-{relation}", language=lang, script=script, revision=rev,
                   relation=relation, width=W, height=H, rows=rows, pixels=b64encode(pixels).decode())
    check(len(seen) == 24)


def tight(image, rect):
    """Use every nonwhite pixel. Return a rectangle in the enclosing image."""
    l, t, r, b = rect
    check(0 <= l < r <= image.width and 0 <= t < b <= image.height)
    box = image.crop(rect).point(lambda v: 255-v).getbbox()
    check(box is not None, "Empty evidence")
    return [l+box[0], t+box[1], l+box[2], t+box[3]]


def raw_image(encoded):
    with Image.open(BytesIO(b64decode(encoded, validate=True))) as image:
        check(image.mode == "L" and image.format == "PNG" and image.n_frames == 1)
        return image.copy()


def validate_frame(source, frame):
    """Check the archived original, upright and band pixels independently of Reader."""
    turn = frame["turn"]
    check(turn in TURNS and type(turn) is int and source["id"] == frame["id"])
    image = Image.frombytes("L", (W, H), b64decode(source["pixels"], validate=True))
    orig = raw_image(frame["original_png"])
    check(orig.size == ((H, W) if turn % 180 else (W, H)))
    check(orig.rotate(-turn, expand=True).tobytes() == image.tobytes(), "Changed source pixels")
    copy = "contrast-v1" + (f"-cw{turn}" if turn else "")
    check(copy == frame["copy_version"])
    nonce = digest(b64decode(frame["original_png"], validate=True))[:32]
    bound = template(source["language"], source["revision"], "bounded")
    left = image.copy()
    for i, (row, band) in enumerate(zip(source["rows"], frame["bands"], strict=True)):
        top, stop = band["top"], band["bottom"]
        check(type(top) is type(stop) is int and i*STEP <= top < stop <= (i+1)*STEP)
        crop = raw_image(band["png"])
        check(crop.size == (W, stop-top) and crop.tobytes() == image.crop((0, top, W, stop)).tobytes())
        check(band["version"] == f"{copy}-line-v1-{nonce}-{i}")
        field = bound["fields"][ROLES.index(row["role"])]
        same(field["bounds"], [0, i*STEP, W, (i+1)*STEP])
        same(field["labels"], [row["words"][0]["text"]])
        for node in row["words"]:
            box = node["bounds"]
            check(top <= box[1] < box[3] <= stop)
            same(tight(left, box), box)
            original = projection.original(box, 0, W, H, turn)
            same(tight(orig, original), original)
            check(orig.crop(original).rotate(-turn, expand=True).tobytes() == image.crop(box).tobytes())
            left.paste(255, box)
    check(left.getextrema() == (255, 255), "Unassigned source ink")


def frames(sources, engine):
    from reader import layout, png
    for source, turn in product(sources, TURNS):
        pixels = b64decode(source["pixels"], validate=True)
        original = Image.frombytes("L", (W, H), pixels).rotate(turn, expand=True)
        encoded = png.encode(*original.size, original.tobytes())
        width, height, raw = png.decode(encoded)
        copy, upright = layout.prepare_with_pixels(width, height, raw, turn)
        check((copy["width"], copy["height"], upright) == (W, H, pixels))
        check(png.decode(copy["image_base64"]) == (W, H, pixels))
        same(copy["regions"], engine.layout.regions(W, H, pixels))
        pairs = layout.line_bands(W, H, upright)
        check(pairs == engine.layout.line_bands(W, H, pixels) and len(pairs) == 2)
        version = copy["copy_version"]
        nonce = digest(b64decode(encoded, validate=True))[:32]
        bands = [dict(top=t, bottom=b, png=layout.line_png(W, upright, t, b),
                      version=f"{version}-line-v1-{nonce}-{i}") for i, (t, b) in enumerate(pairs)]
        frame = dict(id=source["id"], turn=turn, original_png=encoded, bands=bands, copy_version=version)
        validate_frame(source, frame)
        yield frame


def scripts(source, frame, condition):
    """Only the two specified text channels can change. Use the original pixel bounds in all arms."""
    check(condition in CONDITIONS)
    rows = source["rows"]
    for i, (row, band) in enumerate(zip(rows, frame["bands"], strict=True)):
        anchor, value = row["words"]
        other = rows[1-i]["words"][0]["text"]
        line_anchor = other if condition in ("both", "line_only") else anchor["text"]
        word_anchor = other if condition in ("both", "words_only") else anchor["text"]
        top = band["top"]

        def entry(text, bounds):
            l, t, r, b = bounds
            check(pilot.label(text) == extraction.local.script(text))
            return dict(text=text, bounds=[l, t-top, r, b-top], confidence=.999, script=pilot.label(text))

        a, v = anchor["bounds"], value["bounds"]
        line = entry(line_anchor+" "+value["text"], [a[0], min(a[1], v[1]), v[2], max(a[3], v[3])])
        line["words"] = [entry(word_anchor, a), entry(value["text"], v)]
        yield transport.Crop(top, band["bottom"], line, pilot.usage(i))


# Frozen from the four-turn pixel check, separately from any simulated calls.
INPUTS = {
    "sources.jsonl": "8d98fe2e103619afeeed3088377c8de840b827a077eb0fd40803e7b1a1ac7043",
    "templates.json": "f97ce870feffa75d3f9ec1027ef99a04630572d2b307d648ac9bffd5b0585313",
    "frames.jsonl": "ec7d9e015fd5b90c1ad6163861767ec2f21fddf73f302c0814dc3e160a86d883",
}


def read(lab, frame, condition, issuer, crops):
    """Use the pinned study 90 attempt unchanged, with fixed versions and fresh per-call trace IDs."""
    from bench.bridge import contract
    from gateway.comptech.reader_body import _fixture_key
    check(lab._active and contract.MODEL == MODEL and len(crops) == 2)
    context = [lab._accounts[issuer].label, frame["id"], frame["turn"], condition]

    def trace(part):
        return digest(encode(context+[part]))[:32]

    parts = []
    for i, (crop, band) in enumerate(zip(crops, frame["bands"], strict=True)):
        version = band["version"]
        check((crop.top, crop.bottom) == (band["top"], band["bottom"]))
        check(_fixture_key(contract.engine.LINE_VERSION, version, dict(line_index=i))
              == f"{frame['copy_version']}-line-v1-{i}")
        # As in study 90, no client request is made. Part holds only response placement metadata.
        parts.append(contract.Part(version, b"", i, crop.top, crop.bottom))
    page = contract.Page(trace("call"), trace("correlation"), contract.MAX_MS,
                         frame["copy_version"], W, H, frame["turn"], tuple(parts))
    attempts, lines, remaining = [], [], transport.LIMIT
    for i, (crop, part) in enumerate(zip(crops, parts, strict=True)):
        if not remaining:
            return dict(status="overflow", stage="page_exhausted", attempts=attempts, lines=[])
        raw = transport._native(crop, MODEL, part.version)
        attempt = dict(line_index=i, native=raw.decode())
        stage, placed, size = transport._attempt(crop, page, part, trace(i), lab._seen, remaining, attempt)
        attempt.update(stage=stage, accepted_bytes=size)
        attempts.append(attempt)
        if stage != "accepted":
            status = "overflow" if stage in transport._OVERFLOW else "rejected"
            return dict(status=status, stage=stage, attempts=attempts, lines=[])
        remaining -= size
        lines.extend(placed)
    return dict(status="ok", stage="accepted", attempts=attempts, lines=lines)


def validate_reply(source, frame, crops, result):
    """Cross-check raw scripts, pinned attempt semantics, usage, and both frames for every word."""
    check(result.keys() == {"status", "stage", "lines", "attempts"})
    attempts = result["attempts"]
    status, stage = result["status"], result["stage"]
    check(type(attempts) is list and 1 <= len(attempts) <= 2)
    check(stage in ({"accepted", "native_rejected", "refused", "headers_rejected", "content_rejected"}
                    | transport._OVERFLOW))
    expected = "ok" if stage == "accepted" else "overflow" if stage in transport._OVERFLOW else "rejected"
    check(status == expected and (status != "ok" or len(attempts) == 2))
    remaining = transport.LIMIT
    for i, item in enumerate(attempts):
        success = i < len(attempts)-1 or stage in ("accepted", "page_exhausted")
        check(item["stage"] == ("accepted" if success else stage))
        keys = {"line_index", "stage", "native", "accepted_bytes"}
        check(keys <= item.keys() <= keys | {"native_usage", "reader_usage"})
        check(type(item["line_index"]) is int and item["line_index"] == i)
        raw = transport._native(crops[i], MODEL, frame["bands"][i]["version"])
        check(item["native"].encode() == raw)
        size = item["accepted_bytes"]
        check(type(size) is int and (0 < size <= remaining if success else size == 0))
        remaining -= size
        if success or "reader_usage" in item:
            same(item["reader_usage"], crops[i].usage)
            same(item["native_usage"], crops[i].usage)
        elif "native_usage" in item:
            same(item["native_usage"], crops[i].usage)
    check(stage != "page_exhausted" or (not remaining and len(attempts) == 1))
    projection.observation(result, crops, source, frame["turn"])


def review(adapter, source, frame, result):
    """Independent calls on identical placed evidence and pixels, in the predeclared order."""
    if result["status"] != "ok":
        return {}
    pixels = b64decode(source["pixels"], validate=True)
    page = dict(page=1, copy_version=frame["copy_version"], lines=result["lines"])
    reports = {}
    for arm in ARMS:
        candidate = deepcopy(page)
        settings = template(source["language"], source["revision"], arm)
        try:
            report = adapter._review_page(candidate, W, H, pixels, template=settings, check_amounts=True)
        except ValueError:
            report = "rejected"
        same(candidate, page)
        same(settings, template(source["language"], source["revision"], arm))
        reports[arm] = report
    return reports


def cases(sources, frames):
    check(len(frames) == 96 and len(sources) == 24)
    check(len({b["version"] for frame in frames for b in frame["bands"]}) == 192)
    for (source, turn), frame in zip(product(sources, TURNS), frames, strict=True):
        same([frame["id"], frame["turn"]], [source["id"], turn])
        for issuer, condition in product(ISSUERS, CONDITIONS):
            crops = tuple(scripts(source, frame, condition))
            context = dict(id=source["id"], turn=turn, issuer=issuer, condition=condition)
            yield source, frame, crops, context


def observe(lab, adapter, sources, frames):
    for source, frame, crops, context in cases(sources, frames):
        result = read(lab, frame, context["condition"], context["issuer"], crops)
        validate_reply(source, frame, crops, result)
        reports = review(adapter, source, frame, result)
        yield dict(context, response=result, reports=reports)


def private(path):
    check(path.absolute() == path.resolve() and path.is_dir() and path.stat().st_uid == os.getuid()
          and not path.stat().st_mode & 0o077
          and not any(os.path.lexists(p/".git") for p in (path, *path.parents)),
          "Use a private directory outside Git")


def write(path, raw):
    private(path.parent)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as output:
        output.write(raw)
    return digest(raw)


def frozen(path, pin):
    check(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid()
          and not path.stat().st_mode & 0o077 and path.stat().st_nlink == 1)
    raw = path.read_bytes()
    check(digest(raw) == pin, "Changed private recording")
    return raw


def collect(reader, gateway, out):
    before = identity()
    private(out.parent)
    out.mkdir(mode=0o700)
    with transport.isolated(reader, gateway) as lab, extraction.isolated(reader, gateway) as adapter:
        pages = list(panel())
        views = list(frames(pages, adapter.engine))
        blobs = {"sources.jsonl": b"".join(map(encode, pages)), "templates.json": encode(templates()),
                 "frames.jsonl": b"".join(map(encode, views))}
        same({name: digest(data) for name, data in blobs.items()}, INPUTS)
        files = {name: write(out/name, data) for name, data in blobs.items()}
        material = b"".join(map(encode, observe(lab, adapter, pages, views)))
        check(material.count(b"\n") == 768)
        files["observations.jsonl"] = write(out/"observations.jsonl", material)
        receipt = dict(before, files=files, distinct_ids=lab.distinct_ids)
    same(identity(), before)
    return write(out/"receipt.json", encode(receipt))


def records(out, pin):
    private(out)
    check({p.name for p in out.iterdir()} == {*FILES, "receipt.json"})
    raw = frozen(out/"receipt.json", pin)
    receipt = extraction.local.parse(raw)
    check(raw == encode(receipt) and type(receipt["distinct_ids"]) is int and 0 <= receipt["distinct_ids"] <= 1536)
    files = dict(INPUTS, **{"observations.jsonl": receipt["files"]["observations.jsonl"]})
    same(receipt, dict(identity(), files=files, distinct_ids=receipt["distinct_ids"]))
    data = {name: frozen(out/name, files[name]) for name in FILES}
    sources = list(panel())
    check(data["sources.jsonl"] == b"".join(map(encode, sources)) and data["templates.json"] == encode(templates()))

    def decode(name):
        for line in data[name].splitlines(keepends=True):
            obj = extraction.local.parse(line)
            check(line == encode(obj))
            yield obj

    frames = list(decode("frames.jsonl"))
    for (source, _), frame in zip(product(sources, TURNS), frames, strict=True):
        validate_frame(source, frame)
    accepted = attempts = 0
    for (source, frame, crops, context), row in zip(cases(sources, frames), decode("observations.jsonl"), strict=True):
        response, reports = row["response"], row["reports"]
        same(row, dict(context, response=response, reports=reports))
        validate_reply(source, frame, crops, response)
        if response["status"] == "ok":
            check(reports.keys() == set(ARMS))
            for arm, report in reports.items():
                if report in (None, "rejected"):
                    continue
                check(report.keys() == {"version", "checks", "amount_checks", "extraction", "issues"})
                for key in ("checks", "amount_checks", "extraction"):
                    node = report[key]
                    same([node["page"], node["copy_version"]], [1, frame["copy_version"]])
                chosen = template(source["language"], source["revision"], arm)
                check(report["extraction"]["template_version"] == chosen["version"])
        else:
            same(reports, {})
        attempts += len(response["attempts"])
        accepted += sum(a["stage"] == "accepted" for a in response["attempts"])
        yield source, row
    check(accepted <= receipt["distinct_ids"] <= attempts)


def score(out, pin, report):
    if __package__:
        from . import reader_role99_metrics as metrics
    else:
        import reader_role99_metrics as metrics
    private(report.parent)
    check(out.resolve() not in report.resolve().parents, "Keep the sealed recording unchanged")
    result = metrics.summary(records(out, pin), pin, ARMS, CONDITIONS, tuple(product(TURNS, ISSUERS)))
    return write(report, encode(result))


def main():
    os.umask(0o077)
    sys.addaudithook(transport._forbid_sockets)
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(required=True)
    run = action.add_parser("collect")
    run.set_defaults(function=collect)
    for name in ("reader", "gateway", "out"):
        run.add_argument(name, type=Path)
    run = action.add_parser("score")
    run.set_defaults(function=score)
    run.add_argument("out", type=Path)
    run.add_argument("pin")
    run.add_argument("report", type=Path)
    args = vars(parser.parse_args())
    print(args.pop("function")(**args))


if __name__ == "__main__":
    main()
