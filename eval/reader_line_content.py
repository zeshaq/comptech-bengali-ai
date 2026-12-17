"""Local Reader content exercise on anonymous, invented line crops only.

No service, model, credentials, Gateway exchange or usage. The three inputs
are private. Only run() returns a public-safe aggregate. Read the accompanying
protocol before using the lower-level functions with recorded copy geometry.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
import math
from pathlib import Path
import re
import secrets
import sys
from tempfile import TemporaryDirectory
import unicodedata

from PIL import Image

if __package__:
    from .reader_gateway import export
else:
    from reader_gateway import export

READER = "0f0e18cd95a66b09354f01d116af5885a710526d"
MODULES = ("__init__", "engine", "geometry", "layout", "png", "scan", "gateway")
IDENTITY = {"id", "img", "image_sha256", "width", "height"}


def require(ok):
    if not ok:
        raise ValueError("invalid local content exercise")


class Rejected(ValueError):
    """The entire crop failed. Only a fixed reason is safe to report."""


@contextmanager
def pinned(repository):
    """Load just the Reader sources from a local Git archive in an isolated namespace."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        export(repository, READER, root, *(f"reader/{n}.py" for n in MODULES))
        name = "_content_" + secrets.token_hex(12)
        spec = spec_from_file_location(name, root / "reader/__init__.py")
        package = sys.modules[name] = module_from_spec(spec)
        try:
            spec.loader.exec_module(package)
            yield import_module(name + ".engine")
        finally:
            for key in tuple(sys.modules):
                if key == name or key.startswith(name + "."):
                    del sys.modules[key]


def parse(raw):
    """Reject duplicates, nonfinite values and silently rounded decimal tokens."""
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs))
        return result

    def exact(token):
        value = float(token)
        require(math.isfinite(value) and Decimal(str(value)) == Decimal(token))
        return value

    try:
        row = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_float=exact, parse_constant=exact)
    except (ValueError, InvalidOperation, RecursionError):
        raise ValueError("invalid input JSON") from None
    require(type(row) is dict)
    return row


def probability(value):
    return type(value) in (int, float) and 0 <= value <= 1


def check(item, obs, scores):
    """Validate one ordered association without guessing missing scores or regions."""
    require(type(item) is dict and item.keys() == IDENTITY and type(item["id"]) is str
            and re.fullmatch("[0-9a-f]{64}", item["id"]) and item["image_sha256"] == item["id"]
            and item["img"] == item["id"] + ".png")
    width, height = item["width"], item["height"]
    require(type(width) is type(height) is int and 4 <= width <= 2048 and 4 <= height <= 256)
    require(type(obs) is dict and obs.keys() == IDENTITY | {"words", "extent", "contrast", "gaps"}
            and all(type(obs[k]) is type(v) and obs[k] == v for k, v in item.items()))
    require(type(scores) is dict and scores.keys() == {"id", "word_scores", "line_score"}
            and scores["id"] == item["id"])
    words, probs = obs["words"], scores["word_scores"]
    require(type(words) is type(probs) is list and len(probs) == len(words)
            and all(probability(v) for v in probs)
            and (probability(scores["line_score"]) if words else scores["line_score"] is None))
    require(type(obs["contrast"]) is int and 0 <= obs["contrast"] <= 255 and type(obs["gaps"]) is list)
    for gap in obs["gaps"]:
        require(type(gap) is list and len(gap) == 3 and type(gap[0]) is type(gap[1]) is int
                and 0 < gap[0] < gap[1] < width and type(gap[2]) in (int, float) and math.isfinite(gap[2]))
    for word in words:
        require(type(word) is dict and word.keys() == {"text", "box", "score"}
                and type(word["text"]) is str and probability(word["score"]))
    for box in [obs["extent"], *(w["box"] for w in words)]:
        require(type(box) is list and all(type(x) is int for x in box))
        if words:
            require(len(box) == 4 and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
        else:
            require(not box and not obs["gaps"])


def measured(raw, item, obs):
    """Independently reconstruct ink.Line's extent, gaps and half-open regions with Pillow."""
    require(sha256(raw).hexdigest() == item["image_sha256"])
    with Image.open(BytesIO(raw)) as image:
        require(image.format == "PNG" and image.mode == "L" and image.n_frames == 1
                and image.size == (item["width"], item["height"]))
        lo, hi = image.getextrema()
        require(obs["contrast"] == hi - lo)
        threshold = min(155, hi - 60, (hi + lo) // 2)
        mask = image.point([255 if value <= threshold else 0 for value in range(256)])
    extent = list(mask.getbbox() or ())
    require(extent == obs["extent"])
    if not extent:
        return
    first, _, end, _ = extent
    columns = bytes(mask.getprojection()[0])
    gaps = [list(m.span()) for m in re.compile(b"\x00+").finditer(columns, first, end)]
    require(gaps == [g[:2] for g in obs["gaps"]])
    cuts = [(a, b) for a, b, score in obs["gaps"] if score >= 0]
    expected = []
    for stop, following in [*cuts, (end, end)]:
        _, top, _, bottom = mask.crop((first, 0, stop, item["height"])).getbbox()
        expected.append([first, top, stop, bottom])
        first = following
    require(expected == [w["box"] for w in obs["words"]])


def read(path):
    require(path.is_file() and not path.is_symlink())
    return path.read_bytes()


def _inputs(inputs, observations_path, scored_path, manifest_sha):
    inputs = Path(inputs)
    require(inputs.is_dir() and not inputs.is_symlink())
    manifest = read(inputs / "manifest.jsonl")
    require(sha256(manifest).hexdigest() == manifest_sha)
    files = manifest, read(Path(observations_path)), read(Path(scored_path))
    triples = list(zip(*(map(parse, data.splitlines()) for data in files), strict=True))
    seen = set()
    for item, obs, scores in triples:
        check(item, obs, scores)
        require(item["img"] not in seen)
        measured(read(inputs / item["img"]), item, obs)
        seen.add(item["img"])
    require(seen and {p.name for p in inputs.iterdir()} == seen | {"manifest.jsonl"})
    return triples, dict(manifest_sha256=manifest_sha, observations_sha256=sha256(files[1]).hexdigest(),
                         scored_sha256=sha256(files[2]).hexdigest())


def validated(inputs, observations_path, scored_path, manifest_sha):
    """Check the entire inventory before returning private (item, observation, scores) triples."""
    return _inputs(inputs, observations_path, scored_path, manifest_sha)[0]


def script(text):
    bengali = any("\u0980" <= c <= "\u09ff" for c in text)
    latin = any(c.isalpha() and "LATIN" in unicodedata.name(c, "") for c in text)
    return "Mixed" if bengali and latin else "Bengali" if bengali else "Latin"


def content(item, obs, scores, crop_version):
    """Construct private content bytes from a verified triple. Never trim, sort, infer or filter words."""
    check(item, obs, scores)
    require(type(crop_version) is str and re.fullmatch("[A-Za-z0-9_.-]{1,80}", crop_version))
    if not obs["words"]:
        raise Rejected("no_regions")
    words = []
    for region, confidence in zip(obs["words"], scores["word_scores"], strict=True):
        text = region["text"]
        if not text:
            raise Rejected("empty_word")
        if len(text) > 256:
            raise Rejected("long_word")
        if any(c.isspace() or unicodedata.category(c).startswith("C") for c in text):
            raise Rejected("invalid_word")
        words.append(dict(text=text, bounds=region["box"], confidence=confidence, script=script(text)))
    text = " ".join(word["text"] for word in words)
    line = dict(text=text, script=script(text), confidence=scores["line_score"], bounds=obs["extent"], words=words)
    return json.dumps(dict(page=1, copy_version=crop_version, lines=[line]), allow_nan=False,
                      ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def mapping(engine, item, top, copy, geometry):
    """A Reader band spans the entire copy width. Optional scan geometry includes vertical padding."""
    if copy is None:
        require(geometry is None)
        copy = dict(width=item["width"], height=item["height"], clockwise=0, copy_version="local-copy-v1")
    require(type(copy) is dict and {"width", "height", "clockwise", "copy_version"} <= copy.keys())
    w, h, turn = copy["width"], copy["height"], copy["clockwise"]
    require(type(w) is type(h) is type(top) is type(turn) is int and turn in (0, 90, 180, 270)
            and w == item["width"] and 0 <= top <= h - item["height"]
            and max(w, h) <= engine.layout.MAX_SIDE and w * h <= engine.png.MAX_PIXELS
            and engine.identifier(copy["copy_version"]) and type(copy.get("page", 1)) is int
            and copy.get("page", 1) == 1 and copy.get("coordinates", "pixels-top-left") == "pixels-top-left")
    if "transform" in copy:
        meta = copy["transform"]
        require(type(meta) is dict and meta.keys() == {"kind", "upright_width", "upright_height", "rise"}
                and meta["kind"] == "column-shift-v1")
        recorded = engine.scan.ScanMap(meta["upright_width"], meta["upright_height"], turn, meta["rise"])
        require(geometry is None or geometry == recorded)
        geometry = recorded
    if geometry is not None:
        require(isinstance(geometry, engine.scan.ScanMap)
                and (geometry.width, geometry.padded_height, geometry.clockwise) == (w, h, turn))
    return copy, geometry


def inverse(box, copy, geometry):
    """Check the envelope independently by inspecting columns, then inverting the quarter turn."""
    w, h = copy["width"], copy["height"]
    x, y, u, v = box
    if geometry is not None:
        h = geometry.height
        columns = [(i, max(0, y - s), min(h, v - s)) for i, s in enumerate(geometry.shifts[x:u], x)
                   if v > s and y < h + s]
        require(columns)
        x, u = columns[0][0], columns[-1][0] + 1
        y, v = min(c[1] for c in columns), max(c[2] for c in columns)
    for _ in range(copy["clockwise"] // 90):
        x, y, u, v = y, w - u, v, w - x
        w, h = h, w
    require(0 <= x < u <= w and 0 <= y < v <= h)
    return [x, y, u, v]


def place(engine, item, raw, crop_version, *, top=0, copy=None, geometry=None):
    """Exercise the content portion of Reader's line path, without any exchange or reply envelope."""
    copy, geometry = mapping(engine, item, top, copy, geometry)
    require(engine.identifier(crop_version) and crop_version != copy["copy_version"])
    if len(raw) > engine.MAX_REPLY:
        raise Rejected("content_size")
    try:
        page = engine.parse(raw.decode("utf-8"))
        require(page.keys() == {"page", "copy_version", "lines"} and type(page["page"]) is int
                and page["page"] == 1 and page["copy_version"] == crop_version
                and type(page["lines"]) is list and len(page["lines"]) == 1)
        line, = page["lines"]
        engine.evidence(line, item["width"], item["height"], crop_version, line=True)
        nodes = [line, *line["words"]]
        local = [node["box"]["bounds"] for node in nodes]
        require(all(node["box"]["copy_version"] == crop_version for node in nodes))
        engine.place_line(line, top, copy, geometry)
    except (TypeError, ValueError, RecursionError):
        raise Rejected("reader_evidence") from None
    for node, (x, y, u, v) in zip(nodes, local, strict=True):
        bounds = [x, y + top, u, v + top]
        lifted = dict(page=1, coordinates="pixels-top-left", copy_version=copy["copy_version"], bounds=bounds)
        original = dict(lifted, copy_version=engine.COPY, bounds=inverse(bounds, copy, geometry))
        require(node["box"] == lifted and node["original_box"] == original)
    return line


def exercise(engine, item, obs, scores, crop_version, *, top=0, copy=None, geometry=None):
    """Return one private, placed line from validated inputs or reject the complete crop."""
    raw = content(item, obs, scores, crop_version)
    line = place(engine, item, raw, crop_version, top=top, copy=copy, geometry=geometry)

    def same_box(node, bounds):
        x, y, u, v = bounds
        return node["box"]["bounds"] == [x, y + top, u, v + top]

    require(same_box(line, obs["extent"]) and line["text"] == " ".join(w["text"] for w in obs["words"])
            and line["confidence"] == scores["line_score"])
    for word, region, confidence in zip(line["words"], obs["words"], scores["word_scores"], strict=True):
        require(same_box(word, region["box"]) and word["text"] == region["text"]
                and word["confidence"] == confidence)
    return line


def run(repository, inputs, observations_path, scored_path, manifest_sha):
    """Treat each crop as an independent page with the same dimensions and orientation."""
    triples, pins = _inputs(inputs, observations_path, scored_path, manifest_sha)
    versions = [f"local-line-{i}" for i in range(len(triples))]
    counts = Counter(crops=0, observed_words=0, accepted_lines=0, accepted_words=0,
                     rejected_crops=0, rejected_words=0)
    rejected, scripts = Counter(), Counter()
    with pinned(repository) as engine:
        for (item, obs, scores), version in zip(triples, versions, strict=True):
            counts.update(crops=1, observed_words=len(obs["words"]))
            try:
                line = exercise(engine, item, obs, scores, version)
            except Rejected as failure:
                rejected[str(failure)] += 1
                counts.update(rejected_crops=1, rejected_words=len(obs["words"]))
            else:
                scripts[line["script"]] += 1
                counts.update(accepted_lines=1, accepted_words=len(line["words"]))
    return dict(reader=READER, **pins, counts=counts, rejected=rejected,
                accepted_line_scripts=scripts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("inputs", "observations", "scored"):
        parser.add_argument(name, type=Path)
    parser.add_argument("manifest_sha", help="independently recorded SHA-256 of inputs/manifest.jsonl")
    parser.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
    args = parser.parse_args()
    try:
        result = run(args.reader, args.inputs, args.observations, args.scored, args.manifest_sha)
    except (ValueError, OSError, TypeError, OverflowError):
        parser.error("Invalid local files, scores or geometry")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
