"""Paired, offline development study of automatic BN-HTRd crop context on 29 pages."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("scan-service", "eval", "finetune/ocr_adapter")]
import bn_unused
import gcer
from hw_score import hn
from score import measure, paired_interval
from score_ocr_lines import bench, check_experiment, load_run, read_rows
import spotting

SOURCE = "eada2730053316d1340b452165764a1ae1a38494456da61eed8f64f55a751cbe"
DEV = "00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521"
SMALL = "6e23883e82e5f4e10fbfb60e0d78ae85678045883ef734d8857af964084d91db"
FULL = "4187f02ad4109b586652f641eb7ce6301119130cf17c7138ab28b65c02b97619"
BLIND = "525d8397fe6347499a75d59b7dafdd28120a20c827fd7e9ba0d9f4960b6ef559"
BUNDLE = "5afa8c2eacdbd0b75f90e522498497163792f4edbe3374af583c5dadb1d5ad5e"
ROUTES = ("jpeg", "source", "v3", "v5", "context")
KEYS = {"id", "img", "image_sha256", "width", "height"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def read(path, expected=None):
    require(not path.is_symlink() and path.is_file() and path.resolve() == path.absolute(), "Expected a regular file")
    raw = path.read_bytes()
    require(expected is None or digest(raw) == expected, "Changed file digest")
    return raw


def scripts():
    names = {
        "scan-service/app": ("segment", "segment_v5"),
        "eval": ("bn_unused", "gcer", "hw_score", "spotting", "score_ocr_lines"),
        "finetune": ("bn_integrity", "build_bnht_rd_sft"),
        "finetune/ocr_adapter": ("prepare", "score"),
        "scripts": ("bench_ocr",),
    }
    pins = {f"{folder}/{name}.py": digest(read(ROOT / folder / (name + ".py")))
            for folder, modules in names.items() for name in modules}
    require(digest(encode(pins)) == BUNDLE, "Changed reference code")
    return dict(pins, study=digest(read(Path(__file__).resolve())))


def grouped(rows):
    pages = defaultdict(dict)
    for r in rows:
        page, index = r["id"][3:].rsplit("_", 1)
        require(r["id"].startswith(r["writer"] + "_") and r["img"] == r["id"][3:] + ".jpg"
                and bn_unused.integrity.line_id(page, r["img"]) == int(index)
                and int(index) not in pages[page] and hn(r["ref"]), "Invalid line inventory")
        pages[page][int(index)] = r
    return pages


def consecutive(lines):
    """No phrase can cross an unlabelled line or page boundary."""
    span = {}
    for i in sorted(lines):
        if span and i - 1 not in span:
            yield span
            span = {}
        span[i] = lines[i]["ref"]
    if span:
        yield span


def references(dev, small, full):
    split, sample, train = [list(map(json.loads, read(folder / "manifest.jsonl", pin).splitlines()))
                            for folder, pin in ((dev, DEV), (small, SMALL), (full, FULL))]
    require((len(split), len(sample), len(train)) == (499, 1549, 11936)
            and set(map(encode, sample)) <= set(map(encode, train)), "Invalid training or development pools")
    for field in ("writer", "id", "image_sha256"):
        require({r[field] for r in split}.isdisjoint(r[field] for r in train), "Development leakage")
    writers = sorted({r["writer"] for r in split})
    pages = grouped(split)
    require(len(pages) == 29 and len(writers) == 4, "Changed development pages")
    seen, all_seen = ({gcer.norm(r["ref"]) for r in rows} for rows in (sample, train))
    known = bn_unused.phrases(chunk for lines in grouped(train).values() for chunk in consecutive(lines))
    totals = Counter()
    for lines in pages.values():
        excluded = set().union(*(bn_unused.exclude(chunk, known) for chunk in consecutive(lines)))
        for i, r in lines.items():
            text = gcer.norm(r["ref"])
            r["pool"] = "small" if text in seen else "full_only" if text in all_seen else "neither"
            r["strict"] = r["pool"] == "neither" and i not in excluded
            r["alias"] = "ABCD"[writers.index(r["writer"])]
            totals[r["pool"]] += 1
            totals["strict"] += int(r["strict"])
    require(totals == dict(small=23, full_only=31, neither=445, strict=413), "Changed wording groups")
    return pages


def annotations(text, width, height):
    boxes = []
    for line in text.splitlines():
        if line.strip():
            _, x, y, w, h = map(float, line.split())
            a, b = int((x - w/2) * width), int((y - h/2) * height)
            u, v = int((x + w/2) * width), int((y + h/2) * height)
            require(0 <= a < u <= width and 0 <= b < v <= height, "Invalid line annotation")
            boxes.append([a, b, u, v])
    require(all(a[1] < b[1] and a[1]+a[3] < b[1]+b[3] for a, b in zip(boxes, boxes[1:])),
            "Ambiguous annotation order")
    return boxes


def preflight(root, dev, pages):
    """Only access the exact source scans named by the verified development manifest."""
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    require(cv2.__version__ == "5.1.0" and np.__version__ == "2.5.5", "Use the reviewed CPU layout runtime")
    sources, audit, planned = [], [], []
    for page in sorted(pages):
        folder = root / page.split("_")[0]
        choices = [folder / (page + ext) for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")]
        path, = [p for p in choices if p.is_file()]
        box_file = folder / "Lines" / (page + ".txt")
        sources.append([digest(read(path)), digest(read(box_file))])
        planned.append((path, box_file, pages[page]))
    require(digest(encode(sources)) == SOURCE, "Source page or annotation changed")
    prepared = []
    for (path, box_file, rows), (scan, label) in zip(planned, sources, strict=True):
        image = decode(read(path, scan))
        boxes = annotations(read(box_file, label), image.shape[1], image.shape[0])
        for i, r in rows.items():
            a, b, u, v = boxes[i - 1]
            known = read(dev / r["img"], r["image_sha256"])
            ok, encoded = cv2.imencode(".jpg", image[b:v, a:u])
            require(ok and encoded.tobytes() == known, "Development crop did not reproduce")
        missing = set(range(1, len(boxes)+1)) - rows.keys()
        if missing:
            audit.append((len(rows), len(missing), min(missing) in (1, len(boxes))))
        prepared.append((path, scan, boxes, rows))
    require(audit == [(19, 1, False)], "Unexpected missing reference pattern")
    return prepared


def decode(raw):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    require(image is not None, "Unreadable page")
    return image


def context(boxes, height):
    """Grow only vertically by up to one eighth. Split free space between rows sharing columns."""
    expanded = []
    for index, (x, y, u, v) in enumerate(boxes):
        limit = (v - y) // 8
        top, bottom = min(y, limit), min(height-v, limit)
        for j, (a, b, c, d) in enumerate(boxes):
            if j == index or x >= c or u <= a:
                continue
            if d <= y:
                top = min(top, (y-d) // 2)
            elif b >= v:
                bottom = min(bottom, (b-v) // 2)
            else:
                if b <= y:
                    top = 0
                if d >= v:
                    bottom = 0
        expanded.append([x, y-top, u, v+bottom])
    return expanded


def quad(box, inverse=None):
    x, y, u, v = box
    corners = [[x, y], [u, y], [u, v], [x, v]]
    if inverse is None:
        return corners
    # Convert half-open edges to pixel centers and back around the OpenCV map.
    return [[a*(x-.5) + b*(y-.5) + c + .5 for a, b, c in inverse] for x, y in corners]


def layout(image, save):
    """Detect without references. Preserve the original deskew, rule masking and reading order."""
    import cv2
    import numpy as np
    from app import segment, segment_v5

    routes = {}
    for name, module, detect, crop in (("v3", segment, segment.segment_lines, segment.crops),
                                        ("v5", segment_v5, segment_v5.segment_lines_v5, segment_v5.crops_v5)):
        result = detect(image)
        matrix, w, h = module._rot_matrix(image.shape[1], image.shape[0], result["angle"])
        inverse = cv2.invertAffineTransform(matrix).tolist()
        boxes = []
        for line in result["lines"]:
            x, y, u, v = line["box_r"]
            require(0 <= x < min(w, u) and 0 <= y < min(h, v), "Invalid automatic crop")
            boxes.append([x, y, min(w, u), min(h, v)])
        baseline = crop(image, result)

        def collect(coords, crops):
            regions = []
            for box, pixels, old, original in zip(coords, crops, boxes, baseline, strict=True):
                x, y, u, v = box
                require(pixels.shape == (v-y, u-x, 3) and np.array_equal(pixels[old[1]-y:old[3]-y], original),
                        "Detector pixel or context mismatch")
                regions.append(dict(id=save(pixels), box=box, quad=quad(box, inverse)))
            return regions

        routes[name] = collect(boxes, baseline)
        if name == "v5":
            more = context(boxes, h)
            lines = [dict(line, box_r=box) for line, box in zip(result["lines"], more, strict=True)]
            routes["context"] = collect(more, crop(image, dict(result, lines=lines)))
    return routes


def match(crops, truth):
    """Maximum cardinality at IoU ≥ 0.5, then total IoU, then earliest indices."""
    matrix = [[spotting.iou(c["quad"], r["quad"]) for r in truth] for c in crops]
    edges = [{j for j, value in enumerate(row) if value >= .5} for row in matrix]
    pending = {i for i, row in enumerate(edges) if row}
    assignments = []
    while pending:
        # The exact matcher only needs each small connected component of the IoU graph.
        group = {min(pending)}
        while True:
            targets = set().union(*(edges[i] for i in group))
            extra = {i for i in pending - group if edges[i] & targets}
            if not extra:
                break
            group.update(extra)
        pending -= group
        rows, cols = sorted(group), sorted(targets)
        local = [[matrix[i][j] for j in cols] for i in rows]
        assignments.extend((rows[i], cols[j]) for i, j in spotting.match(local))
    return sorted(assignments)


def geometry(records):
    totals = defaultdict(Counter)
    for page in records:
        truth = page["truth"]
        for name, crops in page["routes"].items():
            m = page["matches"][name]
            order = [j for i, j in m]
            total = totals[name]
            total.update(pages=1, proposed=len(crops), located=len(m), extras=len(crops)-len(m),
                         missed=len(truth)-len(m), no_crops=int(not crops),
                         labelled=sum("ref" in truth[j] for j in order),
                         inversions=sum(a > b for i, a in enumerate(order) for b in order[i+1:]),
                         ordered_all=int(order == list(range(len(truth))) and len(crops) == len(truth)))
        old, new = (page["routes"][key] for key in ("v5", "context"))
        before, after = ({j for _, j in page["matches"][key]} for key in ("v5", "context"))
        totals["context"].update(changed=sum(x["id"] != y["id"] for x, y in zip(old, new, strict=True)),
                                 gained=len(after-before), lost=len(before-after))
    return totals


def build(root, dev, small, full, save):
    import cv2
    import numpy as np

    pins = scripts()
    prepared = preflight(root, dev, references(dev, small, full))
    records, images = [], {}

    def capture(bgr):
        ok, encoded = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        require(ok, "Encoding failed")
        raw = encoded.tobytes()
        key = digest(raw)
        if key not in images:
            h, w = bgr.shape[:2]
            item = dict(id=key, img=key+".png", image_sha256=key, width=w, height=h)
            with Image.open(BytesIO(raw)) as image:
                require(image.mode == "RGB" and np.array_equal(np.asarray(image)[:, :, ::-1], bgr),
                        "PNG changed source pixels")
            images[key] = item
            save("inputs/" + item["img"], raw)
        return key

    for path, pin, boxes, rows in prepared:
        image = decode(read(path, pin))
        routes = layout(image, capture)
        routes.update(jpeg=[], source=[])
        truth = []
        for i, box in enumerate(boxes, 1):
            row = dict(quad=quad(box))
            if i in rows:
                r = rows[i]
                row.update(ref=r["ref"], pool=r["pool"], strict=r["strict"])
                x, y, u, v = box
                with Image.open(BytesIO(read(dev / r["img"], r["image_sha256"]))) as crop:
                    jpeg = np.asarray(crop.convert("RGB"))[:, :, ::-1].copy()
                require(jpeg.shape == (v-y, u-x, 3), "Unexpected development JPEG dimensions")
                for name, pixels in (("jpeg", jpeg), ("source", image[y:v, x:u])):
                    routes[name].append(dict(id=capture(pixels), box=box, quad=quad(box)))
            truth.append(row)
        complete = len(rows) == len(boxes)
        matched = {key: match(routes[key], truth) for key in ("v3", "v5", "context")}
        # Controls have known physical identities, including the gap in annotation coverage.
        matched["jpeg"] = matched["source"] = [[i, j-1] for i, j in enumerate(sorted(rows))]
        records.append(dict(writer=next(iter(rows.values()))["alias"], complete=complete,
                            truth=truth, routes=routes, matches=matched))
    directory = b"".join(encode(images[k]) + b"\n" for k in sorted(images))
    require(digest(directory) == BLIND, "Changed blind manifest")
    ledger = b"".join(encode(p) + b"\n" for p in records)
    meta = dict(version="bn-development-1", scripts=pins, source_sha256=SOURCE, development_sha256=DEV,
                small_sha256=SMALL, full_sha256=FULL, manifest_sha256=digest(directory),
                ledger_sha256=digest(ledger), unique=len(images), geometry=geometry(records))
    save("inputs/manifest.jsonl", directory)
    save("routes.jsonl", ledger)
    save("metadata.json", encode(meta) + b"\n")
    return meta


def inventory(stage, expected):
    meta = json.loads(read(stage / "metadata.json", expected))
    require(meta["version"] == "bn-development-1" and meta["scripts"] == scripts()
            and meta["manifest_sha256"] == BLIND
            and meta["source_sha256"] == SOURCE and meta["development_sha256"] == DEV
            and meta["full_sha256"] == FULL and meta["small_sha256"] == SMALL, "Changed study")
    records = [json.loads(r) for r in read(stage / "routes.jsonl", meta["ledger_sha256"]).splitlines()]
    inputs = stage / "inputs"
    manifest = [json.loads(r) for r in read(inputs / "manifest.jsonl", meta["manifest_sha256"]).splitlines()]
    keys = {crop["id"] for p in records for name in ROUTES for crop in p["routes"][name]}
    require(len(records) == 29 and sum(p["complete"] for p in records) == 28
            and geometry(records) == meta["geometry"] and len(keys) == meta["unique"]
            and sorted(keys) == [row["id"] for row in manifest]
            and {p.name for p in inputs.iterdir()} == {"manifest.jsonl"} | {k+".png" for k in keys}
            and all(r.keys() == KEYS and r["id"] == r["image_sha256"]
                    and r["img"] == r["id"]+".png" and not (inputs / r["img"]).is_symlink() for r in manifest)
            and bench.load_records(inputs) == manifest, "Unexpected input or preparation inventory")
    return records, manifest, meta


def prepare(root, dev, small, full, destination, expected=None):
    parent = destination.parent.resolve(strict=True)
    require(parent.stat().st_uid == os.getuid() and not parent.stat().st_mode & 0o077
            and not any((p / ".git").exists() for p in (parent, *parent.parents))
            and not any(destination.resolve().is_relative_to(p.resolve()) for p in (root, dev, small, full))
            and not destination.is_symlink(), "Use private output outside source folders and Git")
    if expected is None:
        require(not destination.exists(), "Use a fresh private destination")
    initialized = False

    def save(name, raw):
        nonlocal initialized
        path = destination / name
        if expected is not None:
            require(read(path) == raw, "Changed staged artifact")
        else:
            if not initialized:
                destination.mkdir(mode=0o700)
                (destination / "inputs").mkdir(mode=0o700)
                initialized = True
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(raw)

    meta = build(root, dev, small, full, save)
    stamp = expected or digest(encode(meta) + b"\n")
    inventory(destination, stamp)
    return dict(lock_sha256=stamp, **{k: v for k, v in meta.items() if k != "scripts"})


@lru_cache(maxsize=4096)
def _errors(text, hypothesis, capped):
    """Use the established handwriting normalization on both sides, including empty readings."""
    counts = measure(text, hypothesis)
    ref, hyp = hn(text), hn(hypothesis)
    digits = lambda s: [c for c in s if c.isdecimal()]
    a, b = digits(ref), digits(hyp)
    counts.update(w_ref=len(ref.split()), w_err=gcer.levenshtein_ops(ref.split(), hyp.split())[0],
                  capped=int(capped), exact_complete=int(not capped and ref == hyp),
                  digit_refs=int(bool(a)), digit_changed=int(a != b),
                  values_changed=int(list(map(int, a)) != list(map(int, b))))
    return counts


def errors(text, hypothesis, capped=False):
    return _errors(text, hypothesis, capped).copy()


def line_observations(page, name, readings):
    # The expanded crops have two useful views. Re-assignment measures geometric
    # quality. The unchanged v5 assignment isolates changes in the readings.
    anchored = name == "fixed"
    actual = "context" if anchored else name
    crops = page["routes"][actual]
    matches = page["matches"]["v5" if anchored else name]
    assigned = {j: i for i, j in matches}
    values = []
    for j, ref in enumerate(page["truth"]):
        if "ref" not in ref:
            continue
        i = assigned.get(j)
        row = readings[crops[i]["id"]] if i is not None else None
        result = errors(ref["ref"], row["hyp"] if row else "", row["truncated"] if row else False)
        result.update(unlocated=int(row is None))
        if actual in ("v5", "context") and i is not None:
            result["expanded"] = int(page["routes"]["v5"][i]["id"] != page["routes"]["context"][i]["id"])
        values.append((ref, result))
    return values


def joined(page, name, readings):
    """Do not assign text or a blank to an unknown ordinal."""
    require(page["complete"] and all("ref" in r for r in page["truth"]), "Incomplete page transcript")
    rows = [readings[crop["id"]] for crop in page["routes"][name]]
    ref = " ".join(r["ref"] for r in page["truth"])
    hyp = " ".join(r["hyp"] for r in rows)
    result = errors(ref, hyp, any(r["truncated"] for r in rows))
    result.update(crops=len(rows), empty_crops=sum(not r["hyp"] for r in rows),
                  capped_crops=sum(r["truncated"] for r in rows))
    return result


def rate(num, den):
    return round(100 * num / den, 3) if den else None


def summarize(entries):
    totals = Counter()
    writers = defaultdict(Counter)
    for key, row in entries:
        totals.update(row)
        writers[key].update(row)
    totals["items"] = totals.pop("lines", 0)
    rates = {u+"er": rate(totals[unit+"_err"], totals[unit+"_ref"]) for u, unit in (("c","cp"),("g","g"),("w","w"))}
    macro = round(100 * sum(t["g_err"]/t["g_ref"] for t in writers.values()) / len(writers), 3)
    return dict(**totals, **rates, macro_ger=macro, conjunct_recall=rate(totals["conj_ok"], totals["conj_ref"]),
                by_folder={k: dict(items=r["lines"], edits=r["g_err"], ref=r["g_ref"],
                                   ger=rate(r["g_err"], r["g_ref"])) for k, r in sorted(writers.items())})


def change(before, after):
    """Paired changes are at fixed reference identities, measured before rounding."""
    outcomes = Counter()
    deltas, size = Counter(), Counter()
    for (writer, a), (other, b) in zip(before, after, strict=True):
        require(writer == other and a["g_ref"] == b["g_ref"], "Mismatched reference population")
        delta = b["g_err"] - a["g_err"]
        deltas[writer] += delta
        size[writer] += a["g_ref"]
        outcomes.update(better=int(delta < 0), tied=int(delta == 0), worse=int(delta > 0),
                        cap_items=int(bool(a["capped"] or b["capped"])),
                        cap_edits=delta if a["capped"] or b["capped"] else 0,
                        gained=int(b["exact_complete"] > a["exact_complete"]),
                        lost=int(b["exact_complete"] < a["exact_complete"]),
                        cp_edits=b["cp_err"]-a["cp_err"], w_edits=b["w_err"]-a["w_err"])
    return dict(**outcomes, edits=deltas.total(), ref=size.total(), ger_pp=rate(deltas.total(), size.total()),
                folder_edits=deltas,
                leave_one_out_pp={k: rate(deltas.total()-deltas[k], size.total()-size[k]) for k in size},
                paired_95_pp=paired_interval(before, after) if len(size) > 1 else None)


def compare(records, readings):
    line_sets = defaultdict(lambda: defaultdict(list))
    pages = defaultdict(list)
    for page in records:
        writer = page["writer"]
        for name in (*ROUTES, "fixed"):
            for ref, row in line_observations(page, name, readings):
                groups = ["all", ref["pool"]]
                if ref["strict"]:
                    groups.append("strict")
                if name in ("fixed", "v5") and row["expanded"]:
                    groups.append("expanded_only")
                for group in groups:
                    line_sets[name][group].append((writer, row))
            if page["complete"] and name != "fixed":
                pages[name].append((writer, joined(page, name, readings)))
    lines = {name: {g: summarize(rows) for g, rows in subsets.items()} for name, subsets in line_sets.items()}
    contrasts = (("jpeg", "source"), ("source", "v5"), ("v3", "v5"), ("v5", "context"), ("v5", "fixed"))
    differences = {}
    for old, new in contrasts:
        groups = ["all", "neither", "strict"]
        if new == "fixed" and "expanded_only" in line_sets[old]:
            groups.append("expanded_only")
        data = {g: change(line_sets[old][g], line_sets[new][g]) for g in groups if g in line_sets[old]}
        if new != "fixed":
            data["pages"] = change(pages[old], pages[new])
        differences[f"{new} minus {old}"] = data
    return dict(lines=lines, pages={n: summarize(x) for n, x in pages.items()}, changes=differences)


def score(destination, run, expected, model, adapter_sha=None):
    records, manifest, meta = inventory(destination, expected)
    summary, rows = load_run(run, manifest, allow_adapter=bool(adapter_sha), adapter_parents=(model,))
    check_experiment(summary, rows, read_rows(run / "batches.jsonl"))
    fixed = bench.MODELS[model]
    fields = KEYS | {"engine", "revision", "hyp", "raw_hyp", "tokens", "prompt_tokens", "truncated"}
    require(summary["revision"] == fixed.revision and summary["repo"] == fixed.repo
            and summary["batch_size"] == 8 and summary["gpu"] == "NVIDIA L40S"
            and summary.get("adapter_sha256") == adapter_sha and all(row.keys() == fields for row in rows)
            and 0 < summary["warmup"]["generate_seconds"] <= summary["warmup"]["seconds"] < math.inf,
            "Unapproved model, device or run settings")
    stats = compare(records, {r["id"]: r for r in rows})
    require(all(r["items"] == 28 for r in stats["pages"].values()), "Changed page population")
    for group in stats["lines"].values():
        require((group["all"]["items"], group["all"]["g_ref"], group["strict"]["g_ref"]) == (499, 11850, 10369),
                "Changed line population")
    keys = ("n", "batches", "empty", "truncated", "tokens", "seconds", "generate_seconds", "batch_p95_seconds",
            "images_per_second", "peak_allocated_mib", "peak_reserved_mib")
    return dict(lock_sha256=expected, manifest_sha256=meta["manifest_sha256"], input_sha256=summary["input_sha256"],
                summary_sha256=digest(read(run / "summary.json")), predictions_sha256=digest(read(run / "predictions.jsonl")),
                model=model, revision=fixed.revision, adapter_sha256=adapter_sha, geometry=meta["geometry"],
                runtime={k: summary[k] for k in keys}, **stats)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stage", "verify", "score"):
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument("destination", type=Path)
        if name != "stage":
            cmd.add_argument("--lock-sha", required=True)
        if name == "score":
            cmd.add_argument("run", type=Path)
            cmd.add_argument("--model", required=True, choices=bench.MODELS)
            cmd.add_argument("--adapter-sha")
        else:
            for source in ("root", "dev", "small", "full"):
                cmd.add_argument("--" + source, type=Path, required=True)
    a = parser.parse_args()
    if a.command == "score":
        report = score(a.destination, a.run, a.lock_sha, a.model, a.adapter_sha)
    else:
        report = prepare(a.root, a.dev, a.small, a.full, a.destination, getattr(a, "lock_sha", None))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
