"""New offline recognition comparison on the original frozen scan-service grid geometry."""
import argparse
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys

import printed_confidence as confidence
import printed_evidence
import reader_line_content as reader
import spotting

ROOT = Path(__file__).resolve().parents[1]
OLD = "12e81670b3a5823076527874e1ebf2ff44bfcd54d2b23e42e1f1d1fdd99c0aaa"
BUNDLE = "f9a46cdc8855f7d8c745d0c579e3511e777596738d5e3423c14b746c6fa8ef6d"
MODEL = "e3c2ee9a15fab3e56ed5069ce9210aec49faa99189798b4c6d651838336e1d61"
BLIND = "7e1330486cb075ec13310446dc20e2c6a627ef4be8765806829f5ea4041549da"
METHODS = ("v5", "trial")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(item):
    return (json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def checked(path, sha):
    raw = reader.read(path)
    require(digest(raw) == sha, "frozen bytes changed")
    return raw


def scripts():
    names = {
        "scan-service/eval": ("grid_challenge", "small_grid", "small_grid_trial", "layout_trial", "spotting_layout"),
        "scan-service/app": ("segment_v5", "segment"),
        "eval": ("spotting", "spotting_pages", "reader_line_content", "reader_gateway", "printed_evidence", "gcer",
                 "printed_confidence", "line_confidence", "score_ocr_lines"),
        "scripts": ("bench_ocr",),
        "finetune/printed_words": ("ink", "observe_confidence", "vocabulary", "read_scratch", "scratch_net"),
    }
    pins = {f"{folder}/{name}.py": digest(reader.read(ROOT / folder / (name + ".py")))
            for folder, files in names.items() for name in files}
    require(digest(encode(pins)) == BUNDLE, "unreviewed detector, content or recognition code")
    return dict(pins, harness=digest(reader.read(Path(__file__))))


def project(route, crop, box):
    """Lift a half-open local ink box through the actual integer crop and affine map."""
    x, y = crop["box_r"][:2]
    (a, b, c), (d, e, f) = route["inverse"]
    left, top, right, bottom = box
    return [[a*(x+u) + b*(y+v) + c, d*(x+u) + e*(y+v) + f]
            for u, v in ((left, top), (right, top), (right, bottom), (left, bottom))]


def freeze_route(engine, trial, image, result, crops, prefix, data, structural):
    import cv2
    import numpy as np

    segment = trial.layout.segment_v5
    matrix, w, h = segment._rot_matrix(image.shape[1], image.shape[0], result["angle"])
    inverse = cv2.invertAffineTransform(matrix)
    # OpenCV uses integer pixel centers. Convert both ends to pixel-edge coordinates.
    inverse[:, 2] += .5 - inverse[:, :2].sum(axis=1) * .5
    require(result.get("rules_mask") is None, "unexpected masked source")
    raster = segment.deskew_full(image, result["angle"])
    route = dict(inverse=inverse.tolist(), angle=float(result["angle"]), structural=bool(structural), crops=[])
    for index, (row, pixels) in enumerate(zip(result["lines"], crops, strict=True)):
        x, y, u, v = row["box_r"]
        require(0 <= x < u <= w and 0 <= y < v <= h and np.array_equal(pixels, raster[y:v, x:u])
                and np.array_equal(pixels[:, :, 0], pixels[:, :, 1])
                and np.array_equal(pixels[:, :, 0], pixels[:, :, 2]), "unexpected crop or channel transformation")
        require(4 <= u-x <= 2048 and 4 <= v-y <= 256, "unexpected model input dimensions")
        encoded = engine.png.encode(u-x, v-y, pixels[:, :, 0].tobytes())
        raw = base64.b64decode(encoded, validate=True)
        key = digest(raw)
        data[key] = (dict(id=key, image_sha256=key, img=key+".png", width=u-x, height=v-y), raw)
        version = f"grid-{prefix}-{index}"
        require(engine.identifier(version), "invalid crop version")
        crop = dict(row, id=key, version=version)
        crop["actual"] = project(route, crop, [0, 0, u-x, v-y])
        route["crops"].append(crop)
    return route


def build(root, repository, nonce):
    """Reconstruct both original detectors and the frozen totals before blind staging."""
    pins = scripts()
    sys.path.insert(0, str(ROOT / "scan-service/eval"))
    import small_grid_trial as trial
    import cv2
    import numpy as np

    require(cv2.__version__ == "5.1.0" and np.__version__ == "2.5.5" and re.fullmatch("[0-9a-f]{32}", nonce),
            "unreviewed layout environment or version")
    original = reader.parse(checked(root / "f21858d-challenge.json", OLD))["geometry"]
    groups, records, data = defaultdict(lambda: defaultdict(Counter)), [], {}
    with reader.pinned(repository) as engine:
        for index, (page, image, old, old_crops, new, new_crops) in enumerate(trial.compare(
                trial.challenge(root / "challenge"))):
            active = new is not old
            routes = {}
            for name, result, crops in (("v5", old, old_crops), ("trial", new, new_crops)):
                sizes, matches = trial.geometry(page, image, result, crops)
                routes[name] = freeze_route(engine, trial, image, result, crops, f"{nonce}-{index}-{name}",
                                            data, sizes["structural"])
                for group in (page["kind"], "tables" if page["table"] else "controls"):
                    groups[group][name].update(sizes)
                if name == "v5":
                    previous = matches
                else:
                    for group in (page["kind"], "tables" if page["table"] else "controls"):
                        groups[group]["paired"].update(
                            activated=int(active), deferred=int(not active), gained=len(matches - previous),
                            lost=len(previous - matches), invalid=int(active and not sizes["structural"]),
                            added_crops=max(0, len(new_crops)-len(old_crops)),
                            fallback_structural=int(not active and sizes["structural"]))
            records.append(dict(page=page, routes=routes, active=active))
    require(groups == original and len(records) == 48, "frozen geometry did not reproduce")
    files = {"inputs/" + item["img"]: pixels for item, pixels in data.values()}
    files["inputs/manifest.jsonl"] = manifest = b"".join(encode(data[k][0]) for k in sorted(data))
    require(digest(manifest) == BLIND, "unexpected blind crop manifest")
    files["routes.jsonl"] = routes_raw = b"".join(map(encode, records))
    meta = dict(version="grid-recognition-1", reader=reader.READER, detector="f21858d62f68957008bf7870817d90dd7b5070fd",
                scripts=pins, layout_report_sha256=OLD, manifest_sha256=trial.MANIFEST, refs_sha256=trial.REFERENCES,
                inputs_sha256=digest(manifest), routes_sha256=digest(routes_raw), nonce=nonce,
                unique_inputs=len(data), calls={k: sum(len(r["routes"][k]["crops"]) for r in records) for k in METHODS})
    files["metadata.json"] = encode(meta)
    return files


def inventory(stage, meta):
    """Do not print the per-page route ledger, labels or versions."""
    raw = checked(stage / "routes.jsonl", meta["routes_sha256"])
    records = list(map(reader.parse, raw.splitlines()))
    require(len(records) == 48 and meta["inputs_sha256"] == BLIND and meta["scripts"] == scripts()
            and meta["reader"] == reader.READER,
            "unexpected evaluation code or page count")
    versions, calls, keys = set(), Counter(), set()
    for record in records:
        for name in METHODS:
            for crop in record["routes"][name]["crops"]:
                versions.add(crop["version"])
                keys.add(crop["id"])
                calls[name] += 1
    require(len(versions) == calls.total() and calls == meta["calls"] and len(keys) == meta["unique_inputs"],
            "wrong occurrence identity")
    path = stage / "inputs"
    blind = checked(path / "manifest.jsonl", meta["inputs_sha256"])
    manifest = list(map(reader.parse, blind.splitlines()))
    require([r["id"] for r in manifest] == sorted(keys) and not path.is_symlink()
            and {p.name for p in path.iterdir()} == {k+".png" for k in keys} | {"manifest.jsonl"}, "changed blind inputs")
    for item in manifest:
        key = item["id"]
        require(item.keys() == reader.IDENTITY and key == item["image_sha256"] and item["img"] == key+".png",
                "unexpected manifest field")
        checked(path / item["img"], key)
    return records


def lock(stage, expected):
    printed_evidence.private(stage)
    meta = reader.parse(checked(stage / "metadata.json", expected))
    return meta, inventory(stage, meta)


def stage(root, destination, repository):
    parent = destination.parent.resolve(strict=True)
    require(not destination.exists() and not destination.is_symlink() and not destination.resolve().is_relative_to(root.resolve())
            and parent.stat().st_uid == os.getuid() and not parent.stat().st_mode & 0o077
            and not any((d / ".git").exists() for d in (parent, *parent.parents)), "use fresh private storage")
    files = build(root, repository, secrets.token_hex(16))
    destination.mkdir(mode=0o700)
    (destination / "inputs").mkdir(mode=0o700)
    for name, raw in files.items():
        printed_evidence.write(destination / name, raw)
    stamp = digest(files["metadata.json"])
    meta, _ = lock(destination, stamp)
    return summary(meta, stamp)


def summary(meta, stamp):
    return dict(lock_sha256=stamp, **{k: meta[k] for k in ("inputs_sha256", "routes_sha256", "unique_inputs", "calls")})


def verify(root, destination, repository, expected):
    meta, _ = lock(destination, expected)
    for name, raw in build(root, repository, meta["nonce"]).items():
        require(reader.read(destination / name) == raw, "frozen crop or route changed")
    return summary(meta, expected)


def match(overlaps):
    """Partition the IoU graph so the exact matcher only sees connected regions."""
    edges = [{j for j, score in enumerate(row) if score >= .5} for row in overlaps]
    pending = {i for i, row in enumerate(edges) if row}
    result = []
    while pending:
        group = {min(pending)}
        while True:
            targets = set().union(*(edges[i] for i in group))
            more = {i for i in pending - group if edges[i] & targets}
            if not more:
                break
            group.update(more)
        pending -= group
        rows, cols = sorted(group), sorted(targets)
        local = [[overlaps[i][j] for j in cols] for i in rows]
        result.extend((rows[i], cols[j]) for i, j in spotting.match(local))
    return tuple(sorted(result))


def regions(refs, preds):
    """Localize first in the original page, then compare literal unedited text."""
    matrix = [[spotting.iou(p["quad"], r["quad"]) for r in refs] for p in preds]
    pairs = dict(match(matrix))
    exact = {j for i, j in pairs.items() if preds[i]["text"] == refs[j]["text"]}
    order = list(pairs.values())
    extras = [i for i in range(len(preds)) if i not in pairs]
    counts = Counter(
        ref=len(refs), emitted=len(preds), located=len(pairs), exact=len(exact),
        wrong=len(pairs) - len(exact), missed=len(refs) - len(pairs), extra=len(extras),
        duplicate=sum(max(matrix[i], default=0) >= .5 for i in extras),
        inversions=sum(a > b for i, a in enumerate(order) for b in order[i+1:]),
        ordered_exact_pages=int(bool(refs) and len(exact) == len(refs) == len(preds)
                                and order == list(range(len(refs)))),
    )
    return counts, pairs, exact


def inside(outer, inner):
    """Same clockwise edge test and 0.0001-pixel tolerance as small_grid_trial."""
    for i, b in enumerate(outer):
        a = outer[i-1]
        if any(spotting.side(a, b, point) < -1e-4 * math.dist(a, b) for point in inner):
            return False
    return True


def cells(page, route, located, joint):
    """An owned reading needs the prescribed physical slot, span, part and containment."""
    anchors = {tuple(c["cell"]): c for c in page["cells"]}
    wanted, found = defaultdict(list), defaultdict(list)
    for j, ref in enumerate(page["lines"]):
        if ref["cell"] is not None:
            wanted[tuple(ref["cell"])].append(j)
    owned = set()
    for i, crop in enumerate(route["crops"]):
        if "cell" not in crop:
            continue
        key = tuple(crop["cell"])
        j = located.get(i)
        found[key].append(j)
        if j not in joint or key not in anchors:
            continue
        ref, cell = page["lines"][j], anchors[key]
        if (crop["cell"] == ref["cell"] and crop.get("span", [1, 1]) == cell["span"]
                and crop.get("part", 0) == ref["part"] and inside(cell["quad"], crop["actual"])
                and all(inside(crop["actual"], box) for box in ref["words"])):
            owned.add(j)

    correct = {key for key, js in wanted.items() if found[key] == js and owned.issuperset(js)}
    rows = {r for r, c in wanted}
    good_rows = set()
    for r in rows:
        expected = [j for (row, _), js in wanted.items() if row == r for j in js]
        ordered = [located.get(i) for i, crop in enumerate(route["crops"])
                   if "cell" in crop and crop["cell"][0] == r]
        if expected == ordered and owned.issuperset(expected):
            good_rows.add(r)
    counts = Counter(owner_lines=sum(map(len, wanted.values())), owned_exact=len(owned),
                     filled_cells=len(wanted), cells_exact=len(correct), rows=len(rows), rows_exact=len(good_rows),
                     empty_cells=len(anchors) - len(wanted),
                     empty_tagged=sum(bool(found[k]) for k in anchors.keys() - wanted.keys()))
    return counts, dict(cells=correct, rows=good_rows, owned=owned)


def flatten(lines):
    words, indices = [], []
    for line in lines:
        start = len(words)
        words.extend(line["words"])
        indices.append(list(range(start, len(words))))
    return words, indices


def quality(page, route, lines):
    refs = [dict(text=r["ref"], quad=r["quad"],
                 words=[dict(text=t, quad=q) for t, q in zip(r["ref"].split(), r["words"], strict=True)])
            for r in page["lines"]]
    gold, ref_groups = flatten(refs)
    words, pred_groups = flatten(lines)
    lc, lp, le = regions(refs, lines)
    wc, wp, we = regions(gold, words)

    digits = Counter(extra_digit_words=sum(bool(printed_evidence.digits(w["text"]))
                                           for i, w in enumerate(words) if i not in wp))
    matched = {j: words[i]["text"] for i, j in wp.items()}
    for j, ref in enumerate(gold):
        digits.update(printed_evidence.digit_counts(ref["text"], matched.get(j, "")))
    joint = {j for i, j in lp.items() if j in le and we.issuperset(ref_groups[j])
             and [wp.get(k) for k in pred_groups[i]] == ref_groups[j]}
    counts, hits = cells(page, route, {lines[i]["crop"]: j for i, j in lp.items()}, joint)
    complete = bool(lc["ordered_exact_pages"] and wc["ordered_exact_pages"] and
                    len(joint) == len(refs) and len(lines) == len(route["crops"]))
    table = bool(page["table"] and complete and route["structural"] and len(hits["owned"]) == counts["owner_lines"]
                 and len(hits["cells"]) == counts["filled_cells"] and len(hits["rows"]) == counts["rows"]
                 and not counts["empty_tagged"])
    counts.update(lines_exact_with_words=len(joint), ordered_complete=int(complete),
                  structural_complete=int(table))
    hits.update(lines=le, words=we, joint=joint, complete={0} if complete else set(),
                table={0} if table else set())
    return dict(lines=lc, words=wc, digits=digits, joint=counts), hits


def readings(engine, route, source):
    """Reader checks only standalone one-crop content. Projection is independent."""
    lines, rejected = [], Counter()
    for i, crop in enumerate(route["crops"]):
        item, obs, scores = source[crop["id"]]
        if obs["extent"]:
            words = [dict(text=w["text"], quad=project(route, crop, w["box"])) for w in obs["words"]]
            lines.append(dict(crop=i, text=" ".join(w["text"] for w in words), words=words,
                              quad=project(route, crop, obs["extent"])))
        try:
            reader.exercise(engine, item, obs, scores, crop["version"])
        except reader.Rejected as failure:
            rejected[str(failure)] += 1
    return lines, rejected


def compare(engine, records, source):
    """Preserve every occurrence, including all misses after a rejected crop."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for record in records:
        page = record["page"]
        names = (page["kind"], "tables" if page["table"] else "controls")
        paired = {}
        for method in METHODS:
            route = record["routes"][method]
            calls = len(route["crops"])
            lines, rejected = readings(engine, route, source)
            totals = dict(
                activity=Counter(pages=1, positive=int(bool(page["lines"])), blank=int(not page["lines"]),
                                 zero_calls=int(not calls), blank_zero_calls=int(not calls and not page["lines"]),
                                 calls=calls, no_regions=calls-len(lines), accepted=calls-rejected.total(),
                                 rejected=rejected.total(), rejected_pages=int(bool(rejected)),
                                 all_accepted_pages=int(bool(calls) and not rejected),
                                 withheld_lines=len(lines) if rejected else 0,
                                 structural_geometry=int(route["structural"])),
                rejections=rejected,
            )
            for view in ("raw", "content"):
                result, hits = quality(page, route, [] if view == "content" and rejected else lines)
                totals.update({view + "_" + key: value for key, value in result.items()})
                if method == "v5":
                    paired[view] = hits
                else:
                    for key, exact in hits.items():
                        previous = paired[view][key]
                        require(record["active"] or exact == previous, "changed fallback readings")
                        for name in names:
                            groups[name]["paired"][view + "_" + key].update(
                                both=len(previous & exact), gained=len(exact - previous), lost=len(previous - exact))
            for name in names:
                for key, counts in totals.items():
                    groups[name][method][key].update(counts)
        for name in names:
            groups[name]["paired"]["activity"].update(activated=int(record["active"]),
                                                      deferred=int(not record["active"]))
    return groups


def validate(inputs, observations, scored, model, expected):
    """Verify the collector, scoring receipt and exact fitted scores before replay."""
    require(observations.name == "observations.jsonl" and scored.name == "scored.jsonl",
            "expected collector and confidence outputs in their original directories")
    printed_evidence.private(scored.parent)
    proof, _ = confidence.load_run(observations.parent, inputs, expected)
    triples, pins = reader._inputs(inputs, observations, scored, expected)
    require(proof["observations"] == pins["observations_sha256"], "changed run")
    heads = confidence.load_model(model, MODEL)["heads"]
    recalculated = b"".join(confidence.pack(confidence.lc.apply(heads, obs)) for _, obs, _ in triples)
    require(digest(recalculated) == pins["scored_sha256"], "confidence scores changed")
    receipt = dict(model_sha256=MODEL, input=proof, scores_sha256=pins["scored_sha256"], n=len(triples),
                   no_line=sum(s["line_score"] is None for _, _, s in triples), code=confidence.scripts())
    receipt_raw = reader.read(scored.parent / "receipt.json")
    require(confidence.pack(receipt) == receipt_raw, "incorrect confidence receipt")
    pins.update(summary_sha256=proof["summary"], receipt_sha256=digest(receipt_raw),
                checkpoint_sha256=confidence.CHECKPOINT, coefficients_sha256=MODEL)
    return pins, {t[0]["id"]: t for t in triples}


def score(destination, expected, repository, observations, scored, model):
    meta, records = lock(destination, expected)
    pins, source = validate(destination / "inputs", observations, scored, model, meta["inputs_sha256"])
    with reader.pinned(repository) as engine:
        groups = compare(engine, records, source)
    for method in METHODS:
        require(sum(groups[g][method]["activity"]["calls"] for g in ("tables", "controls"))
                == meta["calls"][method], "missing logical calls")
    return dict(**summary(meta, expected), pins=pins, reader=reader.READER, groups=groups)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stage", "verify", "score"):
        cmd = commands.add_parser(name, allow_abbrev=False)
        if name != "score":
            cmd.add_argument("root", type=Path)
        cmd.add_argument("destination", type=Path)
        cmd.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
        if name != "stage":
            cmd.add_argument("--lock-sha", required=True)
        if name == "score":
            for key in ("observations", "scored", "model"):
                cmd.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "stage":
        report = stage(args.root, args.destination, args.reader)
    elif args.command == "verify":
        report = verify(args.root, args.destination, args.reader, args.lock_sha)
    else:
        report = score(args.destination, args.lock_sha, args.reader, args.observations, args.scored, args.model)
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
