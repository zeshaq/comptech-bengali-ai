"""Paired offline geometry trial. Only changed development crops are eligible for OCR."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from uuid import UUID

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import small_grid
import spotting_layout as layout
from score_ocr_lines import bench, check_experiment, load_run, measure, read_rows
import spotting

MANIFEST = "c4d39894eead41e3a8113b94398a309204115b5b95836fe073dd9f1ed54c8c94"
REFERENCES = "a1efdb463eae608dcf1715d8b7386cee7f63d06c6cc472266c9051c41799d021"
CROPS = "8cf79500732f6d44f393e94e91eb05d2abe0f5f7e81876143fc95a15bb468c7c"


def compare(source):
    cv2.setNumThreads(1)
    for page, image in source:
        base = layout.segment_v5.segment_lines_v5(image)
        frozen = base["angle"], deepcopy(base["lines"])
        original = layout.segment_v5.crops_v5(image, base)
        proposal = small_grid.choose(image, base)
        if frozen != (base["angle"], base["lines"]):
            raise ValueError("Changed baseline geometry or order")
        output = layout.segment_v5.crops_v5(image, proposal)
        if proposal is base and any(not np.array_equal(a, b) for a, b in zip(original, output, strict=True)):
            raise ValueError("Changed fallback pixels")
        yield page, image, base, original, proposal, output


def crops(changes):
    records, files, mapping = [], {}, []
    for page, result, images in changes:
        if (page["kind"] != "grid" or not result.get("offline_grid")
                or match(page, result["lines"]) != tuple(enumerate(range(6)))
                or [line["cell"] for line in result["lines"]] != [r["cell"] for r in page["lines"]]):
            raise ValueError("Expected only the activated development grids")
        detected = []
        for i, (line, crop) in enumerate(zip(result["lines"], images, strict=True)):
            ok, png = cv2.imencode(".png", crop)
            if not ok:
                raise ValueError("PNG encoding failed")
            digest = sha256(png).hexdigest()
            join = [page["id"], i, line, digest]
            key = sha256(json.dumps(join, sort_keys=True, allow_nan=False).encode()).hexdigest()
            records.append(dict(id=key, img=key + ".png", image_sha256=digest))
            files[key + ".png"] = png.tobytes()
            detected.append(dict(line, id=key))
        mapping.append((page, detected))
    files["manifest.jsonl"] = "".join(json.dumps(row) + "\n" for row in records).encode()
    return records, files, mapping


def stage(root, files, prepare):
    folder = root / "inputs"
    if sha256(files["manifest.jsonl"]).hexdigest() != CROPS:
        raise ValueError("Changed development grid geometry, crop bytes or order")
    if prepare:
        if any((p / ".git").exists() for p in (root.resolve(), *root.resolve().parents)):
            raise ValueError("Choose private storage outside Git")
        root.mkdir(mode=0o700)
        folder.mkdir(mode=0o700)
        for name, data in files.items():
            spotting.write(folder / name, data)
        return
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != files.keys():
        raise ValueError("Changed staged inventory")
    for name, data in files.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise ValueError("Changed staged files")


def match(page, lines):
    return spotting.match([[spotting.iou(line["poly"], r["quad"]) for r in page["lines"]] for line in lines])


def recognition(mapping, readings):
    counts = Counter()
    for page, lines in mapping:
        counts.update(layout.measure(page, lines, readings))
        for i, j in match(page, lines):
            row = readings[lines[i]["id"]]
            value = measure(dict(row, split="dev", ref=page["lines"][j]["ref"]))
            if value["digit_lines"]:
                counts.update(digit_cells=1,
                              digits_exact=int(not row["truncated"] and not value["digit_changes"]),
                              digits_value=int(not row["truncated"] and not value["digit_value_changes"]))
    counts["ger_percent"] = round(100 * counts["g_err"] / counts["g_ref"], 3)
    return counts


def score(mapping, records, runs):
    devices, report = set(), {}
    for name, run in zip(("base", "v1"), runs, strict=True):
        info, rows = load_run(run, records)
        check_experiment(info, rows, read_rows(run / "batches.jsonl"))
        parent = bench.MODELS[name]
        uid = info.get("gpu_uuid")
        if (info["repo"] != parent.repo or info["revision"] != parent.revision or info["batch_size"] != 1
                or info["gpu"] != "NVIDIA L40S" or not isinstance(uid, str) or not UUID(uid).int):
            raise ValueError("Expected ordinary base and v1 singleton runs on one L40S")
        devices.add(uid)
        report[name] = dict(calls=len(rows), seconds=info["seconds"], generated=info["tokens"],
                            prompt=sum(r["prompt_tokens"] for r in rows), revision=parent.revision,
                            metrics=recognition(mapping, {r["id"]: r for r in rows}))
    if len(devices) != 1:
        raise ValueError("Different GPUs")
    return report


def challenge(root):
    folder = root / "inputs"
    labels = (root / "refs.json").read_bytes()
    if (sha256(labels).hexdigest() != REFERENCES
            or sha256((folder / "manifest.jsonl").read_bytes()).hexdigest() != MANIFEST):
        raise ValueError("Unexpected grid challenge")
    for page, item in zip(json.loads(labels), bench.load_records(folder), strict=True):
        image = cv2.imread(str(folder / item["img"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if (page["id"] != item["id"] or image is None
                or image.shape[:2] != (page["height"], page["width"])):
            raise ValueError("Unexpected challenge order or dimensions")
        yield page, image


def development(root):
    for page, image in layout.pages(root):
        page.update(table=page["kind"] == "grid", cells=[])
        if page["table"]:
            # Frozen 3 × 2 layout in spotting_pages.paper. Labels never enter choose().
            for i, line in enumerate(page["lines"]):
                r, c = divmod(i, 2)
                x, y = 36 + 428 * c, 46 + 204 * r
                line.update(cell=[r, c], part=0)
                quad = [[x, y], [x + 428, y], [x + 428, y + 204], [x, y + 204]]
                page["cells"].append(dict(cell=[r, c], span=[1, 1], count=1, quad=quad))
        yield page, image


def inside(outer, inner):
    """Clockwise convex polygons in image space with 0.0001-pixel tolerance."""
    for i, b in enumerate(outer):
        a = outer[i - 1]
        threshold = -1e-4 * math.dist(a, b)
        if any(spotting.side(a, b, p) < threshold for p in inner):
            return False
    return True


def geometry(page, image, result, images):
    lines, refs = result["lines"], page["lines"]
    cells = {tuple(c["cell"]): c for c in page["cells"]}
    matched = {j: i for i, j in match(page, lines)}
    ids = [tuple(line["cell"]) + (line.get("part", 0),) for line in lines if "cell" in line]
    totals = layout.measure(page, lines)
    totals.update(id_collisions=len(ids) - len(set(ids)),
                  empty_fills=sum(cells.get(i[:2], {}).get("count") == 0 for i in ids))
    for line, crop in zip(lines, images, strict=True):
        if result.get("offline_grid"):
            x, y, u, v = line["box_r"]
            direct = line["poly"] == [[x, y], [u, y], [u, v], [x, v]]
            totals["pixel_errors"] += int(not direct or not np.array_equal(crop, image[y:v, x:u]))
    for j, ref in enumerate(refs):
        totals["split"] += int(sum(spotting.iou(item["poly"], ref["quad"]) > 0 for item in lines) > 1)
        line = lines[matched[j]] if j in matched else None
        for word in ref.get("words", []):
            hits = [i for i, item in enumerate(lines) if inside(item["poly"], word)]
            totals.update(words=1, words_matched=int(matched.get(j) in hits),
                          words_shared=int(len(hits) > 1), words_uncovered=int(not hits))
        if line is None:
            continue
        if not ref.get("words"):
            totals["clipped_lines"] += int(not inside(line["poly"], ref["quad"]))
        anchor = ref.get("cell")
        if anchor is not None:
            cell = cells[tuple(anchor)]
            totals["escaped"] += int(not inside(cell["quad"], line["poly"]))
            totals["correct_id"] += int(line.get("cell") == anchor and line.get("span", [1, 1]) == cell["span"]
                                        and line.get("part", 0) == ref["part"])
        elif "cell" in line:
            totals["outside_tagged"] += 1
    exact = len(lines) == len(refs) and all(matched.get(j) == j for j in range(len(refs)))
    errors = ("escaped", "clipped_lines", "split", "words_shared", "outside_tagged",
              "id_collisions", "empty_fills", "pixel_errors")
    valid = exact and not any(totals[k] for k in errors)
    owners = sum(ref.get("cell") is not None for ref in refs)
    totals.update(geometric=int(exact), owner_lines=owners,
                  structural=int(page["table"] and valid and totals["words_matched"] == totals["words"]
                                 and totals["correct_id"] == owners))
    return totals, set(matched)


def evaluate(source, export=False):
    results, changes = {}, []
    for page, image, base, original, proposal, output in compare(source):
        old, previous = geometry(page, image, base, original)
        active = proposal is not base
        new, current = geometry(page, image, proposal, output) if active else (old, previous)
        if active and export:
            changes.append((page, proposal, output))
        for kind in (page["kind"], "tables" if page["table"] else "controls"):
            group = results.setdefault(kind, defaultdict(Counter))
            group["v5"].update(old)
            group["trial"].update(new)
            group["paired"].update(activated=int(active), deferred=int(not active),
                                   gained=len(current - previous), lost=len(previous - current),
                                   invalid=int(active and not new["structural"]),
                                   added_crops=max(0, new["predicted"] - old["predicted"]),
                                   fallback_structural=int(not active and new["structural"]))
    return results, changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", type=Path)
    parser.add_argument("--challenge", action="store_true", help="Score frozen geometry only")
    parser.add_argument("--crops", type=Path, help="Fresh development stage, or an existing stage with --score")
    parser.add_argument("--score", nargs=2, type=Path, metavar=("BASE", "V1"))
    args = parser.parse_args()
    if (args.challenge and args.crops) or (args.score and not args.crops):
        parser.error("Only development crops may be staged or scored")
    source = challenge(args.pages) if args.challenge else development(args.pages)
    geometry_report, selected = evaluate(source, export=bool(args.crops))
    report = dict(geometry=geometry_report)
    if args.challenge:
        tables, controls = geometry_report["tables"], geometry_report["controls"]
        report["passed"] = (not controls["paired"]["activated"] and not tables["paired"]["invalid"]
                            and not tables["paired"]["lost"] and tables["paired"]["gained"] > 0
                            and tables["trial"]["structural"] > tables["v5"]["structural"])
    if args.crops:
        records, files, mapping = crops(selected)
        stage(args.crops, files, not args.score)
        report.update(manifest=CROPS, calls=len(records))
        if args.score:
            report["recognition"] = score(mapping, records, args.score)
    print(json.dumps(report, indent=2))
