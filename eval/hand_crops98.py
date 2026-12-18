"""Regenerate the study 74 blind rows and apply the fixed 79 heads and 97 rule.

Run python -B -m eval.hand_crops98 LAB [--replay CROPS_SHA] in the
four-thread CPU environment. A separate image interpreter owns the source
PNGs and LANCZOS. The pipe carries one grayscale page and its corrected
rectangles at a time. Only guard98/inputs/ is for blind recognition.

verify(lab, pin) authenticates the private links and blind files without
Torch, the old pages, any reader output or a reference manifest.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from . import hand_crops74 as old, bong_crops88 as bridge, hand_guard97 as guard

base, layout, margins = old.base, old.prior, bridge.margins
check, digest, packed, read = old.check, old.digest, old.packed, old.read
document, save = bridge.document, bridge.save
METHODS = ("base", "learned", "guard")
PAGES, ROWS = 33, 705
CROPS = "9b2c340ba31ae6e4decdf14933f3107929fc19ff6c6965f3effc232c9bd8a0e8"
DETECTOR = "26249a21007e610cfa63d5f538927d07803933cae1cbbfbf830844749a1714b8"
INPUTS = "81c15aa18376b7e3b4ae52bf3bfe0e573972f430ded223dc383fcbdd6713bf81"
GUARD = "20de05b857581077eec7d6c5ddf247866db73eb58f20ae37ddd1fbda786420a8"
PLAN = "d5f8c7d5e9827f8880c6b75b21bb7c051109c22b2bb926566cc220d70c5e3a13"
PINS = {
    "eval/hand_crops74.py": "f9deca464ecc3612ab60e2d4e02fbcced9b9158756927a6a238d540088f54eb9",
    "eval/hand_fit74.py": "b6ae8be2b6754666f5d24ae0112b8f843962069871c09616d643cced92b1cf9a",
    "eval/hand_page67.py": "455247a4fc186afdc97e0cccfa5e87a547f0de85bc211db1a97d5d74358d895f",
    "eval/hand_layout67.py": old.LAYOUT,
    "eval/hand_guard97.py": "73a969dbad3b7fe5407dbaf9a6cbfa2de94af9a1180e76299879b0168e6f3dbc",
    "eval/hand_margin_metrics79.py": "803c4d65ee06396887fdf8a11968a5caf091e81055776f7ef5013fde47320007",
    "eval/bong_crops88.py": "5675af430ac6d9cfbb23d96996c82d1200247620d0a2ff3183666583d9c981fa",
    "finetune/hand_lines/GUARD98.md": PLAN,
    **{p: bridge.PINS[p] for p in ("eval/bong_inputs76.py", "eval/hand_margin_boxes79.py",
        "eval/hand_margin_train79.py", "finetune/hand_lines/edge79.py", "finetune/hand_lines/margins79.py")},
}


def recipe():
    for name, pin in PINS.items():
        read(base.ROOT/name, pin)
    check(guard.source_pin() == GUARD and guard.BUCKETS == layout.BUCKETS and guard.ARMS == METHODS
          and bridge.layout is layout and bridge.VERSION == old.VERSION, "Different guard or geometry")
    return dict(program=digest(read(Path(__file__))), scripts=PINS, plan=PLAN, guard=GUARD, order=list(METHODS),
                original=CROPS, detector=DETECTOR, source=old.MANIFEST, models=bridge.LOCK, seeds=[1217, 1218, 1219],
                pages=PAGES, occurrences=ROWS, runtime=layout.RUNTIME, attribution=base.LICENSE,
                changes="Diagnostic grayscale pages, original and corrected line crops, resize and padding.")


def archive_check(summary):
    check(digest(packed(summary)+b"\n") == CROPS and summary["detector"] == DETECTOR
          and summary["inputs"] == INPUTS and summary["recipe"] == old.recipe()
          and summary["runtime"] == layout.RUNTIME and summary["occurrences"] == summary["unique"] == ROWS
          and summary["pages"] == PAGES, "Unrecognized study 74 archive")


def history(lab):
    """Only proposal geometry, anonymous row slots and crop receipts, never the old readings."""
    base.private(lab)
    base.private(lab/"detector74")
    base.private(lab/"page74")
    original = document(lab/"page74/crops.json", CROPS)
    archive_check(original)
    links = document(lab/"page74/links.json", original["links"])
    slots = bridge.slots(lab/"page74/inputs", INPUTS)
    proposals = document(lab/"detector74/predictions.json", DETECTOR)
    check(proposals["recipe"] == old.recipe() and len(links) == PAGES and len(slots) == ROWS,
          "Unexpected historical inputs")
    seen = set()
    for page, item in zip(links, proposals["predictions"], strict=True):
        check(page["id"] == item["id"] and page["routes"].keys() == {"learnt"}, "Changed proposal order")
        for crop, box in zip(page["routes"]["learnt"]["crops"], item["boxes"], strict=True):
            check(crop["box_r"] == crop["actual_box_r"] == box, "Changed detector rectangle")
            seen.add(bridge.validate_link(dict(crop, box=box), slots))
    check(seen == slots.keys(), "Incomplete baseline slots")
    return original, links


def restore(lab):
    """Load only the study 79 aggregate receipts and heads. Ignore the Median arm."""
    from . import hand_margin_boxes79 as edge
    models, _, states = bridge.restore(lab, edge)
    check(list(edge.head.SEEDS) == [1217, 1218, 1219] and len(models) == 3
          and all(not m.training for m in models), "Wrong edge model order or mode")
    return edge, models, states


def correct(gray, boxes, edge, models):
    """One ordered batch per page. Predict averages the three FP32 heads in FP64."""
    strips = [margins.edges(gray, b) for b in boxes]
    shifts = edge.predict(models, strips) if strips else np.empty((0, 4), np.float64)
    check(shifts.shape == (len(boxes), 4) and shifts.dtype == np.float64 and np.isfinite(shifts).all()
          and (np.abs(shifts) <= margins.CAP).all(), "Changed edge outputs")
    moved, failed = edge.adjust(boxes, shifts, *gray.shape[::-1])
    return moved, failed, digest(shifts.tobytes())


def routes(pool, gray, boxes, learned):
    """Keep the entire occurrence, including unsupported geometry and raw pixel identity."""
    first = old.layout(pool, gray, boxes)
    second = old.layout(pool, gray, learned)
    pairs = zip(first["crops"], second["crops"], strict=True)
    chosen = [b if guard.choose(a["bucket"], b["bucket"]) == "learned" else a for a, b in pairs]
    return dict(base=first, learned=second, guard=dict(first, crops=deepcopy(chosen)))


def baseline(records):
    """Restore the old single-route schema before remapping slot numbers."""
    return [dict(id=r["id"], routes=dict(learnt=deepcopy(r["routes"]["base"]))) for r in records]


def export(folder, records, pool, original):
    prior = baseline(records)
    first = defaultdict(dict)
    for page in prior:
        for crop in page["routes"]["learnt"]["crops"]:
            w, key = crop["bucket"], crop["raster_sha256"]
            if w is not None:
                first[w][key] = pool[w][key]
    # This requires byte identity of every old NPY, the sorted slot map and
    # all raw crop pixels, boxes and link metadata in original page order.
    _, blind = old.seal_inputs(prior, first)
    check(blind == INPUTS and digest(packed(prior)+b"\n") == original["links"], "Changed study 74 baseline")
    files, _ = old.seal_inputs(records, pool)
    (folder/"inputs").mkdir(mode=0o700)
    for name, raw in files.items():
        save(folder/"inputs"/name, raw)
    save(folder/"links.json", packed(records)+b"\n")


def image_job(lab, folder):
    """The image interpreter is responsible for every byte of the exported crops."""
    base.private(folder)
    recipe()
    runtime = dict(python=sys.version.split()[0], cv2=old.cv2.__version__, pillow=old.PIL.__version__,
                   numpy=np.__version__)
    check(runtime == layout.RUNTIME, "Use the authenticated study 67 image runtime")
    original, prior = history(lab)
    pool, records = defaultdict(dict), []
    for (uid, gray), page in zip(old.source(lab), prior, strict=True):
        row = page["routes"]["learnt"]
        check(uid == page["id"] and list(gray.shape[::-1]) == row["canvas"], "Reordered or resized page")
        raw = gray.tobytes()
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
        answer = json.loads(sys.stdin.buffer.readline())
        check(answer.keys() == {"id", "pixels", "learned"} and answer["id"] == uid
              and answer["pixels"] == digest(raw), "Misaligned edge corrections")
        boxes = [c["box_r"] for c in row["crops"]]
        records.append(dict(id=uid, routes=routes(pool, gray, boxes, answer["learned"])))
    export(folder, records, pool, original)


def exchange(lab, folder, links, edge, models):
    """Use an anonymous pipe between the pinned image and CPU Torch interpreters."""
    bench = Path(os.environ["BENCH74"])
    check(bench == Path.home()/"comptech-document-reader/.benchmark-env/lib/python3.12/site-packages",
          "Expected the study 74 image environment")
    cmd = [str(bench.parents[2]/"bin/python"), "-B", "-c",
           "from eval.hand_crops98 import image_job,Path,sys; image_job(*map(Path,sys.argv[1:]))",
           str(lab), str(folder)]
    env = dict(PYTHONPATH="/usr/lib/python3/dist-packages", PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HOME=str(Path.home()))
    expected, blocks, fallback = [], [], 0
    with subprocess.Popen(cmd, cwd=base.ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            for page in links:
                route = page["routes"]["learnt"]
                w, h = route["canvas"]
                raw = child.stdout.read(w*h)
                check(len(raw) == w*h, "Missing page from image worker")
                gray = np.frombuffer(raw, dtype=np.uint8).reshape(h, w)
                boxes = [c["box_r"] for c in route["crops"]]
                moved, failed, block = correct(gray, boxes, edge, models)
                expected.append(moved)
                blocks.append(block)
                fallback += failed
                child.stdin.write(packed(dict(id=page["id"], pixels=digest(raw), learned=moved))+b"\n")
                child.stdin.flush()
            child.stdin.close()
            check(not child.stdout.read(1) and child.wait() == 0, "Unexpected or failed image worker")
        finally:
            if child.poll() is None:
                child.kill()
    return expected, fallback, digest(packed(blocks))


def sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def validate_route(route, canvas, index):
    template = dict(angle=0, inverse=[[1, 0, 0], [0, 1, 0]], canvas=canvas, dbg={}, masked=False, mask=None)
    check(type(route["crops"]) is list and packed({k: v for k, v in route.items() if k != "crops"})
          == packed(template), "Changed page transform")
    seen = set()
    for j, c in enumerate(route["crops"], 1):
        box = c["box_r"]
        margins.check_box(box, *canvas)
        quad = layout.project(template["inverse"], box)
        natural, width = layout.geometry(box[2]-box[0], box[3]-box[1])
        expected = dict(box_r=box, actual_box_r=box, ordinal=j, quad=quad, poly=quad,
                        natural=natural, unsupported=width is None, bucket=width, slot=c["slot"],
                        raster_sha256=c["raster_sha256"], pixel_sha256=c["pixel_sha256"])
        check(packed(c) == packed(expected) and sha(c["pixel_sha256"]), "Changed crop occurrence")
        slot = bridge.validate_link(dict(c, box=box), index)
        if slot is not None:
            seen.add(slot)
    return seen


def verify_baseline(records, link_pin):
    """Recover the study 74 link digest from the union using only the Base raster hashes."""
    prior = baseline(records)
    rows = [c for page in prior for c in page["routes"]["learnt"]["crops"]]
    buckets = defaultdict(set)
    for c in rows:
        if not c["unsupported"]:
            buckets[c["bucket"]].add(c["raster_sha256"])
    slots = {(w, key): j for w, keys in buckets.items() for j, key in enumerate(sorted(keys))}
    for c in rows:
        if not c["unsupported"]:
            c["slot"] = slots[c["bucket"], c["raster_sha256"]]
    check(digest(packed(prior)+b"\n") == link_pin, "Base pixels, padding, order or boxes changed")


def validate(records, index, link_pin):
    check(type(records) is list and len(records) == len({p["id"] for p in records}) == PAGES
          and 0 < len(index) <= ROWS*2, "Unexpected page or raster count")
    covered = {k: set() for k in METHODS}
    for page in records:
        routes = page["routes"]
        check(page.keys() == {"id", "routes"} and sha(page["id"]) and routes.keys() == set(METHODS),
              "Missing route, page identity or unexpected information")
        page["routes"] = {k: routes[k] for k in METHODS}
        canvas = routes["base"]["canvas"]
        check(type(canvas) is list and len(canvas) == 2 and all(type(x) is int and x > 0 for x in canvas),
              "Invalid canvas")
        for method in METHODS:
            covered[method].update(validate_route(routes[method], canvas, index))
    check(covered["base"] | covered["learned"] == index.keys(), "Missing or extraneous slot")
    verify_baseline(records, link_pin)
    order, raw, decisions = guard.decisions(records)
    check(decisions["n"] == ROWS, "Changed proposal count")
    for page, schedule in zip(records, order, strict=True):
        routes = page["routes"]
        choices = [routes[name]["crops"][i] for i, name in enumerate(schedule)]
        check(packed(choices) == packed(routes["guard"]["crops"]), "Guard is not the chosen occurrence")
    # Independently recompute coverage directly from the exported Guard
    # occurrences, including unsupported originals and all repeated uses.
    widths = {k: [c["bucket"] for r in records for c in r["routes"][k]["crops"]] for k in METHODS}
    counts = {}
    for k, values in widths.items():
        counts[k] = dict(uses=len(values), unsupported=values.count(None), distinct=len(covered[k]))
        check(len(values) == ROWS and guard.workload(values) == decisions["work"][k], "Wrong route coverage")
    for limit in layout.BUCKETS:
        eligible = {k: {i for i, w in enumerate(ws) if w is not None and w <= limit}
                    for k, ws in widths.items()}
        check(eligible["guard"] == eligible["base"] | eligible["learned"], "Guard lost supported occurrences")
    return dict(counts=counts, decisions=decisions, decision_sha256=digest(raw), unique=len(index))


def verify_folder(folder, pin):
    base.private(folder)
    summary = document(folder/"crops.json", pin)
    archive_check(summary["archive"])
    fixed = recipe()
    check(summary.keys() == fixed.keys() | {"archive", "inputs", "links", "counts", "decisions",
          "decision_sha256", "unique", "residuals", "fallbacks", "states"}
          and packed({k: summary[k] for k in fixed}) == packed(fixed)
          and type(summary["fallbacks"]) is int and 0 <= summary["fallbacks"] <= ROWS
          and sha(summary["residuals"]) and type(summary["states"]) is list
          and len(summary["states"]) == len(set(summary["states"])) == 3 and all(map(sha, summary["states"])),
          "Changed crop recipe or model evidence")
    records = document(folder/"links.json", summary["links"])
    index = bridge.slots(folder/"inputs", summary["inputs"])
    proof = validate(records, index, summary["archive"]["links"])
    check(packed(proof) == packed({k: summary[k] for k in proof}), "Altered totals or guard schedule")
    return records, summary


def verify(lab, pin):
    """Later observation and decode outputs share this parent but are never opened here."""
    lab = Path(lab)
    base.private(lab)
    return verify_folder(lab/"guard98", pin)


def build(lab, folder):
    settings = recipe()
    original, prior = history(lab)
    edge, models, states = restore(lab)
    moved, fallbacks, residuals = exchange(lab, folder, prior, edge, models)
    check(states == [edge.training.state(m) for m in models] and not edge.torch.cuda.is_initialized()
          and settings == recipe(), "Edge state, device or code drift")
    read(lab/"margin79/models.lock", bridge.LOCK, restricted=True)
    raw = read(folder/"links.json", restricted=True)
    records = json.loads(raw)
    check(packed(moved) == packed([[c["box_r"] for c in p["routes"]["learned"]["crops"]] for p in records]),
          "Changed ordered edge corrections")
    inputs = digest(read(folder/"inputs/hashes.json", restricted=True))
    proof = validate(records, bridge.slots(folder/"inputs", inputs), original["links"])
    summary = dict(settings, archive=original, links=digest(raw), inputs=inputs, states=states,
                   fallbacks=fallbacks, residuals=residuals, **proof)
    pin = save(folder/"crops.json", packed(summary)+b"\n")
    verify_folder(folder, pin)
    return pin


def publish(lab, dest, replay=None):
    base.private(lab)
    base.private(dest.parent)
    base.local(dest)
    if replay is None:
        check(not os.path.lexists(dest), "Expected an unused crop folder")
    else:
        verify_folder(dest, replay)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)/"stage"
        folder.mkdir(mode=0o700)
        result = build(lab, folder)
        if replay is not None:
            check(result == replay, "Different crop receipt on replay")
            for path in folder.rglob("*"):
                if path.is_file():
                    existing = dest/path.relative_to(folder)
                    check(read(path, restricted=True) == read(existing, restricted=True), "Changed crop bytes")
        else:
            check(not os.path.lexists(dest), "Destination appeared during the run")
            folder.rename(dest)
    return result


def stage(lab, replay=None):
    lab = Path(lab).absolute()
    return publish(lab, lab/"guard98", replay)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--replay")
    print(stage(**vars(cli.parse_args())))
