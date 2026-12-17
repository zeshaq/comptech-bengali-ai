"""Freeze a blind crop union and a private occurrence ledger for the Grid 62 comparison."""
import argparse
import base64
from collections import Counter
import json
import os
from pathlib import Path
import re
import secrets
import sys

import grid_recognition as grid
import grid62_metrics as metrics

read, parse, require = grid.reader.read, grid.reader.parse, grid.require
checked, digest, encode = grid.checked, grid.digest, grid.encode
private, write = grid.printed_evidence.private, grid.printed_evidence.write
PAGES = "10397f401b162eea328595458ebdae8be8e6a239b8aded5b40e1fdd9347d97fb"
PINS = {
    "grid62": "b2869f272729fc38130611478bb059d0233dec05f0c5036b768d6c360f05a9b6",
    "grid62_metrics": "28da202981af83a50bddc1da10eeace4fd97bb064a8e413ffe686c0f51a3069e",
    "grid62_coverage": "42f83d4ca7d0f4e6768225d82483064e0ce83e39fa3aa0d59e9fbbde41deeb85",
    "grid_method": "79cf46dd15b4c0bd407bcecc1f7d9e8c41c220461776b855d84341b45c778709",
}


def sources():
    for name, pin in PINS.items():
        checked(Path(__file__).with_name(name + ".py"), pin)
    return dict(grid.scripts(), **PINS, stage=digest(read(Path(__file__))))


def inputs(root):
    """The page generator has a separate pinned environment. Verify its immutable result."""
    private(root)
    folder = root / "inputs"
    private(folder)
    info = parse(checked(root / "summary.json", PAGES))
    refs = json.loads(checked(root / "refs.json", info["refs_sha256"]))
    manifest = checked(folder / "manifest.jsonl", info["inputs_sha256"])
    items = [parse(r) for r in manifest.splitlines()]
    require(len(items) == len(refs) == len({r["id"] for r in items}) == 192
            and {p.name for p in folder.iterdir()} == {x["img"] for x in items} | {"manifest.jsonl"},
            "Wrong page inventory")
    for item, page in zip(items, refs, strict=True):
        require(set(item) == grid.reader.IDENTITY and item == {k:page[k] for k in item}
                and item["img"] == item["image_sha256"] + ".png", "Changed page identity")
        yield page, checked(folder / item["img"], item["image_sha256"])


def baseline_state(result):
    mask = result.get("rules_mask")
    return encode(dict(lines=result["lines"], angle=result["angle"], table=result["dbg"].get("table", False),
                       mask=None if mask is None else [mask.shape, str(mask.dtype), digest(mask.tobytes())]))


def freeze(engine, segment, image, output, prefix, data, active, method):
    import cv2
    import numpy as np

    matrix, w, h = segment._rot_matrix(image.shape[1], image.shape[0], output["angle"])
    inverse = cv2.invertAffineTransform(matrix)
    inverse[:, 2] += 0.5 - inverse[:, :2].sum(axis=1) * 0.5
    canvas = segment.deskew_full(image, output["angle"])
    mask = output.get("rules_mask")
    require(canvas.shape == (h, w, 3), "Unexpected rotated dimensions")
    if mask is not None:
        # Reproduce nearest-neighbor sampling independently of crops_v5.
        ys = np.arange(h, dtype=np.int64)*mask.shape[0]//h
        xs = np.arange(w, dtype=np.int64)*mask.shape[1]//w
        canvas = canvas.copy()
        canvas[mask[ys[:, None], xs] > 0] = 255
    declared = bool(output.get("dbg", {}).get("table", False))
    if active:
        require(method in ("small", "closed") and
                output.get("offline_grid" if method == "small" else "offline_grid_method") is True
                and mask is None, "Missing detector declaration")
        declared = True
    route = dict(active=active, structural=declared, masked=mask is not None, angle=float(output["angle"]),
                 inverse=inverse.tolist(), crops=[], cells=output.get("cells", []))
    if method == "closed" and active:
        require(route["inverse"] == output["inverse"] and route["cells"], "Missing or changed cell geometry")
    images = segment.crops_v5(image, output)
    for i, (row, pixels) in enumerate(zip(output["lines"], images, strict=True)):
        x, y, u, v = row["box_r"]
        require(0 <= x < u <= w and 0 <= y < v <= h and np.array_equal(canvas[y:v, x:u], pixels)
                and np.array_equal(pixels[:, :, 0], pixels[:, :, 1])
                and np.array_equal(pixels[:, :, 0], pixels[:, :, 2]), "Unexpected crop bytes")
        version = f"grid-{prefix}-{i}"
        require(engine.identifier(version), "Unusable crop version")
        width, height = u-x, v-y
        plane = pixels[:, :, 0].tobytes()
        allowed = 4 <= width <= 2048 and 4 <= height <= 256
        if allowed:
            raw = base64.b64decode(engine.png.encode(width, height, plane), validate=True)
            key = digest(raw)
            asset = (dict(id=key, image_sha256=key, img=key+".png", width=width, height=height), raw)
            require(data.setdefault(key, asset) == asset, "Conflicting crop identity")
        else:
            key = "unsupported-" + digest(encode([width,height])+plane)
        crop = dict(row, id=key, version=version, eligible=allowed)
        crop["actual"] = grid.project(route, crop, [0, 0, width, height])
        if active:
            require(crop["actual"] == row["poly"], "Detector source polygon mismatch")
        route["crops"].append(crop)
    return route


def unchanged(route):
    """A deferral may differ only in the unique occurrence version."""
    return encode(dict(route, crops=[{k:v for k,v in c.items() if k != "version"} for c in route["crops"]]))


def routes(engine, image, prefix, data):
    import grid_method
    import small_grid

    segment = grid_method.segment_v5
    image.flags.writeable = False
    original = segment.segment_lines_v5(image)
    frozen = baseline_state(original)
    out = {}
    for method, choose in zip(metrics.METHODS, (None, small_grid.choose, grid_method.choose), strict=True):
        result = choose(image, original) if choose else original
        require(frozen == baseline_state(original), "Mutated v5")
        active = result is not original
        out[method] = freeze(engine, segment, image, result, prefix+"-"+method, data, active, method)
        if not active:
            require(unchanged(out[method]) == unchanged(out["v5"]), "Changed deferral")
    return out


def build(root, repository, nonce):
    import cv2
    import numpy as np

    pins = sources()
    require(cv2.__version__ == "5.1.0" and np.__version__ == "2.5.5"
            and re.fullmatch("[0-9a-f]{32}", nonce), "Wrong environment or nonce")
    cv2.setNumThreads(1)
    sys.path.insert(0, str(grid.ROOT / "scan-service/eval"))
    data, records = {}, []
    with grid.reader.pinned(repository) as engine:
        for i,(page, raw) in enumerate(inputs(root)):
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            require(image is not None and image.shape == (page["height"], page["width"], 3), "Bad page dimensions")
            records.append(dict(page=page, routes=routes(engine, image, f"{nonce}-{i}", data)))
    files = {"inputs/"+item["img"]: png for item, png in data.values()}
    files["inputs/manifest.jsonl"] = blind = b"".join(encode(data[k][0]) for k in sorted(data))
    files["routes.jsonl"] = ledger = b"".join(map(encode, records))
    meta = dict(version="grid62-observe-1", reader=grid.reader.READER, scripts=pins, panel=PAGES, nonce=nonce,
                inputs_sha256=digest(blind), routes_sha256=digest(ledger), unique_inputs=len(data),
                calls={m:sum(len(r["routes"][m]["crops"]) for r in records) for m in metrics.METHODS})
    files["metadata.json"] = encode(meta)
    return files


def lock(folder, pin):
    private(folder)
    blind = folder/"inputs"
    private(blind)
    meta = parse(checked(folder/"metadata.json", pin))
    require(meta["panel"] == PAGES and meta["reader"] == grid.reader.READER and meta["scripts"] == sources()
            and {p.name for p in folder.iterdir()} == {"inputs","routes.jsonl","metadata.json"}, "Changed stage")
    records = [parse(line) for line in checked(folder/"routes.jsonl", meta["routes_sha256"]).splitlines()]
    calls = Counter()
    versions, keys = set(), {}
    require(len(records) == len({r["page"]["id"] for r in records}) == 192, "Lost pages")
    for r in records:
        require(set(r["routes"]) == set(metrics.METHODS), "Lost detector")
        for method, route in r["routes"].items():
            calls[method] += len(route["crops"])
            for c in route["crops"]:
                versions.add(c["version"])
                if c["eligible"]:
                    x,y,u,v = c["box_r"]
                    key = c["id"]
                    keys[key] = dict(id=key,img=key+".png",image_sha256=key,width=u-x,height=v-y)
    require(calls == meta["calls"] and calls.total() == len(versions) and len(keys) == meta["unique_inputs"]
            and {p.name for p in blind.iterdir()} == {k+".png" for k in keys} | {"manifest.jsonl"},
            "Incorrect logical or physical inventory")
    require(checked(blind/"manifest.jsonl", meta["inputs_sha256"]) == b"".join(encode(keys[k]) for k in sorted(keys)),
            "Manifest differs from routes")
    for key in keys:
        checked(blind/(key+".png"), key)
    return meta, records


def stage(root, folder, repository, pin):
    if pin:
        meta, _ = lock(folder, pin)
        for name, raw in build(root, repository, meta["nonce"]).items():
            require(read(folder/name) == raw, "Non-reproducible stage")
    else:
        private(folder.parent)
        require(not folder.exists() and not folder.is_symlink()
                and not folder.resolve().is_relative_to(root.resolve()), "Use a new destination")
        files = build(root, repository, secrets.token_hex(16))
        folder.mkdir(mode=0o700)
        (folder/"inputs").mkdir(mode=0o700)
        for name, raw in files.items():
            write(folder/name, raw)
        pin = digest(files["metadata.json"])
        meta, _ = lock(folder, pin)
    return grid.summary(meta, pin)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "repository"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--pin", help="Rebuild and compare an existing stage")
    print(json.dumps(stage(**vars(cli.parse_args())), sort_keys=True))
