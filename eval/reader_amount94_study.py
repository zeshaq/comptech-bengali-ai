"""Authenticate both fixed studies and compute the aggregate comparison for study 94."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

if __package__:
    from . import print_amounts86_study as previous, reader_amount94_metrics as metrics
else:
    import print_amounts86_study as previous
    import reader_amount94_metrics as metrics

observer = metrics.observer
check, encode = observer.require, observer.encode
BASE = "678aca540c294b8eb68a99469a3f8d9dd78179d9ef922f6c0526e23842b0816a"


def scripts():
    here = Path(__file__).resolve().parent
    check(all(Path(m.__file__).resolve() == here/(name+".py") for m, name in (
          (observer, "reader_amount94"), (metrics, "reader_amount94_metrics"),
          (previous, "print_amounts86_study"))) and previous.metrics is metrics.old
          and previous.source_pin() == BASE, "Scorer source drift")
    return {name: previous.digest(here/name) for name in ("READER-AMOUNT94.md", "reader_amount94.py",
            "reader_amount94_metrics.py", "reader_amount94_study.py")}


def source_pin():
    return sha256(encode(scripts())).hexdigest()


def verified(path, pin, many=False):
    observer.private(path)
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "Different source receipt")
    if many:
        rows = [json.loads(s, object_pairs_hook=observer.unique) for s in raw.splitlines()]
        check(raw == b"".join(map(encode, rows)), "Noncanonical readings")
        return rows
    return json.loads(raw, object_pairs_hook=observer.unique)


def validate(row, uid, amount):
    check(row.keys() == {"id", "boxes", *observer.VIEWS} and row["id"] == uid and
          type(row["boxes"]) is list and len(row["boxes"]) <= 1, "Unexpected glyph roster")
    boxes = row["boxes"]
    if boxes:
        x, y, u, v = boxes[0]
        check(type(boxes[0]) is list and all(type(z) is int for z in boxes[0])
              and 0 <= x < u <= 512 and 0 <= y < v <= 80, "Out-of-bounds extent")
    for name, margin in observer.VIEWS.items():
        item, expected, cause = row[name], [], "no_region"
        if boxes:
            expected = [max(0, x-margin), max(0, y-margin), min(512, u+margin), min(80, v+margin)]
            a, b, c, d = expected
            cause = "over_limit" if (c-a)*(d-b) > 32768 else None
        check(item.keys() == {"box", "token", "reason"} and encode(item["box"]) == encode(expected),
              "Wrong source coordinates")
        token, reason = item["token"], item["reason"]
        if cause:
            check(reason == cause and token is None, "Unobserved pixels produced a token")
        elif token is None:
            check(reason in observer.REASONS[2:], "Unrecorded glyph refusal")
        else:
            check(type(token) is str and 0 < len(token) <= amount.MAX_GLYPHS
                  and set(token) <= set(amount.ALPHABET) and reason is None, "Unbound Reader token")


def shapes(folder, reader, pin, inputs, items, proof):
    observer.private(folder, True)
    check({p.name for p in folder.iterdir()} == {"observations.jsonl", "summary.json"}, "Different observation set")
    meta = verified(folder/"summary.json", pin)
    blobs = observer.sources(reader)
    _, amount = observer.modules(blobs)
    required = dict(version=observer.VERSION, inputs=inputs, n=observer.COUNT, regions=proof["regions"],
                    geometry=proof["geometry"], reader=observer.READER, runtime=observer.runtime(),
                    fonts=observer.fonts(amount.shapes), font_pins=amount.shapes.FONTS, workers=4,
                    scripts={k: sha256(v).hexdigest() for k, v in blobs.items()})
    check(meta.keys() == {*required, "timing", "observations", "counts"}
          and all(encode(meta[k]) == encode(v) for k, v in required.items())
          and (folder/"summary.json").read_bytes() == encode(meta), "Changed observation evidence")
    ticks = meta["timing"]
    check(all(math.isfinite(ticks[k]) and 0 < ticks[k] for k in (
          "elapsed_seconds", "worker_cpu_seconds", "observe_seconds", "recheck_seconds"))
          and ticks["elapsed_seconds"] >= ticks["observe_seconds"]+ticks["recheck_seconds"], "Invalid timing")
    rows = verified(folder/"observations.jsonl", meta["observations"], True)
    check(len(rows) == len(items) == observer.COUNT and observer.geometry(rows) == proof["geometry"],
          "Different occupied regions")
    counts = {name: dict.fromkeys(("token", *observer.REASONS), 0) for name in observer.VIEWS}
    for item, row in zip(items, rows, strict=True):
        validate(row, item["id"], amount)
        for name in observer.VIEWS:
            counts[name][row[name]["reason"] or "token"] += 1
    check(counts == meta["counts"], "Different shape frequencies")
    return meta, rows


def run(lab, reader, base, observer_pin, source):
    observer.private(lab, True)
    observer.private(lab/"scores", True)
    check(lab.absolute() == lab.resolve() and not any((p/".git").exists() for p in [lab, *lab.parents])
          and not (lab/"scores").is_symlink() and source_pin() == source, "Different lab or analysis")
    out = lab/"scores/amount94.json"
    check(not os.path.lexists(out), "Refusing to replace results")
    earlier = verified(lab/"scores/amounts86.json", base)
    check(earlier["source_pin"] == BASE and earlier["sources_sha256"] == previous.sources(),
          "Incorrect base study")
    state, _, end = previous.seal.pack_models(lab, earlier["supplement"], earlier["pack"])
    hosts = [earlier["host"][tag] for tag in previous.runs.FITS]
    items, proof, texts, records = previous.observe(lab, state, earlier["model_lock"], end, hosts)
    check(proof == earlier["position"] and state["inputs"] == earlier["inputs"]
          and records == earlier["runtime"], "Different OCR series")
    meta, observations = shapes(lab/"amount94", reader, observer_pin, state["inputs"], items, proof)
    groups = previous.panel.load(lab/"amount86-dev", earlier["pack"])
    rows = sorted((r for group in groups.values() for r in group), key=lambda r: r[0])
    check([(i, item) for i, _, item in rows] == list(enumerate(items)), "Changed reference order")
    metrics_report = metrics.score([r for _, r, _ in rows], texts, observations)
    for crop in observer.VIEWS:
        for arm in metrics.old.ARMS:
            for view in metrics.old.SINGLE:
                measured = metrics_report["methods"][crop][arm]["pooled"][view]
                before = earlier["across"][arm]["pooled"][view]
                check(measured["ocr_exact"] == before["exact"] and measured["n"] == before["n"],
                      "Copied OCR counts no longer match study 86")
    check(source_pin() == source and previous.digest(lab/"scores/amounts86.json") == base
          and previous.digest(lab/"amount94/summary.json") == observer_pin
          and previous.digest(lab/"amount94/observations.jsonl") == meta["observations"],
          "Changed sources or decisions")
    summary = dict(metrics_report, base=base, observer=observer_pin, receipt=meta,
                   source_pin=source, scripts=scripts(), base_source=BASE)
    result = encode(summary)
    with out.open("xb") as f:
        f.write(result)
    check(out.read_bytes() == result, "Score write failed")
    return sha256(result).hexdigest()


if __name__ == "__main__":
    os.umask(0o077)
    sys.addaudithook(observer.offline)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("lab", "reader"):
        cli.add_argument(k, type=Path)
    for k in ("base", "observer-pin", "source"):
        cli.add_argument("--"+k, required=True)
    print(run(**vars(cli.parse_args())))
