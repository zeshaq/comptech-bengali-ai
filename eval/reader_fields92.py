"""Authenticate the synthetic receipt archive and collect local extraction evidence before scoring."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys
import time

from PIL import Image

if __package__:
    from . import reader_receipt_pages as old
else:
    if sys.flags.isolated:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reader_receipt_pages as old

check, encode, reader = old.require, old.encode, old.reader
PLAN = "ecbb9dbd7e606868097e66791d3f34f3e21b6fb1a85a2f1b271b536e3e9fae37"
OLD = "4d5513879f722066d454c2041c8f4105763abac48f5963ccef2586c6931b21ff"
READER = "704f61294ba2170a9d6bcdff672d9d7be24a6640"
GATEWAY = "fd8ddc6abbec4001f688538f909dbd7ce48a84eb"
PINS = {
    "reader31/metadata.json": "d560d4afc4ffb8a1cb1153c3c7ae29fdc5e72da9fb536b3b18b5921d0ece2ab9",
    "results/obs29-page/summary.json": "4b11b5e9cfe94c15340c5aa6855bcd25b800856aeb0e9e25055ddaae9c31a990",
    "results/obs29-page/observations.jsonl": "1dc1b3e5b8200205ca2f895f9c93c0196d1a26d017902df86f78a87e91978ebf",
    "calibrate29/page.json": "7a543a22281d1d28a99e96921f3b37579931585285d48c0589193b0eb5209ba8",
    "calibrate29/page/receipt.json": "f6641162791e616fde68f87cf42c0964eb030d310dc97ebeea48a467992cba95",
    "calibrate29/page/scored.jsonl": "32978a414f25022a935da3b93dd95d833752aecb61499f893d97201c52e1e7f9",
    "scores/reader31.json": "b47dfe16d714e55544ffd7439863ef196698d80e1f4c9521c6c8035d4070b4ee",
}


def private(root):
    check(root.absolute() == root.resolve() and root.is_dir() and root.stat().st_uid == os.getuid()
          and not root.stat().st_mode & 0o077
          and not any(os.path.lexists(p/".git") for p in (root, *root.parents)), "Use a private lab")


def verify(lab, repository):
    """Replay the original preparations. Do not re-encode arbitrary inputs as receipts."""
    private(lab)
    old.checked(Path(__file__).with_name("READER-FIELDS92.md"), PLAN)
    old.checked(Path(old.__file__), OLD)
    def receipt(name):
        return reader.parse(old.checked(lab/name, PINS[name]))
    history = receipt("scores/reader31.json")
    calibration = receipt("calibrate29/page.json")
    summary = receipt("results/obs29-page/summary.json")
    archived = lab/"reader31"
    pages, meta = old.verify(repository, lab/"receipt30", archived, PINS["reader31/metadata.json"])
    record = calibration["input"]
    check(calibration == receipt("calibrate29/page/receipt.json")
          and history["study"] == meta and len(pages) == 96 and meta["words"] == 2976
          and meta["inputs_sha256"] == record["inputs"] == history["manifest_sha256"] == summary["input_sha256"]
          and record["summary"] == PINS["results/obs29-page/summary.json"]
          and summary["observations_sha256"] == record["observations"] == history["observations_sha256"]
          == PINS["results/obs29-page/observations.jsonl"]
          and summary["predictions_sha256"] == record["predictions"]
          and calibration["scores_sha256"] == history["scored_sha256"] == PINS["calibrate29/page/scored.jsonl"]
          and summary["n"] == calibration["n"] == meta["unique_inputs"] == 432
          and calibration["no_line"] == 0, "Different preparation, OCR or confidence source")
    triples, pins = reader._inputs(archived/"inputs", lab/"results/obs29-page/observations.jsonl",
                                   lab/"calibrate29/page/scored.jsonl", meta["inputs_sha256"])
    check(pins == {k: history[k] for k in pins}, "Different model evidence during validation")
    lookup = {item["id"]: (item, observation, scores) for item, observation, scores in triples}
    links = [b for p in pages for b in p["bands"]]
    check(len(links) == len({b["crop_version"] for b in links}) == 768
          and {b["id"] for b in links} == lookup.keys()
          and len(lookup) == 432 and len({p["id"] for p in pages}) == len(pages)
          and all(len(p["bands"]) == 8 and p["error"] is None for p in pages), "Unexpected crop roster")
    return pages, lookup


def upright(archived, page):
    key = page["prepared_sha256"]
    raw = old.checked(archived/"copies"/(key+".png"), key)
    with Image.open(BytesIO(raw)) as image:
        check(image.mode == "L" and image.format == "PNG" and image.n_frames == 1
              and image.size == (page["copy"]["width"], page["copy"]["height"]),
              "Unexpected prepared image")
        return image.tobytes()


def transfer(lab, page, pixels, lookup):
    """The adapter receives only the original crop occurrences, copy and unannotated pixels."""
    result = dict(id=page["id"], lines=[], reports={}, rejected={})
    refused, lines = Counter(), []
    for band in page["bands"]:
        item, observation, scores = lookup[band["id"]]
        x, y, u, v = band["bounds"]
        check(x == 0 and u == item["width"] and v-y == item["height"], "Changed crop bounds")
        try:
            lines.append(lab.place(item, observation, scores, band["crop_version"], top=y, copy=page["copy"]))
        except reader.Rejected as exc:
            refused[str(exc)] += 1
    if refused:
        lab.discard()
        result["rejected"] = dict(refused)
    else:
        before = encode(lines)
        reports = lab.review(page["copy"], pixels, lines)
        check(encode(lines) == before and reports.keys() == {"disabled", "enabled"}, "Review changed the page")
        result.update(lines=lines, reports=reports)
    return result


def sources():
    here = Path(__file__)
    files = (here, here.with_name("reader_fields92_adapter.py"), here.with_name("reader_fields92_metrics.py"),
             here.with_name("reader_pilot_transport.py"),
             here.with_name("receipt_pages_text.py"), here.with_name("READER-FIELDS92.md"),
             Path(old.__file__), *(here.with_name(n) for n in old.PINS))
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in files}


def inspect(adapter):
    check(adapter.READER == READER and adapter.GATEWAY == GATEWAY
          and adapter.READER_SOURCES == "7d1da2c73fcfc64af66b40816e4fbe32bcf24349645f3db50dd6695688c0f2b7"
          and adapter.GATEWAY_SOURCES == "02bf47cb1a2bd9cf44855a731ec5dce3bb67bce98f69e767e70ca0175772e42c",
          "Unexpected adapter sources")
    return dict(reader=READER, gateway=GATEWAY, reader_sources=adapter.READER_SOURCES,
                gateway_sources=adapter.GATEWAY_SOURCES, template=sha256(encode(adapter.template())).hexdigest())


def collect(args, adapter):
    started = time.monotonic()
    code = sources()
    check(sha256(encode(code)).hexdigest() == args.source, "Changed audit sources")
    private(args.lab)
    private(args.out.parent)
    check(not os.path.lexists(args.out), "Use fresh output")
    baseline = inspect(adapter)
    pages, lookup = verify(args.lab, args.reader)
    rows = []
    with adapter.isolated(args.reader, args.gateway) as context:
        for page in pages:
            pixels = upright(args.lab/"reader31", page)
            rows.append(transfer(context, page, pixels, lookup))
    check(sources() == code and inspect(adapter) == baseline, "Changed implementation during review")
    raw = b"".join(map(encode, rows))
    receipt = dict(sources=code, archive=PINS, adapter=baseline, n=len(rows),
                   records=sha256(raw).hexdigest(), seconds=time.monotonic()-started)
    args.out.mkdir(mode=0o700)
    with (args.out/"records.jsonl").open("xb") as stream:
        stream.write(raw)
    with (args.out/"summary.json").open("xb") as stream:
        stream.write(encode(receipt))
    return sha256(encode(receipt)).hexdigest()


if __name__ == "__main__":
    os.umask(0o077)
    check(sys.flags.isolated and sys.dont_write_bytecode, "Run in isolated mode without bytecode")
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("reader", type=Path)
    cli.add_argument("--gateway", type=Path)
    cli.add_argument("--source")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.out is None:
        pages, lookup = verify(args.lab, args.reader)
        print(len(pages), len(lookup), sum(len(p["bands"]) for p in pages))
    else:
        check(args.gateway is not None and args.source, "Missing gateway or frozen sources")
        import reader_fields92_adapter as adapter
        print(collect(args, adapter))
