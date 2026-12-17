"""Study 76. Workstation-only Bongabdo features, with no transcription or writer parsing.

pages(source, gray=False) yields (trial index, BGR) for local crop work.
gray=True yields the unrotated grayscale plane used by hand_fit74.features.
verify(out, pin) returns (cues, manifest) in that same order, without reopening scans.
stage(source, out, replay=pin) additionally rebuilds every byte from the corpus.

All original and derived data must stay private on this workstation. No
model, network, training, segmentation or source annotation is used as input
to feature extraction. Verify the released non-image assets by hash only.
"""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import PIL

if __package__:
    from . import hand_fit74 as fit
else:
    import hand_fit74 as fit


base = fit.base
check, digest, packed, read = base.check, base.digest, base.packed, base.read
VERSION = "bong-inputs76-v1"
SOURCE = Path.home() / "Desktop/bangla-docs-for-ocr/datasets/Bongabdo"
COUNT = 111
TRIAL = "fc11ea67a488902011dcf39535525cba41c337b2f7ed1b1250febb140b4b6eeb"
CORPUS = "7cc4a4ecc4220fd37aa088857676e0b2293f6b21828cbf85facf2e294b76d912"
ORDER = "eea97598df9468e030913e2d8b328b3aaa7b721871993221d0582f76ba447a3b"
FEATURES = "b6ae8be2b6754666f5d24ae0112b8f843962069871c09616d643cced92b1cf9a"
LICENSE = ("Bongabdo, Ayanabha Ghosh, 2023. https://archive.ics.uci.edu/dataset/894/bongabdo "
           "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/")
CHANGES = "Full scans converted to grayscale, downsampled darkness and local contrast. Anonymous trial indices."


def _runtime():
    read(base.ROOT/"scan-service/eval/bongabdo.py", TRIAL)
    read(Path(fit.__file__), FEATURES)
    read(Path(base.__file__), fit.BASE)
    read(Path(base.integrity.__file__), base.INTEGRITY)
    check(fit.STACK == dict(python=sys.version.split()[0], pillow=PIL.__version__,
                            numpy=np.__version__, cv2=cv2.__version__), "Wrong local image stack")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


def _sources(source):
    """Mirror bongabdo.pages through its CORPUS check and omit the reference-reading part.

    The frozen release links 111 distinct metadata keys to all 111 image
    stems. Its sorted keys therefore have exactly the sorted *stem* order
    below. Sorting complete filenames can differ for prefix-related stems.
    ORDER pins the compact JSON list of image hashes in that order.
    """
    root = Path(source)
    check(root.absolute() == SOURCE, "Unexpected corpus path")
    images, annotations = root/"Images", root/"Annotations"
    for folder in (root, images, annotations):
        base.local(folder)
        check(folder.is_dir(), "Expected local source directory")
    scans = sorted(images.glob("*.jpg"), key=lambda p: p.stem)
    labels = sorted(annotations.glob("*.txt"), key=lambda p: p.stem)
    check(len(scans) == len(labels) == COUNT and [p.stem for p in scans] == [p.stem for p in labels],
          "Unexpected page inventory")
    paths = [root/"Bongabdo_Metadata.csv", *scans, *labels]
    hashes = {p.name: digest(read(p)) for p in paths}
    # The old benchmark uses json.dumps defaults here, including whitespace.
    check(digest(json.dumps(hashes, sort_keys=True).encode()) == CORPUS, "Corpus hash mismatch")
    pins = [hashes[p.name] for p in scans]
    check(len(set(pins)) == COUNT and digest(packed(pins)) == ORDER, "Changed scan order")
    return list(zip(scans, pins, strict=True))


def pages(source, *, gray=False):
    """Check the full corpus before yielding any array. Return only opaque indices and pixels."""
    check(type(gray) is bool, "Expected a Boolean image mode")
    _runtime()
    try:
        for i, (path, pin) in enumerate(_sources(source)):
            raw = read(path, pin)
            # The old trial decodes IMREAD_COLOR. Also require equality to
            # the unrotated raster even when EXIF orientation is undefined.
            bgr = fit._scan(raw, {"orientation_zero": 0})
            original = cv2.imdecode(np.frombuffer(raw, np.uint8),
                                    cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            check(np.array_equal(bgr, original), "Orientation affected pixels")
            del original, raw
            yield i, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if gray else bgr
    except (OSError, cv2.error):
        raise ValueError("Failed private source or scan check") from None


def _npy(cues):
    buf = BytesIO()
    np.lib.format.write_array(buf, cues, version=(1,0), allow_pickle=False)
    return buf.getvalue()


def _manifest(records):
    check(len(records) == COUNT and all(
        type(row) is dict and row.keys() == {"index", "width", "height"}
        and all(type(v) is int for v in row.values()) and row["index"] == i
        and min(row["width"], row["height"]) > 0 for i, row in enumerate(records)),
        "Bad trial index or dimensions")
    return b"".join(packed(row)+b"\n" for row in records)


def _summary(data):
    return packed(dict(version=VERSION, runtime=fit.STACK, pages=COUNT, shape=[COUNT, *fit.SHAPE[1:]],
                       corpus_sha256=CORPUS, scan_order_sha256=ORDER, trial_script_sha256=TRIAL,
                       feature_script_sha256=FEATURES, base_sha256=fit.BASE, integrity_sha256=base.INTEGRITY,
                       script_sha256=digest(read(Path(__file__).resolve())), attribution=LICENSE, changes=CHANGES,
                       files={k: digest(v) for k,v in data.items()}))+b"\n"


def _build(source):
    records = []
    cues = np.empty((COUNT, *fit.SHAPE[1:]), dtype=np.uint8)
    for i, gray in pages(source, gray=True):
        height, width = gray.shape
        records.append(dict(index=i, width=width, height=height))
        cues[i] = fit.features(gray)
    manifest = _manifest(records)
    data = {"cues.npy": _npy(cues), "manifest.jsonl": manifest}
    data["summary.json"] = _summary(data)
    return data


def verify(out, pin):
    """Require a trusted summary and canonical bytes for the two anonymous files."""
    _runtime()
    root = Path(out)
    base.private(root)
    names = ("cues.npy", "manifest.jsonl")
    check({p.name for p in root.iterdir()} == {*names, "summary.json"}, "Changed stage inventory")
    check(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "Expected trusted SHA-256")
    summary = read(root/"summary.json", pin, restricted=True)
    data = {name: read(root/name, restricted=True) for name in names}
    check(summary == _summary(data), "Changed stage provenance or contents")
    records = list(map(json.loads, data["manifest.jsonl"].splitlines()))
    check(_manifest(records) == data["manifest.jsonl"], "Noncanonical dimensions or order")
    cues = np.load(BytesIO(data["cues.npy"]), allow_pickle=False)
    check(isinstance(cues, np.ndarray) and cues.shape == (COUNT, *fit.SHAPE[1:])
          and cues.dtype == np.uint8 and cues.flags.c_contiguous
          and _npy(cues) == data["cues.npy"], "Invalid or noncanonical feature array")
    return cues, records


def stage(source, out, *, replay=None):
    """Write to a new private directory or independently reproduce all bytes in memory."""
    root = Path(out)
    base.private(root.parent)
    base.local(root)
    check(not root.absolute().is_relative_to(SOURCE), "Keep stages separate from originals")
    if replay is not None:
        verify(root, replay)
        files = _build(source)
        check(all(raw == read(root/name, restricted=True) for name, raw in files.items()),
              "Source reconstruction differs")
        return replay
    check(not root.exists(), "Need a fresh destination")
    files = _build(source)
    pin = digest(files["summary.json"])
    with TemporaryDirectory(dir=root.parent) as temp:
        folder = Path(temp)/"stage"
        folder.mkdir(mode=0o700)
        for name, raw in files.items():
            with (folder/name).open("xb") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(raw)
        verify(folder, pin)
        check(not os.path.lexists(root), "Destination appeared during staging")
        folder.rename(root)
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify", dest="replay", metavar="SUMMARY_SHA256")
    try:
        print(stage(**vars(cli.parse_args())))
    except (OSError, KeyError, ValueError, cv2.error):
        raise SystemExit("Private input, inventory or replay check failed") from None
