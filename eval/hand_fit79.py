"""Workstation-only reconstruction of the detector's original fit subset.

stage(data, train, lines47, fit74, out) creates an anonymous private stage.
stage(..., replay=pin) requires full reproduction from the approved sources.
verify(root, pin) checks a sealed stage alone and returns (cues, records).
gray(root, record) reads one original-resolution, lossless grayscale page.
geometry(record) returns just the four keys consumed by hand_measure74.
links[j] is [bucket, slot] for original ordinal j+1 or None if absent.

No annotation, image or line crop outside the selected ranks is an input.
Check both whole historical byte streams, then interpret only eligible rows.
"""
import argparse
from collections import Counter
from hashlib import file_digest
from io import BytesIO
import json
import os
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
import zlib

import cv2
import numpy as np
import PIL

if __package__:
    from . import hand_fit74 as old
else:
    import hand_fit74 as old


base, check, read, packed, digest = old.base, old.check, old.read, old.packed, old.digest
VERSION = "hand-fit79-v1"
SCRIPT74 = "b6ae8be2b6754666f5d24ae0112b8f843962069871c09616d643cced92b1cf9a"
SUMMARY74 = "e43ee98c1f09b8e190f5a718b08563cccc72ed8e90dd047532b536860a7e6c73"
FILES74 = {"cues.npy":"662d1996ed6b7a12780607e8dffcd41f6c33a151ba9ba3b6de33966c34a0e890",
           "geometry.jsonl":"24de5c090fcad44881f9af2d10d216df5c0dc3a58372a6c21dbe5296fc4786e1"}
ALLOW = "e181bc06561008635462d10c949bd3a68e6ae71caac75c392fff1088de4a7072"
ROSTER = "6bc7cc4644c3027a4d1c167c27762cb99ec9224601ff455e8ec54aed2998eccd"
SLOTS = "cc48716e36192c9f2e60a3737d3f7747dae681ee5f8911826f7a101827e11fe6"
SOURCE = "cf962c7b7d0929d133d6d214332ed0ad5645a68c1296ed73f36541c963efe123"
GEOMETRY = "216bb341a0d737abbeb43c31f5a5cb139a7f72d751d53b732187815285b3e4a6"
CUES = "0770275615a3650c32f087be91b68ee45527613b4c3dda918d37c9f1102584af"
CHANGES = "Detector fit subset, unrotated grayscale PNGs, image cues, integer line boxes and ordinal slot links"
GROUPS = range(41,127)
TOTALS = {"inner":(80,1410,1405), "train":(334,6046,6019)}
N = 414
STRIDE = 2*768*128
FIELDS = {"width", "height", "folder_group", "boxes"}
RANK = re.compile(rb'"folder_group":(0|[1-9][0-9]*)(?=,|})')


def _code():
    read(Path(old.__file__), SCRIPT74)
    read(Path(base.__file__), old.BASE)
    read(Path(base.integrity.__file__), base.INTEGRITY)
    return digest(read(Path(__file__)))


def _links(raw, index, pages):
    """Map only selected image digests to numeric slots, without decoding the reference suffix."""
    want = {pin: bucket for _, members in pages.values() for pin,bucket in members.values()}
    slots = {}
    for i,(line, location) in enumerate(zip(raw.splitlines(), index.splitlines(), strict=True)):
        header, sep, _ = line.partition(b', "ref": ')
        matches = re.findall(rb'"image_sha256": "([0-9a-f]{64})"',header)
        check(sep and len(matches) == 1, "Unexpected training header")
        pin = matches[0].decode("ascii")
        if pin not in want:
            continue
        item = json.loads(location)
        check(type(item) is dict and set(item) == {"index","split","strict","bucket","slot"}
              and item["index"] == i and item["split"] == "fit" and item["strict"] is False
              and type(item["index"]) is type(item["bucket"]) is type(item["slot"]) is int
              and want[pin] == item["bucket"] and 0 <= item["slot"] < old.BUCKETS[want[pin]]
              and pin not in slots, "Invalid selected training slot")
        slots[pin] = item["slot"]
    check(slots.keys() == want.keys() and len(set((w,slots[p]) for p,w in want.items())) == len(want),
          "Repeated or unavailable slot")
    return slots


def _approved(train, lines47):
    # This pinned helper validates the metadata-only split and archived manifests.
    selected = {name:v for name,v in old._approved(train,lines47).items() if v[0] in GROUPS}
    check(len(selected) == N and digest(packed(sorted(selected))) == ALLOW
          and {v[0] for v in selected.values()} == set(GROUPS), "Changed detector fit subset")
    meta = json.loads(read(lines47/"summary.json",base.SUMMARY47,restricted=True))
    slots = _links(read(train/"manifest.jsonl",meta["training_sha256"],restricted=True),
                   read(lines47/"index.jsonl",meta["index_sha256"],restricted=True), selected)
    roster = [[group, [[j,p,b,slots[p]] for j,(p,b) in sorted(members.items())]]
              for _,(group,members) in sorted(selected.items())]
    check(digest(packed(roster)) == ROSTER, "Changed selected training links")
    return selected, slots


def _sources(data, pages):
    """Check the subset identity again before probing any exact source path."""
    check(len(pages) == N and digest(packed(sorted(pages))) == ALLOW
          and all(v[0] in GROUPS for v in pages.values()), "Outside approved subset")
    base.local(data)
    items = []
    for name in sorted(pages):
        folder = data/name.partition("_")[0]
        options = [folder/(name+s) for s in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG")]
        for p in options:
            base.local(p)
        scans = [p for p in options if p.is_file()]
        check(len(scans) == 1, "Missing or ambiguous scan")
        files = scans[0], folder/"Lines"/(name+".txt")
        items.append((name, files, [digest(read(p)) for p in files]))
    check(digest(packed([x[2] for x in items])) == SOURCE, "Changed scan or annotation")
    return items


def _header(rows):
    buf = BytesIO()
    np.lib.format.write_array_header_1_0(buf, dict(descr="|u1", fortran_order=False, shape=(rows,2,768,128)))
    return buf.getvalue()


def _filter(ledger):
    """Only the literal group field is consulted before the inclusion decision."""
    lines = ledger.splitlines(keepends=True)
    check(len(lines) == old.SHAPE[0], "Changed historical row count")
    keep = {}
    for i, raw in enumerate(lines):
        ranks = RANK.findall(raw)
        check(len(ranks) == 1, "Missing or duplicate group")
        rank = int(ranks[0])
        if rank not in GROUPS:
            continue
        record = json.loads(raw)
        check(set(record) == FIELDS and record["folder_group"] == rank and packed(record)+b"\n" == raw,
              "Changed selected geometry")
        keep[i] = raw
    check(len(keep) == N and digest(b"".join(keep.values())) == GEOMETRY, "Wrong selected ledger")
    return keep


def _subset(root):
    """Hash the entire old NPY as opaque bytes. Seek only to selected raw feature rows."""
    base.private(root)
    meta = json.loads(read(root/"summary.json",SUMMARY74,restricted=True))
    check(meta["files"] == FILES74 and meta["script_sha256"] == SCRIPT74, "Wrong archived stage")
    keep = _filter(read(root/"geometry.jsonl",FILES74["geometry.jsonl"],restricted=True))
    path = root/"cues.npy"
    base.local(path)
    base.owner(path)
    check(path.is_file() and path.stat().st_nlink == 1, "Indirect feature file")
    header = _header(old.SHAPE[0])
    rows = {}
    with path.open("rb") as f:
        check(file_digest(f, "sha256").hexdigest() == FILES74["cues.npy"], "Historical cue hash changed")
        f.seek(0)
        check(f.read(len(header)) == header, "Wrong historical header")
        for i, ledger_row in keep.items():
            f.seek(len(header)+STRIDE*i)
            cue = f.read(STRIDE)
            check(len(cue) == STRIDE, "Short cue row")
            rows[digest(cue)] = cue, ledger_row
    check(len(rows) == N and list(rows) == sorted(rows), "Repeated or reordered selected cues")
    payload = _header(N) + b"".join(x[0] for x in rows.values())
    check(digest(payload) == CUES, "Selected cue digest changed")
    return rows, payload


def geometry(record):
    return {k:record[k] for k in FIELDS}


def _inventory(records):
    totals = {k:Counter() for k in TOTALS}
    seen, images, ranks, slots = set(), set(), set(), []
    for record in records:
        check(type(record) is dict and set(record) == FIELDS | {"links","image_sha256"}, "Wrong private ledger")
        w, h, boxes = record["width"], record["height"], record["boxes"]
        old._valid(boxes, w, h)
        group, links, pin = record["folder_group"], record["links"], record["image_sha256"]
        check(type(group) is int and group in GROUPS and type(links) is list and len(links) == len(boxes)
              and type(pin) is str and re.fullmatch("[0-9a-f]{64}",pin) and pin not in images,
              "Wrong group, missing ordinal or repeated page")
        images.add(pin)
        ranks.add(group)
        local = []
        for j,(rect, link) in enumerate(zip(boxes, links, strict=True),1):
            if link is None:
                continue
            a,b,u,v = rect
            span = max(1,round((u-a)*48/(v-b))) + 16
            width = next((k for k in old.BUCKETS if k >= span), None)
            check(type(link) is list and len(link) == 2 and all(type(i) is int for i in link)
                  and link[0] == width and 0 <= link[1] < old.BUCKETS[width]
                  and tuple(link) not in seen, "Invalid or repeated line slot")
            seen.add(tuple(link))
            local.append([j,*link])
        check(local, "Page has no linked ordinal")
        slots.append([group,local])
        counts = totals["inner" if group < 61 else "train"]
        last = local[-1][0]
        counts.update(pages=1, boxes=len(boxes), linked=len(local), fully_linked=int(len(local)==len(boxes)),
                      interior=last-len(local), trailing=len(boxes)-last)
    check(len(records) == N and ranks == set(GROUPS) and digest(packed(sorted(slots))) == SLOTS,
          "Changed slot set or ranks")
    check(digest(b"".join(packed(geometry(r))+b"\n" for r in records)) == GEOMETRY, "Geometry drift")
    for key,c in totals.items():
        check((c["pages"],c["boxes"],c["linked"]) == TOTALS[key], "Unexpected split totals")
    return totals


def _png(raw, w, h):
    """Accept only single-plane 8-bit PNG, without ancillary or trailing data."""
    check(raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[8:29] == struct.pack(">I4sIIBBBBB",13,b"IHDR",w,h,8,0,0,0,0),
          "Expected original-size grayscale PNG")
    data = memoryview(raw)
    at, chunks = 8, 0
    while at + 12 <= len(data):
        n, kind = struct.unpack_from(">I4s", data, at)
        end = at+8+n
        check(end+4 <= len(data) and zlib.crc32(data[at+4:end]) == struct.unpack_from(">I",data,end)[0],
              "Broken PNG chunk")
        if kind == b"IEND":
            check(n == 0 and chunks >= 2 and end+4 == len(data), "Incomplete or appended PNG")
            return
        check(kind == (b"IHDR" if chunks == 0 else b"IDAT"), "Unexpected PNG metadata")
        chunks += 1
        at = end+4
    raise ValueError("Missing PNG end")


def gray(root, record):
    """Decode a checked, anonymous page. Supply a record returned by verify()."""
    base.private(root)
    base.private(root/"pages")
    pin = record["image_sha256"]
    check(type(pin) is str and re.fullmatch("[0-9a-f]{64}",pin), "Wrong grayscale digest")
    raw = read(root/"pages"/(pin+".png"), pin, restricted=True)
    _png(raw, record["width"],record["height"])
    img = cv2.imdecode(np.frombuffer(raw,np.uint8), cv2.IMREAD_UNCHANGED)
    check(img is not None and img.dtype == np.uint8 and img.shape == (record["height"],record["width"]),
          "Unreadable grayscale page")
    return img


def _receipt(records, stream, source_counts):
    counts = _inventory(records)
    check(set(source_counts) == {"orientation_zero","normalized_overrun"}
          and all(type(v) is int and v >= 0 for v in source_counts.values()), "Invalid source controls")
    return packed(dict(version=VERSION, runtime=old.STACK, attribution=base.LICENSE, changes=CHANGES,
                       script_sha256=_code(), script74_sha256=SCRIPT74, summary74_sha256=SUMMARY74,
                       summary47_sha256=base.SUMMARY47, allowlist_sha256=ALLOW, roster_sha256=ROSTER,
                       slots_sha256=SLOTS, source_sha256=SOURCE, geometry74_subset_sha256=GEOMETRY,
                       files={"geometry.jsonl":digest(stream),"cues.npy":CUES},
                       pages_sha256=digest(packed([r["image_sha256"] for r in records])),
                       source_counts=source_counts, counts=counts))+b"\n"


def verify(root, pin):
    """Stage-only check. For exact JPEG, pixel, link and feature replay use stage(..., replay=pin)."""
    check(type(pin) is str and re.fullmatch("[0-9a-f]{64}",pin), "Expected a trusted SHA-256")
    base.private(root)
    base.private(root/"pages")
    check({p.name for p in root.iterdir()} == {"summary.json","geometry.jsonl","cues.npy","pages"},
          "Unexpected stage inventory")
    raw = read(root/"summary.json", pin, restricted=True)
    doc = json.loads(raw)
    ledger = read(root/"geometry.jsonl", doc["files"]["geometry.jsonl"], restricted=True)
    records = [json.loads(line) for line in ledger.splitlines()]
    check(ledger == b"".join(packed(r)+b"\n" for r in records)
          and raw == _receipt(records,ledger,doc["source_counts"]), "Changed stage identity")
    data = read(root/"cues.npy", CUES, restricted=True)
    header = _header(N)
    check(len(data) == len(header)+N*STRIDE and data.startswith(header), "Bad cue layout")
    cues = np.frombuffer(data,dtype=np.uint8,offset=len(header)).reshape(N,2,768,128).copy()
    keys = [digest(row) for row in cues]
    check(keys == sorted(set(keys)), "Repeated or unordered cues")
    check({p.name for p in (root/"pages").iterdir()} == {r["image_sha256"]+".png" for r in records},
          "Incomplete or unexpected pages")
    for row in records:
        h = row["image_sha256"]
        _png(read(root/"pages"/(h+".png"),h,restricted=True), row["width"], row["height"])
    return cues, records


def _put(path, raw, replay):
    if replay:
        check(read(path, restricted=True) == raw, "Reproduction mismatch")
    else:
        with path.open("xb") as f:
            os.fchmod(f.fileno(),0o600)
            f.write(raw)


def _build(data, train, lines47, fit74, root, replay):
    pages, slots = _approved(train,lines47)
    known, cues = _subset(fit74)
    rows, counts = {}, Counter()
    for name, files, pins in _sources(data,pages):
        group, members = pages[name]
        bgr = old._scan(read(files[0],pins[0]), counts)
        h,w = bgr.shape[:2]
        boxes = old._boxes(read(files[1],pins[1]),w,h,counts)
        old._replay(name,train,bgr,boxes,members,counts)
        mono = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        cue = old.features(mono).tobytes()
        key = digest(cue)
        row = dict(width=w,height=h,folder_group=group,boxes=boxes)
        check(key in known and key not in rows and (cue,packed(row)+b"\n") == known[key],
              "Historical feature or geometry mismatch")
        links = [None]*len(boxes)
        for j,(p,bucket) in members.items():
            links[j-1] = [bucket,slots[p]]
        ok, png = cv2.imencode(".png", mono)
        check(ok and np.array_equal(cv2.imdecode(png,cv2.IMREAD_UNCHANGED),mono), "Grayscale PNG drift")
        token = digest(png)
        _put(root/"pages"/(token+".png"),png.tobytes(),replay)
        rows[key] = dict(row, links=links, image_sha256=token)
    check(rows.keys() == known.keys() and counts["jpeg_replayed"] == sum(v[2] for v in TOTALS.values()),
          "Missing page or crop linkage")
    records = [rows[k] for k in sorted(rows)]
    ledger = b"".join(packed(r)+b"\n" for r in records)
    summary = _receipt(records,ledger,{k:counts[k] for k in ("orientation_zero","normalized_overrun")})
    for name, payload in (("cues.npy",cues),("geometry.jsonl",ledger),("summary.json",summary)):
        _put(root/name,payload,replay)
    return digest(summary)


def stage(data, train, lines47, fit74, out, *, replay=None):
    """Publish a new owner-only directory or require byte-identical full source replay."""
    _code()
    check(dict(python=sys.version.split()[0],pillow=PIL.__version__,numpy=np.__version__,cv2=cv2.__version__)
          == old.STACK, "Use the fixed image environment")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    base.private(out.parent)
    base.local(out)
    check(not any(out.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(out.resolve())
                  for p in (data,train,lines47,fit74)), "Keep outputs separate")
    if replay is not None:
        verify(out,replay)
        check(_build(data, train, lines47, fit74, out, True) == replay, "Changed receipt")
        return replay
    check(not out.exists(), "Expected a fresh destination")
    with TemporaryDirectory(dir=out.parent) as temporary:
        root = Path(temporary)/"stage"
        root.mkdir(mode=0o700)
        (root/"pages").mkdir(mode=0o700)
        pin = _build(data, train, lines47, fit74, root, False)
        verify(root,pin)
        check(not out.exists() and not out.is_symlink(), "New destination appeared")
        root.rename(out)
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="mode", required=True)
    for mode in ("stage","verify","replay"):
        sub = commands.add_parser(mode)
        if mode != "verify":
            for name in ("data","train","lines47","fit74"):
                sub.add_argument(name, type=Path)
        sub.add_argument("out", type=Path)
        if mode != "stage":
            sub.add_argument("pin")
    args = cli.parse_args()
    try:
        if args.mode == "verify":
            verify(args.out,args.pin)
            print(args.pin)
        else:
            print(stage(args.data,args.train,args.lines47,args.fit74,args.out,replay=getattr(args,"pin",None)))
    except (OSError, ValueError, KeyError, TypeError, IndexError, cv2.error, struct.error):
        raise SystemExit("Training-only source, stage or integrity check failed") from None
