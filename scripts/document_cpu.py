"""CPU preparation for the locked Real 118 grayscale PNG manifest only."""
import hashlib
import json
from pathlib import Path
import struct
import zlib

MANIFEST = "f4c5d3137977ffd5dbfbc5ac4ea944f9672746f2a5dbbf4764935b4b903a2319"
THRESHOLD = bytes(int(x < 160) for x in range(256))


def paeth(a, b, c):
    da, db, dc = abs(b-c), abs(a-c), abs(a+b-2*c)
    if da <= db and da <= dc:
        return a
    return b if db <= dc else c


def unfilter(method, raw, up):
    if method == 0:
        return raw
    if method not in range(1, 5):
        raise ValueError("PNG filter")
    row = bytearray(len(raw))
    left = corner = 0
    for i, (value, above) in enumerate(zip(raw, up, strict=True)):
        if method == 1:
            pred = left
        elif method == 2:
            pred = above
        elif method == 3:
            pred = (left + above) // 2
        else:
            pred = paeth(left, above, corner)
        left = row[i] = (value + pred) & 255
        corner = above
    return bytes(row)


def decode(data, w, h):
    if (data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR"
            or data[16:29] != struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)):
        raise ValueError("Unexpected image format")
    pos, compressed = 8, bytearray()
    while pos < len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        if kind == b"IDAT":
            compressed.extend(data[pos+8:pos+8+size])
        pos += 12 + size
    raw = zlib.decompress(compressed)
    if len(raw) != (w+1)*h:
        raise ValueError("Unexpected image size")
    previous = bytes(w)
    for offset in range(0, len(raw), w+1):
        previous = unfilter(raw[offset], raw[offset+1:offset+w+1], previous)
        yield previous


def manifest(root):
    data = (root / "manifest.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST:
        raise ValueError("Wrong development manifest")
    return list(map(json.loads, data.splitlines()))


def prepare(root, item):
    data = (root / item["img"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != item["image_sha256"]:
        raise ValueError("Input mismatch")
    result = hashlib.sha256()
    for row in decode(data, item["width"], item["height"]):
        ink = row.translate(THRESHOLD)
        result.update(ink)
        result.update(struct.pack(">I", sum(ink)))
    return result.digest()
