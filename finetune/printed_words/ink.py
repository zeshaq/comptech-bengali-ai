"""Original-frame observations for clean printed line crops, without page or language priors."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import re

import numpy as np
from PIL import Image

HEIGHT, WIDTH = 32, 256
CONTEXT = (64, 32)
KEYS = {"id", "img", "image_sha256", "width", "height"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_image(folder, info):
    """Deduplicated blind manifest, local flat PNGs only."""
    name = info["image_sha256"]
    require(set(info) == KEYS and re.fullmatch("[0-9a-f]{64}", name)
            and info["id"] == name and info["img"] == name + ".png", "Invalid image identity")
    path = folder / info["img"]
    require(not path.is_symlink() and path.is_file(), "Expected regular image")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == name, "Image bytes changed")
    with Image.open(BytesIO(raw)) as image:
        require(image.format == "PNG" and image.mode == "L" and min(image.size) >= 4
                and image.size == (info["width"], info["height"]) and image.width <= 2048
                and image.height <= 256, "Expected a bounded monochrome line")
        return np.asarray(image)


def manifest(folder, expected):
    path = folder / "manifest.jsonl"
    require(not folder.is_symlink() and not path.is_symlink() and digest(path) == expected,
            "Changed input manifest")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(rows and len({r["id"] for r in rows}) == len(rows)
            and {"manifest.jsonl", *(r["img"] for r in rows)} == {p.name for p in folder.iterdir()},
            "Repeated or unexpected input")
    return rows


def runs(columns):
    """Maximal nonempty half-open intervals in a one-dimensional boolean array."""
    edges = np.flatnonzero(np.diff(columns.astype(np.int8), prepend=0, append=0))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


@dataclass
class Line:
    pixels: np.ndarray
    ink: np.ndarray
    gaps: list
    extent: tuple

    @classmethod
    def observe(cls, pixels):
        require(pixels.dtype == np.uint8 and pixels.ndim == 2 and pixels.size, "Expected grayscale")
        dark, paper = int(pixels.min()), int(pixels.max())
        threshold = min(155, paper - 60, int((paper + dark) / 2))
        ink = pixels <= threshold
        if not ink.any():
            return cls(pixels, ink, [], ())
        cols, rows = runs(ink.any(axis=0)), runs(ink.any(axis=1))
        gaps = [(a[1], b[0]) for a, b in zip(cols, cols[1:])]
        return cls(pixels, ink, gaps, (cols[0][0], rows[0][0], cols[-1][1], rows[-1][1]))

    def contexts(self):
        """Each possible cut has a two-line-height view and a normalized gap width."""
        if not self.gaps:
            return
        _, y, _, end = self.extent
        h = end - y
        mask = Image.fromarray(self.ink[y:end].astype(np.uint8) * 255)
        for left, right in self.gaps:
            mid = (left + right) // 2
            local = mask.crop((mid - h, 0, mid + h, h))
            yield np.asarray(local.resize(CONTEXT, Image.Resampling.BILINEAR)), (right - left) / h

    def regions(self, cuts):
        """Retain complete original ink between decisions. Never synthesize an equal-width box."""
        require(len(cuts) == len(self.gaps), "Missing or extra cut decisions")
        if not self.extent:
            return []
        lo, _, end, _ = self.extent
        boundaries = [(a, b) for (a, b), cut in zip(self.gaps, cuts) if cut]
        boxes = []
        for hi, next_lo in boundaries + [(end, end)]:
            yy = np.flatnonzero(self.ink[:, lo:hi].any(axis=1))
            require(len(yy), "Empty word region")
            boxes.append([lo, int(yy[0]), hi, int(yy[-1]) + 1])
            lo = next_lo
        return boxes

    def targets(self, words):
        """Supervise whitespace decisions using training labels only."""
        require(bool(words) == bool(self.extent), "Blank controls and observed ink disagree")
        if not words:
            return []
        boxes = [w["box"] for w in words]
        require(all(0 <= a < b <= self.pixels.shape[1] and 0 <= c < d <= self.pixels.shape[0]
                    and self.ink[c:d, a:b].any() for a, c, b, d in boxes), "Invisible reference word")
        require(all(a[2] < b[0] for a, b in zip(boxes, boxes[1:])), "Word boxes overlap")
        between = [(a[2] + b[0]) / 2 for a, b in zip(boxes, boxes[1:])]
        flags = [any(left <= x < right for x in between) for left, right in self.gaps]
        require(sum(flags) == len(words) - 1, "Missing whitespace boundary")
        for (x, y, u, v), (a, b, c, d) in zip(self.regions(flags), boxes, strict=True):
            require(a <= x < u <= c and b <= y < v <= d, "Unowned ink in training field")
        return flags

    def word(self, box):
        x, y, u, v = box
        crop = self.pixels[y:v, x:u].astype(np.float32)
        paper = float(self.pixels.max())
        strength = np.clip((paper - crop) * (255 / max(1., paper - crop.min())), 0, 255)
        strength = np.clip((strength - 32) * (255 / 223), 0, 255).astype(np.uint8)
        w = min(WIDTH - 8, max(16, round((u - x) * (HEIGHT - 4) / (v - y))))
        pixels = Image.fromarray(strength).resize((w, HEIGHT - 4), Image.Resampling.BILINEAR)
        result = np.zeros((HEIGHT, WIDTH), np.uint8)
        result[2:-2, 4:4 + w] = np.asarray(pixels)
        return result, (w + 8 + 3) // 4
