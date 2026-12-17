"""Blind alternatives to the printed line mask and gap view. No model or text priors."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math

import numpy as np
from PIL import Image

from ink import CONTEXT, KEYS, Line, require, runs

MODES = ("original", "mask", "gap", "both")


def supported(mask):
    """Keep ink with at least two other foreground pixels in its 3 by 3 neighbourhood."""
    h, w = mask.shape
    padded = np.pad(mask.astype(np.uint8), 1)
    count = sum(padded[i:i+h, j:j+w] for i in range(3) for j in range(3))
    return mask & (count >= 3)


def coherent(mask):
    """Require strokes with area and support on both axes. A single rule is insufficient."""
    if mask.sum() < 18:
        return False
    h, w = mask.shape
    rows, cols = mask.sum(axis=1), mask.sum(axis=0)
    if (rows >= 2).sum() < 5 or (cols >= 3).sum() < 4 or cols.max() < 5:
        return False
    # A printed frame alone has no ink away from the long straight rails.
    if not (mask & (5 * rows[:, None] < 4 * w) & (3 * cols[None, :] < 2 * h)).any():
        return False
    solid = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    return bool(solid.any())


def adaptive_mask(line):
    pixels = line.pixels
    dark, paper = int(pixels.min()), int(pixels.max())
    empty = np.zeros_like(line.ink)
    if paper - dark < 14:
        return empty
    # A first difference is less sensitive to smoothly varying illumination than
    # the global range. Subsample neither the text nor the background.
    gray = pixels.astype(np.int16)
    changes = np.abs(np.diff(gray, axis=1)).ravel()
    noise = int(np.partition(changes, changes.size // 2)[changes.size // 2])
    floor = max(10, 4 * noise + 2)
    if paper - dark < floor:
        return empty
    # Retain the training mask on dark, high-contrast print. Isolated marks or
    # thin rectangles alone cannot activate this path.
    if dark <= 110 and paper - dark >= max(100, 2 * floor) and coherent(line.ink):
        return line.ink

    # Estimate the paper in each column and row. The darker estimate subtracts
    # folds and near-full-span rules without brightening them into text.
    h, w = pixels.shape
    col = np.partition(pixels, 9*h//10, axis=0)[9*h//10]
    row = np.partition(pixels, 9*w//10, axis=1)[:, 9*w//10]
    residual = np.minimum(col[None, :], row[:, None]) - gray
    signal = residual[supported(residual >= floor)]
    if len(signal) < 18:
        return empty
    k = 19 * len(signal) // 20
    peak = int(np.partition(signal, k)[k])
    mask = supported(residual >= max(floor, (peak + 1) // 2))
    return mask if coherent(mask) else empty


def view_widths(line):
    """Widths to present to the cut classifier. All candidate positions stay fixed."""
    widths = [b - a for a, b in line.gaps]
    if not widths:
        return widths
    x, y, end, bottom = line.extent
    h = bottom - y
    narrow = sorted(w for w in widths if 4*w < h)
    typical = narrow[len(narrow)//2] if narrow else 0
    compact = 3 * max(widths) <= h
    result = list(widths)
    for i, (a, b) in enumerate(line.gaps):
        w = b - a
        if w < 2 or 10*w >= 3*h or min(a-x, end-b) < h:
            continue
        left = line.gaps[i-1][1] if i else x
        right = line.gaps[i+1][0] if i+1 < len(widths) else end
        short, long = sorted((a-left, right-b))
        # Long uninterrupted spans often occur under Bengali headstrokes.
        linked = short >= h and 4*long >= 5*h and 12*w >= h
        mixed = compact and 4*long >= 5*h and 4*short >= h and 8*w >= h
        # In separated lettering require a prominent local space. Do not
        # enlarge a row of regular inter-character gaps or an attached stop.
        prominent = (compact and end-x >= 8*h and 5*w >= h and 5*w >= 8*typical
                     and 4*short >= h and (not i or a-left >= h or 5*widths[i-1] < 4*w)
                     and (i+1 == len(widths) or right-b >= h or 5*widths[i+1] < 4*w))
        if not (linked or mixed or prominent):
            continue
        if not all(5*line.ink[y:bottom, lo:hi].any(axis=1).sum() >= 2*h
                   for lo, hi in ((left, a), (b, right))):
            continue
        result[i] = (h + 2) // 3
    return result


@dataclass
class AdaptiveLine(Line):
    adapt_gap: bool

    @classmethod
    def observe(cls, pixels, mode="both"):
        require(mode in MODES, "Unknown boundary mode")
        require(pixels.ndim == 2 and min(pixels.shape) >= 4, "Expected line image")
        base = Line.observe(pixels)
        if mode == "original":
            return base
        mask = adaptive_mask(base) if mode in ("mask", "both") else base.ink
        cols = runs(mask.any(axis=0))
        rows = runs(mask.any(axis=1))
        extent = (cols[0][0], rows[0][0], cols[-1][1], rows[-1][1]) if cols else ()
        gaps = [(a[1], b[0]) for a, b in zip(cols, cols[1:])]
        return cls(pixels, mask, gaps, extent, mode in ("gap", "both"))

    def contexts(self):
        if not self.adapt_gap or not self.gaps:
            yield from super().contexts()
            return
        _, y, _, bottom = self.extent
        h = bottom - y
        mask = Image.fromarray(self.ink[y:bottom].astype(np.uint8) * 255)
        for (left, right), width in zip(self.gaps, view_widths(self), strict=True):
            if width == right - left:
                mid = (left + right) // 2
                view = mask.crop((mid-h, 0, mid+h, h))
            else:
                # Move the two real flanks apart on the virtual classifier
                # canvas only. Never put invented pixels in the CTC crop.
                split = h - width // 2
                view = Image.new("L", (2*h, h))
                view.paste(mask.crop((left-split, 0, left, h)))
                view.paste(mask.crop((right, 0, right+2*h-split-width, h)), (split+width, 0))
            yield np.asarray(view.resize(CONTEXT, Image.Resampling.BILINEAR)), width / h


def measured(raw, item, obs, mode="both"):
    """Recompute original-frame regions on the scoring CPU. No logits or OCR are inferred."""
    require(set(item) == KEYS and item["id"] == item["image_sha256"] == sha256(raw).hexdigest()
            and item["img"] == item["id"] + ".png"
            and type(item["width"]) is type(item["height"]) is int
            and 4 <= item["width"] <= 2048 and 4 <= item["height"] <= 256,
            "Invalid image identity")
    require(set(obs) == KEYS | {"extent", "contrast", "gaps", "words"}
            and all(type(v) is type(obs[k]) and obs[k] == v for k, v in item.items()), "Changed observation")
    with Image.open(BytesIO(raw)) as image:
        require(image.format == "PNG" and image.mode == "L" and image.n_frames == 1
                and image.size == (item["width"], item["height"]), "Changed image geometry")
        pixels = np.asarray(image)
    line = AdaptiveLine.observe(pixels, mode)
    require(type(obs["contrast"]) is int and obs["contrast"] == int(pixels.max()) - int(pixels.min())
            and obs["extent"] == list(line.extent) and all(type(v) is int for v in obs["extent"]),
            "Changed extent or contrast")
    gaps, words = obs["gaps"], obs["words"]
    require(type(gaps) is type(words) is list and len(gaps) == len(line.gaps), "Changed gap count")
    for gap, (a, b) in zip(gaps, line.gaps, strict=True):
        require(type(gap) is list and len(gap) == 3 and type(gap[0]) is type(gap[1]) is int
                and gap[:2] == [a, b] and type(gap[2]) in (int, float) and math.isfinite(gap[2]),
                "Changed gap observation")
    expected = line.regions([score >= 0 for _, _, score in gaps])
    require(len(expected) == len(words), "Changed word count")
    for box, word in zip(expected, words, strict=True):
        require(type(word) is dict and set(word) == {"text", "box", "score"}
                and word["box"] == box and all(type(v) is int for v in word["box"])
                and type(word["text"]) is str and type(word["score"]) in (int, float) and 0 <= word["score"] <= 1,
                "Changed region or malformed reading")
