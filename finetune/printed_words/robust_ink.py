"""Blind mask and grayscale correction for one printed line.

Assume dark strokes on lighter paper and an identifiable text band. Input
pixels and coordinates remain authoritative. Only the per-word classifier
sees corrected intensities. Every candidate gap goes to Line.contexts
unchanged. Very small, widely detached or border-touching ink is ambiguous.
Do not apply the band selection to whole pages.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math

import numpy as np
from PIL import Image

from ink import KEYS, Line, require, runs


def _unframe(signal, floor):
    """Suppress a detached border only when both rails join both horizontal sides."""
    h, w = signal.shape
    mask = signal >= floor
    rails = runs(2 * mask.sum(axis=1) >= w)
    if len(rails) < 2:
        return False
    y, a = rails[0]
    b, v = rails[-1]
    if b - a < h / 4 or max(a - y, v - b) * 4 > v - y:
        return False
    joined = mask[y:v].all(axis=0)
    ends = np.flatnonzero(joined)
    if len(ends) < 2 or 2 * (ends[-1] - ends[0]) < w:
        return False
    # Do not cut through text touching the border.
    if np.any((mask[a] | mask[b - 1]) & ~joined):
        return False
    signal[y:a] = signal[b:v] = 0
    signal[y:v, joined] = 0
    return True


def _foreground(mask):
    """Locate the text band from its vertical support without imposing word breaks."""
    bands = runs(mask.any(axis=1))
    bodies = []
    for y, v in bands:
        if v - y < 6:
            continue
        part = mask[y:v]
        cols = part.sum(axis=0)
        if (cols >= 3).sum() < 4 or cols.max() < 5:
            continue
        # Outlying dots on long blank sheets can collectively span many rows.
        pairs = part[:, :-1] & part[:, 1:]
        if np.count_nonzero(pairs[1:] & pairs[:-1]) < 2:
            continue
        bodies.append((int(cols.sum()) * (v - y), y, v))
    if not bodies:
        return None
    _, top, bottom = max(bodies)
    # Preserve accents and detached dots near the main body of the line.
    limit = (bottom - top) / 4
    upper, lower = top, bottom
    for y, v in bands:
        gap = max(top - v, y - bottom)
        if gap <= 0 or gap > min(limit, v - y):
            continue
        support = mask[y:v].any(axis=0)
        if support.sum() * 3 > mask.shape[1] * 2:
            continue
        if gap > 1 and np.count_nonzero(support & mask[top:bottom].any(axis=0)) * 3 < support.sum():
            continue
        upper, lower = min(upper, y), max(lower, v)
    return upper, lower


def _estimate(pixels):
    """Derive paper, camera noise and the ink scale independently on each line."""
    h, w = pixels.shape
    # Adjacent pixel differences cancel gradual changes in paper shade.
    raw = pixels.astype(np.int16)
    changes = np.abs(np.diff(raw, axis=0)).ravel()
    noise = int(np.partition(changes, changes.size // 2)[changes.size // 2])
    floor = max(5, 3 * noise)
    # Correct broad vertical changes in light before estimating each column.
    # A truly flat paper also permits full-height vertical stems in tight crops.
    flat = not noise and np.count_nonzero(pixels == pixels.max()) * 2 >= pixels.size
    if flat:
        signal = int(pixels.max()) - raw
    else:
        n = h // 4
        k = 3 * w * n // 4
        first, last = (int(np.partition(part.ravel(), k)[k]) for part in (pixels[:n], pixels[-n:]))
        if abs(last - first) > floor:
            ramp = np.rint(np.arange(h) * ((last - first) / (h - n))).astype(np.int16)
            raw -= ramp[:, None]
        paper = np.partition(raw, 3 * h // 4, axis=0)[3 * h // 4]
        signal = paper[None, :] - raw - noise
    framed = _unframe(signal, floor)
    # Estimate contrast on the body after excluding isolated paper marks.
    candidate = signal >= floor
    bounds = _foreground(candidate)
    if not bounds:
        return np.zeros_like(candidate), None
    y, v = bounds
    signal[:y] = signal[v:] = 0
    sample = signal[signal >= floor]
    k = 9 * sample.size // 10
    scale = min(255, int(np.partition(sample, k)[k]))
    mask = signal >= max(floor, (scale + 1) // 2)
    detected = _foreground(mask)
    if not detected:
        return np.zeros_like(mask), None
    y, v = detected
    mask[:y] = mask[v:] = False
    if not framed and flat:
        # Keep the original training threshold and tones on clean dark printing.
        base = Line.observe(pixels)
        if 2 * base.ink[y:v].sum() >= mask.sum():
            mask = base.ink
            mask[:y] = mask[v:] = False
        return mask, None
    signal[signal <= noise * 2] = 0
    return mask, np.clip(255 - signal, 255 - scale, 255).astype(np.uint8)


@dataclass
class RobustLine(Line):
    corrected: np.ndarray | None = None

    @classmethod
    def observe(cls, pixels):
        require(isinstance(pixels, np.ndarray) and pixels.ndim == 2 and pixels.dtype == np.uint8
                and min(pixels.shape) >= 4, "Expected grayscale")
        mask, corrected = _estimate(pixels)
        cols = runs(mask.any(axis=0))
        rows = runs(mask.any(axis=1))
        extent = (cols[0][0], rows[0][0], cols[-1][1], rows[-1][1]) if cols else ()
        gaps = [(a[1], b[0]) for a, b in zip(cols, cols[1:])]
        return cls(pixels, mask, gaps, extent, corrected)

    def word(self, box):
        if self.corrected is None:
            return super().word(box)
        return Line(self.corrected, self.ink, self.gaps, self.extent).word(box)


def measured(raw, item, obs):
    """Check the immutable image, every candidate gap and the regions selected by real logits."""
    require(type(item) is dict and item.keys() == KEYS
            and item["id"] == item["image_sha256"] == sha256(raw).hexdigest()
            and item["img"] == item["id"] + ".png"
            and type(item["width"]) is type(item["height"]) is int
            and 4 <= item["width"] <= 2048 and 4 <= item["height"] <= 256,
            "Invalid image identity")
    require(type(obs) is dict and obs.keys() == KEYS | {"extent", "contrast", "gaps", "words"}
            and all(type(obs[k]) is type(value) and obs[k] == value for k, value in item.items()),
            "Changed observation identity")
    with Image.open(BytesIO(raw)) as image:
        require(image.format == "PNG" and image.mode == "L" and image.n_frames == 1
                and image.size == (item["width"], item["height"]), "Unexpected image")
        pixels = np.asarray(image)
    line = RobustLine.observe(pixels)
    require(type(obs["contrast"]) is int and obs["contrast"] == int(pixels.max()) - int(pixels.min())
            and obs["extent"] == list(line.extent) and all(type(x) is int for x in obs["extent"]),
            "Changed extent or contrast")
    gaps, words = obs["gaps"], obs["words"]
    require(type(gaps) is type(words) is list and len(gaps) == len(line.gaps), "Changed observation counts")
    for observed, (a, b) in zip(gaps, line.gaps, strict=True):
        require(type(observed) is list and len(observed) == 3 and type(observed[0]) is type(observed[1]) is int
                and observed[:2] == [a, b] and type(observed[2]) in (int, float) and math.isfinite(observed[2]),
                "Changed gap positions or invalid score")
    boxes = line.regions([value >= 0 for _, _, value in gaps])
    require(len(boxes) == len(words), "Changed word count")
    for word, box in zip(words, boxes, strict=True):
        require(type(word) is dict and word.keys() == {"text", "box", "score"}
                and word["box"] == box and all(type(x) is int for x in word["box"])
                and type(word["text"]) is str and type(word["score"]) in (int, float)
                and 0 <= word["score"] <= 1, "Changed word box or invalid reading")
