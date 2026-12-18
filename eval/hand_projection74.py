"""Training-only NumPy projection baseline for study 74.

Use the local dark contrast plane of one unrotated hand_fit74.features
array. Assume roughly horizontal writing in one column. No page roster,
annotations, learned thresholds, image files or recognizer are used.

The fixed comparison uses channel 1 alone to reduce sensitivity to broad
shadows. Smooth the bounded row sums twice over seven rows. Compare
maxima in a 25-row neighborhood and split only at a drop exceeding half
the weaker peak. Estimate column support separately within each band.
Pad one feature column and 1/8 of the band height (at least two rows)
on each side before mapping the edges back. All sizes are in cue units.

A row profile cannot separate columns at the same height or infer a
nonvertical reading order. Very short or faint lines can disappear.
Closely spaced or sloping lines can merge and strong rules can look
like text. Padding can overlap between consecutive proposals.
"""
import numpy as np

H, W = 768, 128
WINDOW = np.ones(7, dtype=np.int64)
WEIGHT = int(WINDOW.sum()) ** 2  # Two centered box sums give one triangular smoothing kernel.


def _bands(ink):
    """Select row peaks, split at deep valleys and expand to 20% of peak height."""
    rows = ink.sum(axis=1, dtype=np.int64)
    profile = np.convolve(np.convolve(rows, WINDOW, "same"), WINDOW, "same")
    profile = np.maximum(0, profile - np.percentile(profile, 10, method="lower"))
    # One residual gray level across the page or 1/6 of a strong row.
    threshold = max(W * WEIGHT, np.percentile(profile, 99, method="lower") // 6)
    local = np.lib.stride_tricks.sliding_window_view(np.pad(profile, 12), 25)
    maxima = (profile > threshold) & (profile == local.max(axis=1))
    changes = np.flatnonzero(np.diff(np.pad(maxima, 1)))
    peaks = []
    for start, end in changes.reshape(-1, 2):
        p = int(start + end - 1) // 2  # Earlier middle row of a flat maximum.
        if peaks:
            prev = peaks[-1]
            valley = profile[prev:p+1].min()
            if p - prev <= 12 or 2 * valley >= min(profile[prev], profile[p]):
                if profile[p] > profile[prev]:
                    peaks[-1] = p
                continue
        peaks.append(p)

    cuts = [a + int(profile[a:b].argmin()) for a, b in zip(peaks, peaks[1:])]
    for lo, p, hi in zip([0] + cuts, peaks, cuts + [H]):
        top, bottom = p, p + 1
        while top > lo and 5 * profile[top - 1] >= profile[p]:
            top -= 1
        while bottom < hi and 5 * profile[bottom] >= profile[p]:
            bottom += 1
        if np.count_nonzero(rows[top:bottom] > W) >= 3:
            yield top, bottom


def detect(cues, width, height):
    """Return original [left, top, right, bottom] in peak order. Right and bottom are exclusive."""
    if (not isinstance(cues, np.ndarray) or cues.shape != (2, H, W)
            or cues.dtype != np.uint8 or not cues.flags.c_contiguous):
        raise ValueError("Expected one contiguous uint8 (2, 768, 128) cue array")
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Expected positive integer source dimensions")

    # Subtract persistent vertical background, suppress small fluctuations
    # and bound the influence of very dark strokes before summing rows.
    contrast = cues[1].astype(np.int16)
    floor = np.median(contrast, axis=0).astype(np.int16)
    ink = np.clip(contrast - floor - 8, 0, 64)
    boxes = []
    for top, bottom in _bands(ink):
        strength = ink[top:bottom].sum(axis=0, dtype=np.int64)
        cols = np.flatnonzero(strength > max(2 * (bottom - top), strength.max() // 10))
        if cols.size < 3:
            continue
        left = max(0, int(cols[0]) - 1)
        right = min(W, int(cols[-1]) + 2)
        pad = max(2, (bottom - top) // 8)
        top, bottom = max(0, top - pad), min(H, bottom + pad)
        # Map the two stretched axes independently. Round outwards once.
        box = [left * width // W, top * height // H,
               (right * width + W - 1) // W, (bottom * height + H - 1) // H]
        if box not in boxes:  # Very small source dimensions can collapse two bands.
            boxes.append(box)
    return boxes
