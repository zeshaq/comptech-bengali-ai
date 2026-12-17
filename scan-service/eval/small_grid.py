"""Offline-only proposal for isolated, axis-aligned ruled tables. No model inputs."""
import cv2
import numpy as np


class Ambiguous(Exception):
    """Defer the entire page to the unchanged v5 result."""


def bands(mask, gap=0):
    positions = np.flatnonzero(mask)
    return [(int(p[0]), int(p[-1]) + 1)
            for p in np.split(positions, np.flatnonzero(np.diff(positions) > gap + 1) + 1) if p.size]


def edges(strokes, rows, cols):
    """A side is continuous from junction to junction, absent, or a reason to defer."""
    out = np.zeros((len(rows), len(cols) - 1), bool)
    for r, (a, b) in enumerate(rows):
        for c, (left, right) in enumerate(zip(cols, cols[1:])):
            section = strokes[a:b, left[1]-1:right[0]+1]
            if section.all(axis=1).any():
                out[r, c] = True
            elif section[:, 1:-1].any():
                raise Ambiguous
    if not out[[0, -1]].all() or not out.any(axis=1).all():
        raise Ambiguous
    return out


def rectangles(horizontal, vertical):
    """Return only complete rectangular partitions, preserving missing interior sides."""
    used = np.zeros((horizontal.shape[0] - 1, horizontal.shape[1]), bool)
    for r, c in np.ndindex(used.shape):
        if used[r, c]:
            continue
        y = r + 1 + int(horizontal[r+1:, c].argmax())
        x = c + 1 + int(vertical[r, c+1:].argmax())
        if (used[r:y, c:x].any() or not horizontal[[r, y], c:x].all()
                or not vertical[r:y, [c, x]].all() or horizontal[r+1:y, c:x].any()
                or vertical[r:y, c+1:x].any()):
            raise Ambiguous
        used[r:y, c:x] = True
        yield r, c, y, x


def cell_lines(ink, bounds, cell, span):
    x, y, right, bottom = bounds
    sub = ink[y:bottom, x:right]
    if sub[:4].any() or sub[-4:].any() or sub[:, :4].any() or sub[:, -4:].any():
        raise Ambiguous
    for part, (a, b) in enumerate(bands(sub.any(axis=1), gap=7)):
        cols = np.flatnonzero(sub[a:b].any(axis=0))
        if b - a < 7 or len(cols) < 5:
            raise Ambiguous
        pad = min(4, max(2, (b - a) // 8))
        l, t = x + int(cols[0]) - pad, y + a - pad
        u, d = x + int(cols[-1]) + 1 + pad, y + b + pad
        yield dict(cell=cell, span=span, part=part, box_r=[l, t, u, d],
                   poly=[[l, t], [u, t], [u, d], [l, d]])


def propose(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    paper = np.percentile(gray, 90)
    if paper < 180:
        raise Ambiguous
    ink = (gray < paper - 20).astype(np.uint8)
    hx = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(51, w // 8 | 1)), np.uint8))
    vy = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(41, h // 9 | 1), 1), np.uint8))
    joints = hx & vy
    xs, ys = bands(joints.any(axis=0)), bands(joints.any(axis=1))
    if min(len(xs), len(ys)) < 3 or (len(xs) - 1) * (len(ys) - 1) >= 25:
        raise Ambiguous
    for axis in (xs, ys):
        if any(b - a > 10 for a, b in axis) or any(v[0] - u[1] < 32 for u, v in zip(axis, axis[1:])):
            raise Ambiguous
    if (ink[:ys[0][0]].any() or ink[ys[-1][1]:].any()
            or ink[:, :xs[0][0]].any() or ink[:, xs[-1][1]:].any()):
        raise Ambiguous  # Do not discard text outside the inferred frame.
    horizontal, vertical = edges(hx, ys, xs), edges(vy.T, xs, ys).T
    lines = []
    for r, c, y, x in rectangles(horizontal, vertical):
        bounds = xs[c][1], ys[r][1], xs[x][0], ys[y][0]
        lines.extend(cell_lines(ink, bounds, [r, c], [y - r, x - c]))
    if any(len({line["cell"][axis] for line in lines}) < 2 for axis in (0, 1)):
        raise Ambiguous
    return dict(angle=0.0, lines=lines, offline_grid=True)


def choose(image, baseline):
    """Pass the original result through unchanged on any ambiguity or an existing v5 table."""
    if baseline.get("dbg", {}).get("table") or any("cell" in l for l in baseline["lines"]):
        return baseline
    try:
        return propose(image)
    except Ambiguous:
        return baseline
