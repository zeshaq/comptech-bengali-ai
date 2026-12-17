"""CPU research proposal for one closed printed grid and optional text above/below it."""
import math
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scan-service"))
from app import segment_v5


class Ambiguous(Exception):
    """Insufficient evidence for replacing the entire baseline page."""


def _require(ok):
    if not ok:
        raise Ambiguous


def _frame(ink):
    """Keep one connected ruling. Each bounded hole must be a physical cell."""
    h, w = ink.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    large = [i for i, (_, _, width, height, area) in enumerate(stats)
             if i and min(width, height) >= 60 and area >= width + height]
    _require(len(large) == 1)
    x, y, width, height, _ = stats[large[0]]
    _require(x > 0 and y > 0 and x + width < w and y + height < h)
    rule = (labels == large[0]).astype(np.uint8)
    contours, tree = cv2.findContours(rule, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    _require(4 <= len(contours) <= 65 and tree[0, 0, 3] == -1 and (tree[0, 1:, 3] == 0).all())
    return rule, [c[:, 0, :] for c in contours]


def _angle(paths):
    """Fit one slope to all four sides of the outer and inner contours."""
    angle = (cv2.minAreaRect(paths[0])[2] + 45) % 90 - 45
    _require(abs(angle) <= 7)
    for _ in range(2):
        rotate = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
        numerator = denominator = 0.0
        for path in paths:
            u, v = (path @ rotate.T).T
            _require(min(np.ptp(u), np.ptp(v)) >= 28)
            for a, b, sign in ((u, v, 1), (v, u, -1)):
                middle = (a > a.min() + 4) & (a < a.max() - 4)
                for extreme in (b.min(), b.max()):
                    side = middle & (abs(b - extreme) < 2.5)
                    _require(side.sum() >= 8)
                    along = a[side] - a[side].mean()
                    across = b[side] - b[side].mean()
                    numerator += sign * np.dot(along, across)
                    denominator += np.dot(along, along)
        angle += math.degrees(math.atan2(numerator, denominator))
    _require(abs(angle) <= 6.5)
    if abs(math.radians(angle)) * np.ptp(paths[0], axis=0).max() < 0.3:
        return 0.0
    return angle


def _rectangle(path, matrix):
    """Fit contour sides in deskewed pixel-edge coordinates, including for empty cells."""
    x, y = (path @ matrix[:, :2].T + matrix[:, 2] + 0.5).T
    left, top, right, bottom = [float(np.median(a[abs(a - b) < 2.5]))
                                for a, b in ((x, x.min()), (y, y.min()), (x, x.max()), (y, y.max()))]
    distance = np.minimum.reduce((abs(x - left), abs(x - right), abs(y - top), abs(y - bottom)))
    _require(distance.max() < 1.8 and min(right - left, bottom - top) >= 28)
    return left, top, right, bottom


def _axis(boxes, index):
    """Pair nearby opposite faces of a rule and retain its center as an axis."""
    faces = sorted((box[index + side * 2], side, j)
                   for j, box in enumerate(boxes) for side in (0, 1))
    groups = []
    for value, side, j in faces:
        if not groups or value - groups[-1][0][0] > 11:
            groups.append([])
        groups[-1].append((value, side, j))
    _require(3 <= len(groups) <= 9)
    centers, positions = [], {}
    for i, group in enumerate(groups):
        # Each side should agree along the rule, excluding the exterior contour.
        for side in (0, 1):
            same = [v for v, s, j in group if s == side and j]
            _require(not same or max(same) - min(same) < 3)
        center = (group[0][0] + group[-1][0]) / 2
        _require(not centers or center - centers[-1] >= 30)
        centers.append(center)
        positions.update((v, i) for v, _, _ in group)
    _require(positions[boxes[0][index]] == 0 and positions[boxes[0][index + 2]] == len(groups) - 1)
    return centers, positions


def _partition(boxes):
    xs, cols = _axis(boxes, 0)
    ys, rows = _axis(boxes, 1)
    taken = np.zeros((len(ys) - 1, len(xs) - 1), bool)
    cells = []
    for l, t, u, v in boxes[1:]:
        r, c, end_r, end_c = rows[t], cols[l], rows[v], cols[u]
        slots = taken[r:end_r, c:end_c]
        _require(slots.size and not slots.any())
        slots[:] = True
        cells.append((r, c, end_r - r, end_c - c, (math.ceil(l), math.ceil(t), math.floor(u), math.floor(v)),
                      (xs[c], ys[r], xs[end_c], ys[end_r])))
    _require(taken.all())
    return sorted(cells)


def _polygon(inverse, box):
    (a, b, c), (d, e, f) = inverse
    l, t, u, v = box
    return [[a*x + b*y + c, d*x + e*y + f] for x, y in ((l, t), (u, t), (u, v), (l, v))]


def _lines(text, bounds, inverse):
    l, t, u, v = bounds
    region = text[t:v, l:u]
    rows = np.flatnonzero(region.any(axis=1))
    if not rows.size:
        return
    bands = np.split(rows, np.flatnonzero(np.diff(rows) >= 7) + 1)
    for i, band in enumerate(bands):
        a, b = int(band[0]), int(band[-1]) + 1
        cols = np.flatnonzero(region[a:b].any(axis=0))
        _require(b - a >= 7 and len(cols) >= 5)
        pad = min(4, max(2, (b - a) // 8))
        above = min(pad, (a - int(bands[i-1][-1]) - 1) // 2) if i else pad
        below = min(pad, (int(bands[i+1][0]) - b) // 2) if i+1 < len(bands) else pad
        x, y = l + int(cols[0]) - pad, t + a - above
        right, bottom = l + int(cols[-1]) + 1 + pad, t + b + below
        _require(l <= x < right <= u and t <= y < bottom <= v and right - x <= 2048 and bottom - y <= 256)
        box = [x, y, right, bottom]
        yield dict(box_r=box, poly=_polygon(inverse, box))


def _coverage(lines, source_text, text, guard, matrix):
    """Account for every non-rule foreground pixel, including pre-rotation pixels."""
    h, w = source_text.shape
    ids = np.zeros(text.shape, np.int32)
    for i, line in enumerate(lines, 1):
        x, y, u, v = line["box_r"]
        _require(all(0 <= a <= w and 0 <= b <= h for a, b in line["poly"]))
        _require(not guard[y:v, x:u].any() and not ids[y:v, x:u].any())
        ids[y:v, x:u] = i
    _require(ids[text].all())
    # A rotated unit pixel fits in this centered square. Both extreme corners
    # must belong to the same rectangular slice, even at an exact pixel edge.
    y, x = np.nonzero(source_text)
    (a, b, c), (d, e, f) = matrix
    u, v = a*x + b*y + c + 0.5, d*x + e*y + f + 0.5
    radius = (abs(a) + abs(b)) / 2
    left, top = np.floor(u - radius).astype(int), np.floor(v - radius).astype(int)
    right, bottom = np.ceil(u + radius).astype(int) - 1, np.ceil(v + radius).astype(int) - 1
    _require((left >= 0).all() and (right < ids.shape[1]).all()
             and (top >= 0).all() and (bottom < ids.shape[0]).all())
    owner = ids[top, left]
    _require(owner.all() and np.array_equal(owner, ids[bottom, right]))


def propose(image):
    """Return a complete unmasked layout or raise Ambiguous. No references or OCR."""
    _require(isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3
             and image.shape[2] == 3 and min(image.shape[:2]) >= 60)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    paper = float(np.percentile(gray, 90))
    _require(paper >= 180)
    # Keep faint partially covered pixels in the connectivity and coverage
    # checks. Locate lines on the final canvas with a stronger contrast.
    ink = (gray < paper - 12).astype(np.uint8)
    rule, paths = _frame(ink)
    angle = _angle(paths)
    matrix, w, h = segment_v5._rot_matrix(gray.shape[1], gray.shape[0], angle)
    inverse = cv2.invertAffineTransform(matrix)
    inverse[:, 2] += 0.5 - inverse[:, :2].sum(axis=1) * 0.5
    inverse = inverse.tolist()
    boxes = [_rectangle(path, matrix) for path in paths]
    cells = _partition(boxes)
    canvas = segment_v5.deskew_full(image, angle)
    guard = cv2.warpAffine(rule * 255, matrix, (w, h), flags=cv2.INTER_LINEAR)
    guard = cv2.dilate(guard, np.ones((3, 3), np.uint8))
    text = (cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) < paper - 20) & (guard == 0)
    table, physical = [], []
    for r, c, dr, dc, inside, boundary in cells:
        start = len(table)
        for part, line in enumerate(_lines(text, inside, inverse)):
            table.append(dict(line, cell=[r, c], span=[dr, dc], part=part))
        physical.append(dict(cell=[r, c], span=[dr, dc], count=len(table) - start,
                             quad=_polygon(inverse, boundary)))
    _require(all(len({line["cell"][axis] for line in table}) >= 2 for axis in (0, 1)))
    above = list(_lines(text, (0, 0, w, math.floor(boxes[0][1])), inverse))
    below = list(_lines(text, (0, math.ceil(boxes[0][3]), w, h), inverse))
    lines = above + table + below
    _coverage(lines, ink & (1 - rule), text, guard, matrix)
    return dict(angle=angle, lines=lines, inverse=inverse, cells=physical, offline_grid_method=True)


def choose(image, baseline):
    """Use a verified full-page proposal or return the identical v5 object."""
    if (baseline.get("dbg", {}).get("table") or baseline.get("rules_mask") is not None
            or any("cell" in line for line in baseline["lines"])):
        return baseline
    try:
        return propose(image)
    except Ambiguous:
        return baseline
